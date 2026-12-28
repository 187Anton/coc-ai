"""Public, sequential TH19 environment. A quantity counts individual card taps."""
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np

from lalo_env import LaloEnv, PLACE_TICKS, TROOP_KINDS
from check_env import prepare
from game_state import EngineStateProvider
from lookahead import public_setup, TRAINING_BASES
from public_frame import frame_input, static_input
from orientation import DIRECTION_ANGLES

WAITS = (16, 32, 64, 128, 256)
# Rows are coarse cells, columns are top-left, top-right, bottom-left, bottom-right.
CELLS = np.arange(2500).reshape(25, 2, 25, 2).transpose(0, 2, 1, 3).reshape(625, 4)
CELLS.setflags(write=False)


@dataclass(frozen=True)
class Action:
    card: int
    cell: int | None = None
    quantity: int = 1
    wait: int | None = None


@dataclass(frozen=True)
class Observation:
    frame: dict
    directions: tuple
    deployment: np.ndarray
    limits: tuple
    waits: tuple
    remaining_ticks: int


def validate(action, obs, kinds):
    card = action.card
    if type(card) is not int or not 0 <= card < len(kinds):
        raise ValueError("Invalid card")
    kind = kinds[card]
    if type(action.quantity) is not int or not 1 <= action.quantity <= obs.limits[card]:
        raise ValueError("Unavailable card or invalid quantity")
    if kind == "wait":
        if type(action.wait) is not int or action.wait not in obs.waits:
            raise ValueError("Invalid wait")
    elif action.wait is not None:
        raise ValueError("Unexpected wait")
    if kind in ("wait", "hero_ability"):
        if action.cell is not None:
            raise ValueError("Unexpected location")
    elif type(action.cell) is not int or not 0 <= action.cell < 2500:
        raise ValueError("Invalid location")
    elif kind in TROOP_KINDS and not obs.deployment[action.cell]:
        raise ValueError("Deployment blocked")


class Environment:
    def __init__(self, engine, base, *, max_decisions=None):
        if base not in TRAINING_BASES:
            raise ValueError("Only training layouts are allowed")
        if max_decisions is not None and (type(max_decisions) is not int or max_decisions < 1):
            raise ValueError("Expected a positive decision limit")
        self.max_decisions = max_decisions
        self._engine = engine
        self._setup, _ = prepare(engine, f"bases/{base}.json")
        self._public = LaloEnv(engine, public_setup(engine, base, training=True))
        if self._setup["army"] != self._public.setup["army"]:
            raise ValueError("Public and actual armies differ")
        static = static_input(self._public)
        visible = {(b["name"], b["x"], b["y"]) for b in static["visible_layout"]}
        directions = []
        for obj in self._public.setup["scene"]["objects"]:
            if obj["name"] not in ("Air Sweeper", "Firespitter"):
                continue
            key = (obj["name"], obj["x"], obj["y"])
            defense = obj.get("defense") or {}
            setting = defense.get("initial")
            if key in visible and not defense.get("generated") and setting in DIRECTION_ANGLES:
                directions.append((*key, DIRECTION_ANGLES[setting]))
        self.directions = tuple(directions)
        self.deployment = self._public.deploy_cells.copy()
        self.deployment.setflags(write=False)
        self.kinds = tuple(c["kind"] for c in self._public.cards)
        self._resources = ExitStack()
        self.done = True

    def close(self):
        self.done = True
        self._resources.close()

    def reset(self):
        self.close()
        with ExitStack() as stack:
            battle = self._engine.battle(self._setup)
            battle.capture_projectiles = True
            self._battle = stack.enter_context(battle)
            battle.step_to(0)
            self._provider = EngineStateProvider(battle, visible_combat=True)
            self.history = deque(maxlen=12)
            self.decisions = 0
            self.done = battle.finished()
            self.obs = self._observe()
            self._resources = stack.pop_all()
        return self.obs

    def _observe(self):
        frame = frame_input(self._provider.observe(), self.history, self._public)
        remaining = self._battle.end_tick - frame["tick"]
        waits = tuple(sorted({min(t, remaining) for t in WAITS})) if not self._battle.finished() else ()
        limits = []
        for i, kind in enumerate(self.kinds):
            if self._battle.finished():
                limit = 0
            elif kind == "wait":
                # V4 has two wait cards. V5 has a single wait branch with a duration head.
                limit = int(i == 0)
            elif not frame["card_mask"][i] or (kind in TROOP_KINDS and not self.deployment.any()):
                limit = 0
            elif kind in ("squad", "troop"):
                limit = min(4, frame["remaining_cards"][i], (remaining + PLACE_TICKS - 1) // PLACE_TICKS)
            else:
                limit = 1
            limits.append(limit)
        frame["card_mask"] = [bool(n) for n in limits]
        return Observation(frame, self.directions, self.deployment, tuple(limits), waits, remaining)

    def step(self, action):
        if self.done:
            raise RuntimeError("Call reset before stepping")
        validate(action, self.obs, self.kinds)
        card = self._public.cards[action.card]
        kind, source = card["kind"], card["source"]
        before = self.obs.frame
        battle = self._battle
        attempted = 0
        rejected = False
        for _ in range(action.quantity):
            start = battle.tick
            if kind == "hero_ability":
                battle.ability(source)
            elif kind != "wait":
                battle.deploy(kind, source, action.cell % 50, action.cell // 50)
            attempted += int(kind != "wait")
            state = battle.step_to(start + (action.wait or PLACE_TICKS))
            if battle.tick <= start:
                self.close()
                raise RuntimeError("Simulation did not advance")
            self.history.append(dict(tick=start, card=action.card, cell=action.cell, ticks=battle.tick-start))
            self.obs = self._observe()
            rejected = bool(state["rejected"])
            if rejected or battle.finished():
                break
        self.decisions += 1
        terminated = battle.finished()
        truncated = not terminated and self.max_decisions is not None and self.decisions >= self.max_decisions
        self.done = terminated or truncated
        after = self.obs.frame
        reward = after["stars"] - before["stars"] + (after["destruction"] - before["destruction"]) / 1000
        info = dict(elapsed_ticks=after["tick"] - before["tick"], attempted=attempted,
                    rejected=rejected, stars=after["stars"], destruction=after["destruction"])
        return self.obs, reward, terminated, truncated, info
