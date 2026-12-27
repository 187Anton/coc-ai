#!/usr/bin/env python3
"""Step-by-step battle environment with a Gymnasium-like reset/step interface.

Each action is a card and a cell, or waiting. Decisions depend on the current state and are
possible every 0.1 to 1 s. The environment contains no tactics.

Traps are never part of the observation. Hidden Teslas appear when a unit comes close or they
take damage, which approximates the real reveal. Building health is exact, unlike on screen.
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "attack"))

from base_map import BUILDING_ID_OFFSET, BaseMap, center   # noqa: E402
from engine_live import ticks                              # noqa: E402

MAP_SIZE = 50
CELLS = MAP_SIZE * MAP_SIZE       # cell index = y * 50 + x

# Duration of an action (1 tick = 16 ms)
PLACE_TICKS = 6                   # about 0.1 s, the tapping speed in the recorded attack
WAIT_TICKS = (16, 64)             # 0.26 s or 1.02 s

STAR_REWARD = 0.5                 # per star, plus 0.01 per percent of destruction

SPELL_MEMORY = ticks(15)          # a placed spell fades from the observation over this time
TESLA_REVEAL_TILES = 7            # estimate
# Soft one-hot marks for the seconds since the last own action. A single scaled number would
# hide short gaps such as 0.5 s between a deployment and an ability.
CLOCK_MARKS = np.array([*np.arange(0, 3, 0.25), 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 23, 26, 30], dtype=np.float32)
IDLE_TICKS = ticks(5)             # end the game early once all troops are lost

GROUP_OF_KIND = {"troop": "units", "squad": "squads", "spell": "spells", "siege": "sieges"}
TROOP_KINDS = ("troop", "squad", "siege", "hero")
# Card names are stored in run files and are part of the setup digest that identifies
# experience, so these German prefixes must not change.
WAIT_NAME = "warten {} ms"
ABILITY_NAME = "Fähigkeit {}"


def flying_types(library):
    """Data types of all flying units from the game data (column IsFlying).

    Troops store their ID in the file, heroes use the nativeId of the engine catalogue, and the
    engine numbers pets from 73000000 in the order of the source table."""
    from engine_live import DATABASE
    flying = set()
    for group in ("troops", "heroes", "pets"):
        tables = [json.loads(path.read_bytes()) for path in (DATABASE / group).glob("*.json")
                  if not path.name.startswith("_")]
        tables.sort(key=lambda table: table["identity"]["record_start_csv_row"])
        for number, table in enumerate(tables):
            if str(table["rows"][0]["raw_fields"].get("IsFlying")).upper() != "TRUE":
                continue
            identity = table["identity"]
            if group == "pets":
                flying.add(73_000_000 + number)
            elif group == "heroes":
                if identity["name"] in library.groups["heroes"]:
                    flying.add(library.groups["heroes"][identity["name"]].get("nativeId"))
            else:
                flying.add(identity["global_id"])
    if 4_000_005 not in flying:                            # Balloon, guards against missing data
        raise RuntimeError(f"No flying units found in {DATABASE}")
    return flying


def clock(seconds):
    """Activation of each clock mark, linearly shared between the two neighbouring marks."""
    seconds = min(seconds, CLOCK_MARKS[-1])
    return [np.interp(seconds, CLOCK_MARKS, row) for row in np.eye(len(CLOCK_MARKS))]


class LaloEnv:
    """Consecutive battles on one base with one army.

    An action is (card, cell): an index into self.cards and y * 50 + x. Waiting and hero
    abilities ignore the cell.

        env = LaloEnv(engine, setup)
        observation = env.reset()
        while not env.done:
            card_mask = env.card_mask()
            cell_mask = env.cell_mask(card)
            observation, reward, done, info = env.step((card, cell))
        env.close()
    """

    def __init__(self, engine, setup):
        self.engine, self.setup = engine, setup
        self.battle = None
        self.done = True
        self.flying = flying_types(engine.library)
        self._build_cards()
        self._build_static_maps()

    # ------------------------------------------------------------------
    # Preparation, once per base
    # ------------------------------------------------------------------
    def _build_cards(self):
        """Cards: two waits, then the army, then the hero abilities."""
        names = {}
        catalogue = self.engine.library.catalogue()
        for kind, group in GROUP_OF_KIND.items():
            for row in catalogue["groups"][group]:
                names[kind, row["id"]] = row["name"]
        self.cards = [{"kind": "wait", "source": wait, "name": WAIT_NAME.format(wait * 16), "count": 1}
                      for wait in WAIT_TICKS]
        army = self.setup["army"]
        for kind, group in (("hero", "heroes"), ("squad", "squads"), ("troop", "units"),
                            ("siege", "sieges"), ("spell", "spells")):
            for row in army[group]:
                self.cards.append({"kind": kind, "source": row["id"], "name": names.get((kind, row["id"]), str(row["id"])),
                                   "count": 1 if kind in ("hero", "siege") else row["count"]})
        self.heroes = [row["id"] for row in army["heroes"]]
        for hero in self.heroes:
            self.cards.append({"kind": "hero_ability", "source": hero, "name": ABILITY_NAME.format(hero), "count": 1})
        self.card_index = {(card["kind"], card["source"]): number for number, card in enumerate(self.cards)}
        self.spell_cards = [card["source"] for card in self.cards if card["kind"] == "spell"]

    def _build_static_maps(self):
        """Precompute all maps that do not change during a battle."""
        scene = self.setup["scene"]
        base = BaseMap(scene)
        self.buildings = base.buildings
        self.native_ids = [BUILDING_ID_OFFSET + item["id"] for item in self.buildings]
        self.is_tesla = np.array([item["name"] == "Hidden Tesla" for item in self.buildings])
        self.centers = np.array([center(item) for item in self.buildings], dtype=np.float32)
        count = len(self.buildings)
        self.footprint = np.zeros((count, MAP_SIZE, MAP_SIZE), dtype=np.float32)
        self.air_cover = np.zeros_like(self.footprint)
        self.ground_cover = np.zeros_like(self.footprint)
        self.value = np.array([base.value(item) for item in self.buildings], dtype=np.float32) / 10
        rows, columns = np.mgrid[0:MAP_SIZE, 0:MAP_SIZE] + 0.5       # cell centres
        for number, item in enumerate(self.buildings):
            x, y = int(item["x"]), int(item["y"])
            self.footprint[number, y:y + int(item["height"] or 1), x:x + int(item["width"] or 1)] = 1
            profile = base.profiles.get(item["id"], {})
            if profile.get("dps", 0) <= 0:
                continue
            distance = np.hypot(columns - self.centers[number, 0], rows - self.centers[number, 1])
            reach = (distance <= profile.get("range", 0)) & (distance >= profile.get("min", 0))
            if profile.get("air"):
                self.air_cover[number][reach] = base.air_threat(item) / 1000
            if profile.get("ground"):
                self.ground_cover[number][reach] = profile["dps"] * (1 + 2 * profile.get("splash", 0)) / 1000
        self.walls = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float32)
        for item in scene["objects"]:
            if item["kind"] == "wall":
                self.walls[int(item["y"]), int(item["x"])] = 1
        from engine_live import deployable
        self.deploy_cells = np.array([deployable(scene, x + 0.5, y + 0.5)
                                      for y in range(MAP_SIZE) for x in range(MAP_SIZE)])
        # Same order as in _observe
        self.channels = ["building health", "Lalo value", "air damage", "ground damage", "walls",
                         "deployable", "own air units", "own ground units", "enemies",
                         *[f"spell {self.cards[self.card_index['spell', source]]['name']}" for source in self.spell_cards]]

    # ------------------------------------------------------------------
    # Game loop
    # ------------------------------------------------------------------
    def reset(self, *, observe=True):
        """Start a new battle and return the first observation.

        observe=False skips building the tensors and returns None. The
        tracked state (revealed Teslas, hero health) is updated either way.
        """
        self.close()
        self.battle = self.engine.battle(self.setup)
        self.battle.capture_projectiles = getattr(self, "capture_visible_combat", False)
        try:
            self.battle.__enter__()
            # The start response is incomplete, so observe tick 0 again in full.
            self.battle.step_to(0)
        except BaseException:
            self.battle = None
            raise
        self.done = False
        self.actions = []                 # sufficient to replay the battle exactly
        self.spell_log = []               # (tick, spell, x, y)
        self.last_deploy = 0
        self.last_action = (0, None)      # (tick, card) of the last action other than waiting
        self.rejected = []
        self.max_hp = {}                  # highest observed health per hero
        self.seen_tesla = np.zeros(len(self.buildings), dtype=bool)
        return self._observe() if observe else self._track()

    def step(self, action, *, skipped_placement=False, observe=True):
        """Execute one action. skipped_placement waits exactly PLACE_TICKS in place of an illegal
        placement, so an offline transfer keeps the timing of the remaining commands.

        observe=False returns None in place of the observation for callers that
        discard it. The tracked state is updated exactly as with observe=True.
        """
        if self.done:
            raise RuntimeError("The battle is over, call reset() first")
        card_number, cell = int(action[0]), int(action[1])
        if not self.card_mask()[card_number] or not self.cell_mask(card_number)[cell]:
            raise ValueError(f"Illegal action: {self.cards[card_number]['name']} on cell {cell % 50, cell // 50}")
        card, before = self.cards[card_number], self.battle.state
        if skipped_placement and card_number != 0:
            raise ValueError("skipped_placement requires the short-wait card")
        if card["kind"] == "wait":
            duration = PLACE_TICKS if skipped_placement else card["source"]
        else:
            duration = PLACE_TICKS
            if card["kind"] == "hero_ability":
                self.battle.ability(card["source"])
            else:
                x, y = cell % MAP_SIZE, cell // MAP_SIZE
                self.battle.deploy(card["kind"], card["source"], x, y)
                if card["kind"] == "spell":
                    self.spell_log.append((self.battle.tick, card["source"], x, y))
                else:
                    self.last_deploy = self.battle.tick
        self.actions.append((card_number, cell))
        if card["kind"] != "wait":
            self.last_action = (self.battle.tick, card_number)
        state = self.battle.step_to(self.battle.tick + duration)
        if state["rejected"] and card["kind"] != "hero":
            # The engine also rejects heroes that move off the exact cell in the next tick, so
            # rejected heroes are not counted.
            self.rejected.append(card["name"])
        # Privileged full-horizon evaluation can disable the heuristic
        # early stop. Active effects may still change the native score
        # after the final attacker disappears.
        self.done = self.battle.finished() or (not getattr(self, "full_horizon", False)
                                               and self._nothing_left())
        reward = (state["destruction"] - before["destruction"]) / 100 + STAR_REWARD * (state["stars"] - before["stars"])
        info = {"tick": self.battle.tick, "stars": state["stars"], "destruction": state["destruction"]}
        return (self._observe() if observe else self._track()), reward, self.done, info

    def close(self):
        """End the battle and release the engine worker."""
        if self.battle is not None:
            battle, self.battle = self.battle, None
            battle.__exit__(None, None, None)

    def _nothing_left(self):
        """No troops on the map and no troop cards left."""
        if self.battle.tick - self.last_deploy < IDLE_TICKS:
            return False
        remaining = self.battle.orders.remaining
        if any(remaining[card["kind"], card["source"]] for card in self.cards if card["kind"] in TROOP_KINDS):
            return False
        return not any(actor["team"] == 0 and actor["hp"] > 0 for actor in self.battle.state["actors"])

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def card_mask(self):
        """Whether each card can be used now."""
        remaining = self.battle.orders.remaining
        alive = {actor["data_id"] for actor in self.battle.state["actors"] if actor["team"] == 0 and actor["hp"] > 0}
        mask = np.zeros(len(self.cards), dtype=bool)
        for number, card in enumerate(self.cards):
            if card["kind"] == "wait":
                mask[number] = True
            elif card["kind"] == "hero_ability":           # only while the hero is alive
                mask[number] = (remaining["hero_ability", card["source"]] > 0
                                and self._hero_type(card["source"]) in alive)
            else:
                mask[number] = remaining[card["kind"], card["source"]] > 0
        return mask

    def cell_mask(self, card_number):
        """Legal cells: spells anywhere, troops only outside the restricted zone."""
        if self.cards[card_number]["kind"] in TROOP_KINDS:
            return self.deploy_cells
        return np.ones(CELLS, dtype=bool)

    def _hero_type(self, hero):
        """Engine data type of a hero."""
        return self.engine.library.groups["heroes"][hero].get("nativeId", hero)

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def _observe(self):
        """Return the observation.

        "map": layers of 50 x 50 cells, named in self.channels
        "numbers": time, destruction, stars, remaining cards, hero health, last own card and
                   the clock since then"""
        state = self.battle.state
        actors = [actor for actor in state["actors"] if actor["hp"] > 0]
        own = [actor for actor in actors if actor["team"] == 0]
        health = self._visible_health(state, own)
        alive = (health > 0).astype(np.float32)

        maps = np.zeros((len(self.channels), MAP_SIZE, MAP_SIZE), dtype=np.float32)
        maps[0] = np.tensordot(health, self.footprint, axes=1)
        maps[1] = np.tensordot(alive * self.value, self.footprint, axes=1)
        maps[2] = np.tensordot(alive, self.air_cover, axes=1)
        maps[3] = np.tensordot(alive, self.ground_cover, axes=1)
        maps[4] = self.walls
        maps[5] = self.deploy_cells.reshape(MAP_SIZE, MAP_SIZE)
        for actor in actors:
            x, y = min(49, max(0, int(actor["x"]))), min(49, max(0, int(actor["y"])))
            channel = 8 if actor["team"] != 0 else 6 if actor["data_id"] in self.flying else 7
            maps[channel, y, x] += actor["hp"] / 5000              # scale to roughly 1
        for tick, source, x, y in self.spell_log:
            strength = 1 - (state["tick"] - tick) / SPELL_MEMORY
            if strength > 0:
                channel = 9 + self.spell_cards.index(source)
                maps[channel, max(0, y - 2):y + 3, max(0, x - 2):x + 3] = strength

        remaining = self.battle.orders.remaining
        numbers = [state["tick"] / self.battle.end_tick, state["destruction"] / 100, state["stars"] / 3]
        numbers += [remaining[card["kind"], card["source"]] / card["count"] for card in self.cards if card["kind"] != "wait"]
        numbers += self._hero_health(own)
        action_tick, action_card = self.last_action
        numbers += [float(number == action_card) for number in range(len(self.cards))]
        numbers += list(clock((state["tick"] - action_tick) * 0.016))
        return {"map": maps, "numbers": np.array(numbers, dtype=np.float32)}

    def _track(self):
        """Update the state that _observe keeps between steps, without building tensors."""
        state = self.battle.state
        own = [actor for actor in state["actors"] if actor["hp"] > 0 and actor["team"] == 0]
        self._visible_health(state, own)
        self._hero_health(own)

    def _visible_health(self, state, own):
        """Building health with unrevealed Teslas set to zero. Updates seen_tesla."""
        health = np.array([self._health(state, native_id) for native_id in self.native_ids], dtype=np.float32)
        # Hidden Teslas appear once they would have been revealed.
        visible = ~self.is_tesla | self.seen_tesla | (health < 1)
        if own:
            positions = np.array([(actor["x"], actor["y"]) for actor in own])
            for number in np.flatnonzero(~visible):
                nearest = np.hypot(*(positions - self.centers[number]).T).min()
                visible[number] = nearest <= TESLA_REVEAL_TILES
        self.seen_tesla |= self.is_tesla & visible
        return health * visible

    def _hero_health(self, own):
        """Health of each hero relative to its highest observed value. Updates max_hp."""
        values = []
        for hero in self.heroes:
            hp = max((actor["hp"] for actor in own if actor["data_id"] == self._hero_type(hero)), default=0)
            self.max_hp[hero] = max(self.max_hp.get(hero, 1), hp)
            values.append(hp / self.max_hp[hero])
        return values

    def count_numbers(self):
        """Length of the "numbers" part, needed to build the network."""
        return 3 + (len(self.cards) - len(WAIT_TICKS)) + len(self.heroes) + len(self.cards) + len(CLOCK_MARKS)

    @staticmethod
    def _health(state, native_id):
        """Building health from 0 (destroyed) to 1."""
        _, hp, maximum = state["buildings"].get(native_id, (0, 1, 1))
        return max(0, hp) / max(1, maximum)
