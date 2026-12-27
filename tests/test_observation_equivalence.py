"""Differential tests: optimized observation code against frozen copies of the original.

Battles come from the protocol-compatible synthetic worker, so the full Python
path (transport, JSON, engine_live, LaloEnv, EngineStateProvider, PublicView,
controller) runs as in training. Results are compared exactly.
"""
import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import support  # noqa: F401  (sets the import paths)
import continuous_strategy
import multi3
import observe_plans
from game_state import EngineStateProvider
from reference_observation import ReferenceEnv, ReferenceProvider, ReferencePublicView
from synthetic_engine import SyntheticEngine

BASES = ("Base04", "Base08", "Base12")


class LegacyCallEnv(ReferenceEnv):
    """The original environment, called with the new keyword arguments."""

    def reset(self, *, observe=True):
        return super().reset()

    def step(self, action, *, skipped_placement=False, observe=True):
        return super().step(action, skipped_placement=skipped_placement)


def random_actions(env, rng, limit=400):
    """A random valid action for the current state, mostly waits."""
    if rng.random() < 0.6:
        return int(rng.integers(2)), 0
    card = int(rng.choice(np.flatnonzero(env.card_mask())))
    return card, int(rng.choice(np.flatnonzero(env.cell_mask(card))))


def state_digest(env):
    state = env.battle.state
    return (state["tick"], state["stars"], state["destruction"], state["finished"],
            sorted(state["buildings"].items()), [sorted(a.items()) for a in state["actors"]],
            state.get("viewer_tesla_beams"), state.get("viewer_actor_ids"))


class ObservationEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = contextlib.ExitStack()
        cls.engine = cls.stack.enter_context(SyntheticEngine(3))
        cls.setups = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for base in BASES:
                cls.setups[base], _ = multi3.prepare(cls.engine, f"bases/{base}.json")

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()

    def environments(self, base):
        return LaloEnv(self.engine, self.setups[base]), LegacyCallEnv(self.engine, self.setups[base])

    def test_step_observations_and_tracking_match(self):
        for base in BASES:
            for seed in (1, 2):
                with self.subTest(base=base, seed=seed):
                    self.compare_random_battle(base, seed)

    def compare_random_battle(self, base, seed):
        fast, slow, plain = (multi3.LaloEnv(self.engine, self.setups[base]),
                             LegacyCallEnv(self.engine, self.setups[base]),
                             multi3.LaloEnv(self.engine, self.setups[base]))
        for env in (fast, slow, plain):
            env.capture_visible_combat = True
        rng = np.random.default_rng(seed)
        self.assertIsNone(fast.reset(observe=False))
        first, again = slow.reset(), plain.reset()
        self.assert_same_observation(first, again)
        steps = 0
        try:
            while not slow.done:
                action = random_actions(slow, rng)
                self.assertTrue(np.array_equal(slow.card_mask(), fast.card_mask()))
                observation, reward, done, info = slow.step(action)
                nothing, fast_reward, fast_done, fast_info = fast.step(action, observe=False)
                full, plain_reward, plain_done, plain_info = plain.step(action)
                self.assertIsNone(nothing)
                self.assert_same_observation(observation, full)
                self.assertEqual((reward, done, info), (fast_reward, fast_done, fast_info))
                self.assertEqual((reward, done, info), (plain_reward, plain_done, plain_info))
                for env in (fast, plain):
                    self.assertTrue(np.array_equal(slow.seen_tesla, env.seen_tesla))
                    self.assertEqual(slow.max_hp, env.max_hp)
                    self.assertEqual(state_digest(slow), state_digest(env))
                    self.assertEqual((slow.actions, slow.rejected, slow.spell_log, slow.last_action),
                                     (env.actions, env.rejected, env.spell_log, env.last_action))
                steps += 1
            # The tracked state lets a later full observation match exactly.
            self.assert_same_observation(slow._observe(), fast._observe())
        finally:
            for env in (fast, slow, plain):
                env.close()
        self.assertGreater(steps, 20)

    def assert_same_observation(self, left, right):
        self.assertTrue(np.array_equal(left["map"], right["map"]))
        self.assertTrue(np.array_equal(left["numbers"], right["numbers"]))
        self.assertEqual(left["map"].dtype, right["map"].dtype)

    def test_repeated_resets_are_identical(self):
        env = multi3.LaloEnv(self.engine, self.setups["Base08"])
        results = []
        for _ in range(2):
            rng = np.random.default_rng(7)
            env.reset(observe=False)
            while not env.done:
                env.step(random_actions(env, rng), observe=False)
            results.append((env.battle.state["tick"], env.battle.state["stars"],
                            env.battle.state["destruction"], list(env.actions),
                            env.seen_tesla.tolist(), dict(env.max_hp)))
        env.close()
        self.assertEqual(results[0], results[1])

    def test_provider_matches_reference_in_all_modes(self):
        """Record raw states once, then replay them into both providers."""
        env = multi3.LaloEnv(self.engine, self.setups["Base04"])
        env.capture_visible_combat = True
        rng = np.random.default_rng(3)
        env.reset(observe=False)
        frames = [self.snapshot(env)]
        while not env.done:
            env.step(random_actions(env, rng), observe=False)
            frames.append(self.snapshot(env))
            if len(frames) % 7 == 0:
                frames.append(self.snapshot(env))          # the same tick observed twice
        env.close()
        self.assertTrue(any(f["state"].get("viewer_tesla_beams") for f in frames))
        self.assertTrue(any(a["team"] == 1 for f in frames for a in f["state"]["actors"]))
        for options in (dict(), dict(privileged=True), dict(visible_combat=True)):
            with self.subTest(**options):
                battle = SimpleNamespace(setup=self.setups["Base04"], state=None, orders=None)
                fast = EngineStateProvider(battle, **options)
                slow = ReferenceProvider(battle, **options)
                for frame in frames:
                    battle.state, battle.orders = frame["state"], frame["orders"]
                    a, b = fast.observe(), slow.observe()
                    self.assertEqual(a, b)
                    self.assertEqual(repr(a), repr(b))

    def test_provider_handles_disappearing_rows_and_value_types(self):
        battle = SimpleNamespace(setup=self.setups["Base04"], orders=None, state=None)
        native = 500_000_000 + next(o["id"] for o in self.setups["Base04"]["scene"]["objects"]
                                    if o["kind"] == "building" and o.get("blocksDeployment"))
        rows = [{native: (1, 1000, 1000)}, {native: (1, 1000.0, 1000)}, {native: (1, 0, 1000)},
                {}, {native: (1, 0.0, 1000)}, {native: (1, 500, 1000)}]
        for options in (dict(), dict(privileged=True), dict(visible_combat=True)):
            fast = EngineStateProvider(battle, **options)
            slow = ReferenceProvider(battle, **options)
            for tick, buildings in enumerate(rows):
                battle.state = dict(tick=tick, buildings=buildings, actors=[], stars=0, destruction=0,
                                    finished=False)
                a, b = fast.observe(), slow.observe()
                self.assertEqual(repr(a), repr(b))

    @staticmethod
    def snapshot(env):
        state = env.battle.state
        copy = dict(state, buildings=dict(state["buildings"]), actors=[dict(a) for a in state["actors"]])
        return dict(state=copy, orders=SimpleNamespace(remaining=dict(env.battle.orders.remaining)))

    def test_reactive_controller_matches_reference(self):
        for base in ("Base04", "Base12"):
            with contextlib.redirect_stdout(io.StringIO()):
                public, layout = continuous_strategy.public_env(self.engine, base, True)
            pool = continuous_strategy.candidates(public, layout, base, "test", 11, 3, lambda *_: [0.0])
            for visible_combat in (True, False):
                for candidate in pool:
                    with self.subTest(base=base, visible_combat=visible_combat, candidate=candidate["id"]):
                        fast = self.reactive(multi3.LaloEnv, public, layout, candidate, visible_combat)
                        with mock.patch.object(observe_plans, "EngineStateProvider", ReferenceProvider), \
                                mock.patch.object(observe_plans, "PublicView", ReferencePublicView):
                            slow = self.reactive(LegacyCallEnv, public, layout, candidate, visible_combat)
                        for key in ("stars", "destruction", "tick", "planned", "rejected", "skipped",
                                    "commands", "revealed_teslas", "visible_enemy_seen", "checkpoints"):
                            self.assertEqual(fast[key], slow[key], key)

    def reactive(self, kind, public, layout, candidate, visible_combat):
        actual = kind(self.engine, self.setups["Base04" if public.setup["public_hypothesis"] == "Base04"
                                               else "Base12"])
        local = layout
        if candidate.get("plan"):
            from copy import copy
            local = copy(layout)
            local.openings = [candidate["plan"]]
        return observe_plans.reactive(actual, public, local, candidate["params"], visible_combat=visible_combat)


LaloEnv = multi3.LaloEnv

if __name__ == "__main__":
    unittest.main()
