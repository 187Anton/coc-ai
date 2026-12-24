"""Integration with Multi3's synthetic battle fixture, no native combat claims."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import lookahead as planner


class PlannerTests(unittest.TestCase):
    def test_v2_prunes_spent_cards(self):
        from game_state import ArmyState, GameState
        params = dict(opening=0, delay=12, entry=0, burst=6, spacing=2., interval=2.,
                      tome=14, roots=17, freeze_gap=6)
        cards = [dict(name="Freeze", kind="spell", source=1),
                 dict(name="Balloon Squad", kind="squad", source=2),
                 dict(name="Fähigkeit Grand Warden", kind="hero_ability", source="warden")]
        state = GameState(tick=2000, army=ArmyState((("spell", 1, 1), ("squad", 2, 0),
                                                     ("hero_ability", "warden", 0))))
        choices = list(planner.active_variants(params, state, SimpleNamespace(start=10), 8, cards, 2))
        self.assertGreater(len(choices), 1)
        self.assertEqual(params, choices[0])
        for choice in choices[1:]:
            self.assertEqual({"freeze_gap"}, {k for k in params if params[k] != choice[k]})
        empty = GameState(tick=2000, army=ArmyState(()))
        self.assertEqual([params], list(planner.active_variants(params, empty,
                         SimpleNamespace(start=10), 8, cards, 2)))

    def test_v2_objective_prioritizes_stars_and_visible_progress(self):
        from game_state import BuildingState, GameState
        report = SimpleNamespace(balloons=(), warden_coverage=None, split_risk=0)
        hall = BuildingState(id=1, name="Town Hall", x=1, y=1, hp_fraction=.3)
        one = GameState(tick=100, stars=1, destruction=90, finished=False, buildings=(hall,))
        two = GameState(tick=100, stars=2, destruction=51, finished=False)
        undamaged = GameState(tick=100, stars=1, destruction=90, finished=False)
        self.assertGreater(planner.score_v2(two, report, 0), planner.score_v2(one, report, 0))
        self.assertGreater(planner.score_v2(one, report, 0), planner.score_v2(undamaged, report, 0))

    def test_isolation(self):
        for name in ("Base20", "Base21", "../Base07", "Base07.json"):
            with self.assertRaises(ValueError):
                planner.fight(None, name, {})
        table = {"Hidden Tesla": ("buildings",), "Mine": ("traps",),
                 "Clan Castle": ("buildings",), "X-Bow": ("buildings",)}
        board = dict(items=[dict(key=k, x=i, y=0, level=1) for i, k in enumerate(table)])
        village = dict(boards=[board], format="test", version=1, kind="home")
        defense = dict(positions={"0,0": 0, "1,0": 1, "2,0": 2, "3,0": "ground"})
        layout, spec = planner.public_layout(village, defense, table)
        self.assertEqual(["Clan Castle", "X-Bow"], [i["key"] for i in layout["boards"][0]["items"]])
        self.assertEqual({"3,0": "ground"}, spec["positions"])
        self.assertEqual(4, len(board["items"]))

    def test_prefix_divergence_and_cleanup(self):
        from test_multi3 import fixture, m
        env, _ = fixture("Base07")
        with self.assertRaisesRegex(ValueError, "public_setup"):
            planner.plan(env, None, {}, budget=2, width=2, horizon=10, interval=6)
        with contextlib.redirect_stdout(io.StringIO()):
            public = planner.public_setup(env.engine, "Base07")
        env = m.LaloEnv(env.engine, public)
        layout = m.Layout(env)
        with self.assertRaisesRegex(RuntimeError, "diverged"):
            planner._rollout(env, layout, [(0, 0)], None, object(), {}, 100, 50)
        self.assertIsNone(env.battle)
        with self.assertRaises(ValueError):
            planner.plan(env, layout, {}, budget=2, width=3, horizon=10, interval=6)
        with self.assertRaises(ValueError):
            planner.plan(env, layout, {}, budget=4, width=3, horizon=10, interval=12)

    def test_budget_and_commit(self):
        from test_multi3 import fixture, m
        for name in planner.BASES:
            env, layout = fixture(name)
            args = SimpleNamespace(seed=41, batch=2)
            seed, p = m.candidates("itzu", len(layout.openings), args, 0, [])[0]
            seen = []
            # Prefer the second opening and require that its prefix is transferred.
            original = planner.score
            calls = []
            def prefer_second(*values):
                calls.append(1)
                return original(*values) + 10 * (len(calls) == 2)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(planner, "score", prefer_second):
                public = planner.public_setup(env.engine, name)
                self.assertEqual(env.setup["army"], public["army"])
                self.assertFalse(any(i["name"] == "Hidden Tesla" or i["kind"] == "trap"
                                     for i in public["scene"]["objects"]))
                row = planner.fight(env.engine, name, p, budget=8, width=2, seed=seed,
                                    recorder=lambda e, r: seen.append((e.battle.tick, r)))
            decisions = row["search"]["decisions"]
            self.assertEqual(8, row["search"]["rollouts"])
            self.assertEqual(4, len(decisions))
            self.assertEqual(1, decisions[0]["selected"])
            self.assertEqual(decisions[0]["commit_tick"], decisions[1]["tick"])
            self.assertEqual((0, None), seen[0])
            self.assertEqual(len(row["actions"]) + 1, len(seen))
            self.assertEqual(16, sum(mv[1] == "Balloon Squad" for mv in row["moves"]))
            self.assertEqual([], row["skipped"])
            self.assertEqual(row["tick"], seen[-1][0])
            self.assertEqual(0, p["opening"])
            self.assertEqual(1, decisions[1]["candidates"][0]["params"]["opening"])


if __name__ == "__main__":
    unittest.main()
