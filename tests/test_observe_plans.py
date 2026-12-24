"""Public observation adapter and paired experiment with synthetic battle frames."""
import sys
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import lookahead
from base_map import center
from game_state import ArmyState, BuildingState, GameState, UnitState
from lalo_env import LaloEnv
from observe_plans import PublicView, compare
from test_multi3 import fixture


class ObservationTests(unittest.TestCase):
    def test_view_filters_and_maps_without_native_ids(self):
        actual, _ = fixture("Base07")
        with redirect_stdout(StringIO()):
            public = LaloEnv(actual.engine, lookahead.public_setup(actual.engine, "Base07"))
        view = PublicView(public)
        b = view.buildings[0]
        x, y = center(b)
        visible = BuildingState(id=999999, name=b["name"], x=x, y=y,
                                hp=0, hp_fraction=0, visible=True)
        hidden = BuildingState(id=123, name="Hidden Tesla", x=x, y=y, visible=False)
        own = UnitState(-1, view._hero_type(view.heroes[0]), 0, 3., 4.,
                        hp_fraction=.4, visible=True, target_id=987654)
        enemy = replace(own, id=-2, team=1)
        army = ArmyState(tuple((c["kind"], c["source"], c["count"]) for c in view.cards))
        state = GameState(tick=10, buildings=(visible, hidden), units=(own, enemy), army=army)
        view.update(state)
        self.assertEqual(view._health(view.battle.state, view.native_ids[0]), 0)
        self.assertNotIn(999999, view.battle.state["buildings"])
        self.assertNotIn(123, view.battle.state["buildings"])
        self.assertEqual(len(view.battle.state["actors"]), 1)
        self.assertNotIn("target", view.battle.state["actors"][0])
        self.assertEqual(view.battle.state["actors"][0]["hp"], .4)
        self.assertFalse(hasattr(view, "engine"))
        self.assertFalse(hasattr(view, "setup"))
        # A rounded-to-zero health bar alone does not mean destruction.
        view.update(replace(state, buildings=(replace(visible, hp=None),)))
        self.assertGreater(view._health(view.battle.state, view.native_ids[0]), 0)
        with self.assertRaisesRegex(ValueError, "Private"):
            view.update(replace(state, privileged=True))

    def test_paired_controller(self):
        actual, _ = fixture("Base10")
        with redirect_stdout(StringIO()):
            result = compare(actual.engine, "Base10",
                             SimpleNamespace(methods=["itzu"], seed=41, batch=1))
        row, = result["rows"]
        self.assertEqual(result["summary"]["pairs"], 1)
        self.assertTrue(row["public_actions"])
        self.assertEqual(row["public_actions"], row["reactive_actions"])
        self.assertEqual(row["blind"], row["reactive"])


if __name__ == "__main__":
    unittest.main()
