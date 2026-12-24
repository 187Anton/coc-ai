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
from observe_plans import (PublicView, compare, first_difference, reactive, summarize,
                           select_public, portfolio_report)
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

    def test_visible_enemy_reactivates_selinho_reserve_and_poison(self):
        actual, _ = fixture("Base07")
        from lalo_tactics import Layout, Controller, SQUAD
        from copy import deepcopy
        import multi3 as m
        with redirect_stdout(StringIO()):
            public = LaloEnv(actual.engine, lookahead.public_setup(actual.engine, "Base07"))
        layout = Layout(public)
        _, params = m.candidates("selinho", len(layout.openings),
                                 SimpleNamespace(seed=41, batch=1), 0, [])[0]
        params["burst"] = 6
        army = ArmyState(tuple((c["kind"], c["source"], int(c["name"] in (SQUAD, "Poison")))
                               for c in public.cards))
        own = UnitState(-1, 4000005, 0, 20., 20., hp_fraction=1., visible=True)
        blocker = UnitState(-2, 28000001, 1, 21., 20., hp_fraction=1., visible=True)
        hidden = replace(blocker, id=-3, visible=False)
        state = GameState(tick=1250, units=(own, blocker, hidden), army=army)
        for enabled, expected in ((False, SQUAD), (True, "Poison")):
            view = PublicView(public, visible_combat=enabled)
            view.update(state)
            policy = Controller(view, deepcopy(layout), params)
            policy.start, policy.entry = 18., (20., 20.)
            policy.used[SQUAD] = 2
            card, _ = policy.choose()
            self.assertEqual(view.cards[card]["name"], expected)
            self.assertEqual(len([a for a in view.battle.state["actors"] if a["team"] == 1]), int(enabled))

    def test_revealed_tesla_is_battle_local_dynamic_target(self):
        actual, _ = fixture("Base07")
        from lalo_tactics import Layout, Controller
        from copy import deepcopy
        import multi3 as m
        with redirect_stdout(StringIO()):
            public = LaloEnv(actual.engine, lookahead.public_setup(actual.engine, "Base07"))
        initial = Layout(public)
        layout = deepcopy(initial)
        view = PublicView(public, visible_combat=True)
        count = len(view.buildings)
        tesla = BuildingState(id=999, name="Hidden Tesla", x=8.5, y=8.5, visible=True)
        hidden = replace(tesla, id=1000, visible=False, x=9.5)
        army = ArmyState(tuple((c["kind"], c["source"], c["count"]) for c in public.cards))
        view.update(GameState(tick=10, buildings=(tesla, hidden), army=army))
        view.sync_revealed(layout)
        self.assertEqual(len(view.buildings), count+1)
        item = view.buildings[-1]
        self.assertIn(item["id"], layout.edge_for)
        self.assertTrue(layout.defense(item))
        self.assertGreater(layout.base.air_threat(item), 0)
        self.assertNotIn(item["id"], initial.edge_for)
        _, params = m.candidates("itzu", len(layout.openings), SimpleNamespace(seed=41,batch=1),0,[])[0]
        self.assertIn(item, Controller(view, layout, params).live())
        view.update(GameState(tick=11, buildings=(replace(tesla, hp=0, hp_fraction=0),), army=army))
        self.assertNotIn(item, Controller(view, layout, params).live())

    def test_paired_controller(self):
        actual, _ = fixture("Base10")
        with redirect_stdout(StringIO()):
            result = compare(actual.engine, "Base10",
                             SimpleNamespace(methods=["itzu"], seed=41, batch=1, phase_handoffs=True))
        row, = result["rows"]
        self.assertEqual(result["summary"]["pairs"], 1)
        self.assertTrue(row["public_actions"])
        self.assertEqual(row["public_actions"], row["reactive_actions"])
        self.assertEqual(row["blind"], row["reactive"])
        self.assertIsNone(row["first_difference"])
        self.assertEqual(result["portfolio"]["public_selection"]["index"], 0)
        self.assertEqual(result["portfolio"]["diagnostic_sample_best"]["reactive"]["star_gap"], 0)
        for phase in ("entry", "late"):
            h = row["handoffs"][phase]
            self.assertNotIn("ineligible", h)
            self.assertEqual(h["actions"][:h["prefix_steps"]], row["public_actions"][:h["prefix_steps"]])
            self.assertEqual(h["actions"], row["public_actions"])
            self.assertEqual(result["summary"]["handoffs"][phase]["eligible"], 1)
        self.assertLess(row["handoffs"]["entry"]["handoff_tick"], row["handoffs"]["late"]["handoff_tick"])

    def test_difference_and_handoff_rejects_unavailable_prefix(self):
        self.assertEqual(first_difference([[8, "Hero", 1]], [[9, "Hero", 1]])["index"], 0)
        self.assertIsNone(first_difference([], []))
        actual, _ = fixture("Base07")
        from lalo_tactics import Layout
        import multi3 as m
        with redirect_stdout(StringIO()):
            public = LaloEnv(actual.engine, lookahead.public_setup(actual.engine, "Base07"))
        layout = Layout(public)
        _, params = m.candidates("itzu", len(layout.openings),
                                 SimpleNamespace(seed=41, batch=1), 0, [])[0]
        with self.assertRaisesRegex(ValueError, "Only public simulation"):
            reactive(actual, public, layout, params, capture=True)
        ability = next(i for i, c in enumerate(public.cards) if c["kind"] == "hero_ability")
        result = reactive(actual, public, layout, params, handoff=dict(steps=1, tick=6, memory={}),
                          prefix=[(ability, 0)])
        self.assertEqual(result["ineligible"], "unavailable_prefix_action")
        self.assertIsNone(actual.battle)


    def test_explicit_validation_split(self):
        actual, _ = fixture("Base07")
        self.assertEqual(lookahead.VALIDATION_BASES, ("Base17", "Base18", "Base19"))
        for name in ("Base20", "Base21"):
            for validation in (False, True):
                with self.assertRaises(ValueError):
                    lookahead.public_setup(actual.engine, name, validation=validation)
        with self.assertRaises(ValueError):
            lookahead.public_setup(actual.engine, "Base17")
        with self.assertRaises(ValueError):
            lookahead.public_setup(actual.engine, "Base07", validation=True)
        with redirect_stdout(StringIO()):
            result = compare(actual.engine, "Base17", SimpleNamespace(
                methods=["itzu"], seed=101, batch=1, phase_handoffs=True, validation=True))
        self.assertEqual(result["rows"][0]["base"], "Base17")
        self.assertEqual(result["summary"]["handoffs"]["entry"]["eligible"], 1)

    def test_matched_aggregate_and_duplicate_counts(self):
        row = dict(base="Base17", star_delta=0, destruction_delta=2,
                   public_actions=[[1, 0]], reactive_actions=[[2, 1]],
                   blind=dict(stars=2, destruction=80), reactive=dict(stars=2, destruction=82),
                   handoffs=dict(entry=dict(stars=3, destruction=100, star_delta=1, destruction_delta=20),
                                 late=dict(ineligible="prefix_rejected")))
        other = dict(row, handoffs=dict(entry=dict(ineligible="prefix_rejected"),
                                        late=dict(stars=2, destruction=90, star_delta=0, destruction_delta=10)))
        third = dict(other, base="Base18")
        result = summarize([row, other, third], phases=True)
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["unique_public_plans"], 2)
        self.assertEqual(result["unique_script_pairs"], 2)
        self.assertEqual(result["handoffs"]["entry"]["eligible"], 1)
        self.assertEqual(result["handoffs"]["entry"]["mean_star_delta"], 1)
        self.assertEqual(result["handoffs"]["late"]["excluded"], 1)
        self.assertEqual(result["handoffs"]["late"]["matched_blind_destruction"], 80)


    def test_portfolio_public_choice_is_not_private_sample_best(self):
        def score(stars, damage):
            return dict(stars=stars, destruction=damage, skipped=0, rejected=0)
        predictions = [score(2, 99), score(3, 100), score(2, 80)]
        picked = select_public(predictions)
        self.assertEqual(picked, 1)
        self.assertEqual(select_public([predictions[0], predictions[0]]), 0)
        rows = [dict(method="itzu", seed=201+i, predicted=p,
                     blind=score(2, 90-i), reactive=score(3 if i == 2 else 1, 100 if i == 2 else 55))
                for i, p in enumerate(predictions)]
        report = portfolio_report(rows, picked)
        self.assertEqual(report["public_selection"]["seed"], 202)
        self.assertEqual(report["diagnostic_sample_best"]["blind"]["seed"], 201)
        self.assertEqual(report["diagnostic_sample_best"]["reactive"]["seed"], 203)
        self.assertEqual(report["diagnostic_sample_best"]["reactive"]["star_gap"], 2)
        self.assertEqual(report["triples"], dict(predicted=1, blind=0, reactive=1))



if __name__ == "__main__":
    unittest.main()
