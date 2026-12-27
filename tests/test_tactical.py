"""Reine Geometrie und hypothetische Effekte, kein nativer Kampf."""
import unittest

import support  # noqa: F401  (sets the import paths)
from game_state import BuildingState, DefenseState, GameState, UnitState
from tactical import BALLOON, WARDEN, DRAGON, PRINCE, analyze


def balloon(identity, x, y=0, **kw):
    return UnitState(id=identity, data_id=BALLOON, team=0, x=x, y=y, **kw)


def tower(identity, x, y=0, hp=None, **kw):
    return BuildingState(id=identity, name="Tower", x=x, y=y, hp=hp, defense=DefenseState(**kw))


class TacticsTest(unittest.TestCase):
    def test_empty_and_invalid(self):
        state = GameState(tick=0)
        report = analyze(state)
        self.assertEqual(report.groups, ())
        self.assertIsNone(report.front)
        self.assertIsNone(report.warden_coverage)
        self.assertIsNone(report.haste_coverage_delta)
        self.assertIsNone(report.freeze_damage_saved)
        for arg in ({"group_radius": 0}, {"horizon": -1}, {"haste_factor": float("nan")}):
            with self.assertRaises(ValueError):
                analyze(state, **arg)

    def test_groups_and_team(self):
        units = (balloon(4, 20), balloon(3, 8), balloon(1, 0), balloon(2, 4),
                 balloon(5, 12, hp=0), UnitState(id=6, data_id=BALLOON, team=1, x=16, y=0))
        report = analyze(GameState(tick=0, units=units))
        self.assertEqual(report.groups, ((1, 2, 3), (4,)))
        self.assertEqual(report.front, (4, 0))
        self.assertAlmostEqual(report.split_risk, .25)
        self.assertEqual(report.balloons[0].path, ((0, 0),))
        self.assertIsNone(report.balloons[0].lateral_speed)

    def test_observed_target_before_distance_and_redirect(self):
        state = GameState(tick=4, units=(balloon(1, 0, target_id=11, vx=0, vy=2),),
                          buildings=(tower(10, -1), tower(11, 12), tower(12, 0, hp=0)))
        report = analyze(state, roots_at=(12, 0))
        track = report.balloons[0]
        self.assertEqual(track.path, ((0, 0), (12, 0), (-1, 0)))
        self.assertEqual(track.target_id, 11)
        self.assertEqual(track.lateral_speed, 2)
        self.assertEqual(report.roots_redirects, {1: 10})
        self.assertEqual(track.defense_distances, {10: 1, 11: 12})

    def test_threat_overlap_splash_dead_zone_and_damage_sharing(self):
        state = GameState(tick=0, units=(balloon(1, 0), balloon(2, 1)),
                          buildings=(tower(10, 5, air=True, range=5, dps=100, splash=2),
                                     tower(11, -5, air=True, range=5, dps=50),
                                     tower(12, 0, air=True, range=10, min_range=2, dps=100),
                                     tower(13, 0, air=False, range=10, dps=500)))
        report = analyze(state, freeze_at=(5, 0), horizon=10)
        a, b = report.balloons
        self.assertEqual(a.covering_ids, (10, 11))
        self.assertEqual(b.covering_ids, (10,))
        self.assertEqual(a.splash_neighbors, 1)
        self.assertEqual(a.damage_estimate + b.damage_estimate, 1500)
        self.assertEqual(report.freeze_damage_saved, 600)

    def test_haste_leaves_warden_and_support_distances(self):
        state = GameState(tick=0, units=(balloon(1, 7, vx=1, vy=0),
                                         UnitState(id=2, data_id=WARDEN, team=0, x=0, y=0),
                                         UnitState(id=3, data_id=PRINCE, team=0, x=7, y=3),
                                         UnitState(id=4, data_id=DRAGON, team=0, x=8, y=0)),
                          buildings=(tower(10, 20),))
        report = analyze(state, haste_at=(7, 0))
        a = report.balloons[0]
        self.assertIsNone(a.target_id)
        self.assertEqual(a.predicted_target_id, 10)
        self.assertEqual((a.warden_distance, a.prince_distance, a.dragon_distance), (7, 3, 1))
        self.assertEqual(report.warden_coverage, 1)
        self.assertEqual(report.haste_coverage_delta, -1)

    def test_walls_traps_and_hidden_buildings_not_predicted_targets(self):
        state = GameState(tick=0, units=(balloon(1, 0),), privileged=True,
                          buildings=(BuildingState(10, "Wall", 0, 0, kind="wall", visible=True),
                                     BuildingState(11, "Trap", 1, 0, kind="trap", visible=True),
                                     BuildingState(12, "Tesla", 2, 0, visible=False),
                                     BuildingState(13, "Mine", 3, 0, visible=True)))
        self.assertEqual(analyze(state).balloons[0].predicted_target_id, 13)

    def test_projected_split(self):
        state = GameState(tick=0, units=(balloon(1, 0), balloon(2, 1)),
                          buildings=(tower(10, -8), tower(11, 9)))
        report = analyze(state)
        self.assertEqual(len(report.groups), 1)
        self.assertEqual(report.split_risk, .5)


if __name__ == "__main__":
    unittest.main()
