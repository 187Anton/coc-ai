import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import strength_probe as probe
from test_multi3 import fixture
from lalo_tactics import Layout


class StrengthTests(unittest.TestCase):
    def test_private_training_benchmark_and_diagnostics(self):
        env, public_layout = fixture("Base07")
        layout = Layout(env, diagnostic_full=True)
        self.assertGreater(len(layout.base.buildings), len(public_layout.base.buildings))
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            args = SimpleNamespace(out=Path(temp), methods=["itzu"], seed=301, batch=1, generations=1)
            summary = probe.compare(env.engine, "Base07", args)
            self.assertEqual(summary["itzu"]["games"], 1)
            self.assertIn("best_diagnostic", summary["itzu"])
            self.assertTrue((args.out/"Base07/itzu/best_replay.json").exists())
            for name in ("Base17", "Base20", "Base21"):
                with self.assertRaises(ValueError):
                    probe.compare(env.engine, name, args)

    def test_symptom_flags(self):
        opening = dict(destruction=10)
        frame = dict(balloons=8, warden_coverage=.25)
        final = dict(tick=1000, stars=1, hall_hp_fraction=.8, troop_cards_left=2,
                     spell_cards_left=1, living_defenses=4, balloons=0, warden_coverage=None)
        report = probe.diagnostic(opening, [frame, final], final, end_tick=1000)
        self.assertIn("town_hall_survives", report["flags"])
        self.assertIn("balloons_gone_with_defenses_remaining", report["flags"])
        self.assertIn("low_sampled_warden_coverage", report["flags"])
        self.assertEqual(report["peak_balloons"], 8)


class ProtectionTests(unittest.TestCase):
    def test_danger_signal(self):
        from lalo_tactics import protection_need
        ward = dict(x=10, y=10, hp=40, max_hp=100)
        near = dict(x=11, y=11, hp=100, max_hp=100)
        far = dict(x=30, y=30, hp=100, max_hp=100)
        self.assertEqual(protection_need(ward, [near], [object()]), 'tome')
        self.assertEqual(protection_need(ward, [far], [object()]), 'freeze')
        self.assertIsNone(protection_need(ward, [near], []))
        self.assertIsNone(protection_need(ward, [], [object()]))
        healthy = dict(ward, hp=100)
        self.assertIsNone(protection_need(healthy, [near], [object()]))
        self.assertEqual(protection_need(healthy, [dict(near, hp=40), dict(near, hp=50)], [object()]), 'tome')

    def test_paired_benchmark(self):
        import json
        import protection_probe as paired
        env, _ = fixture('Base07')
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            args = SimpleNamespace(out=Path(temp), methods=['itzu'], seed=301, batch=1)
            result = paired.compare(env.engine, 'Base07', args)['itzu']
            pair, = json.loads((args.out/'Base07/itzu/pairs.json').read_text())
            a, b = pair['baseline'], pair['protected']
            self.assertEqual(a['seed'], b['seed'])
            self.assertEqual(a['params'], {k:v for k,v in b['params'].items() if k != 'protection'})
            self.assertEqual(a['protection_events'], [])
            self.assertGreater(result['protected']['event_counts']['early_warden'], 0)
            self.assertEqual(result['wins']+result['losses']+result['ties'], 1)
            self.assertTrue((args.out/'Base07/itzu/protected/best_replay.json').exists())
            with self.assertRaises(ValueError):
                paired.compare(env.engine, 'Base20', args)
