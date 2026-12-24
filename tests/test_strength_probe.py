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
