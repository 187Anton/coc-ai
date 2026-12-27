"""Echte Layouts, Armee, Aktionsmasken und Befehlsübersetzung, synthetische Kampfzustände."""
import contextlib
import io
import json
import sys
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path
from types import SimpleNamespace

from support import fixture
import multi3 as m
from lalo_tactics import staged_count, cone, SQUAD, DUKE


class Tests(unittest.TestCase):
    def test_decisions(self):
        self.assertEqual(staged_count(True, 4, 6), 2)
        self.assertEqual(staged_count(False, 4, 6), 6)
        self.assertEqual(staged_count(True, 12, 6), 6)
        item = dict(name="Air Sweeper", id=1, defense={"initial": "east"}, x=8, y=8, width=2, height=2)
        self.assertTrue(cone(item, (16,9), {}))
        self.assertFalse(cone(item, (2,9), {}))

    def test_cli(self):
        env, _ = fixture("Base07")
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d)
            net = m.LaloNet(len(env.channels), env.count_numbers(), len(env.cards))
            m.torch.save(dict(settings=net.settings, weights=net.state_dict()), root/"net.pt")
            argv = ["multi3", "--net", str(root/"net.pt"), "--out", str(root/"run"),
                    "--batch", "2", "--generations", "1"]
            with patch.object(m, "Engine", lambda workers: contextlib.nullcontext(env.engine)), \
                    patch.object(sys, "argv", argv):
                m.main()
                result = json.loads((root/"run/comparison.json").read_text())
                self.assertEqual(set(result["results"]), {"Base07", "Base10"})
                for group in result["results"].values():
                    self.assertEqual(set(group), set(m.METHODS))
                    self.assertTrue(all(row["all"]["games"] == 2 for row in group.values()))
                argv.append("--resume")
                m.main()
                self.assertEqual(result, json.loads((root/"run/comparison.json").read_text()))

    def test_real_layouts(self):
        m.torch.set_num_threads(1)
        for name in ("Base07", "Base10"):
            env, layout = fixture(name)
            args = SimpleNamespace(seed=41, batch=2, generations=2, workers=2, methods=["itzu","selinho"])
            self.assertGreaterEqual(len(layout.openings), 12)
            with tempfile.TemporaryDirectory() as d:
                folder = Path(d)
                result = m.compare(env, layout, None, folder, args)
                for method in args.methods:
                    self.assertEqual(result[method]["all"]["games"], 4)
                    rows = json.loads((folder/method/"games.json").read_text())
                    self.assertTrue((folder/method/"best_replay.json").exists())
                    for row in rows:
                        self.assertEqual(row["moves"][0][1], DUKE)
                        self.assertEqual(sum(cmd[1] == SQUAD for cmd in row["moves"]), 16)
                self.assertEqual(result, m.compare(env, layout, None, folder, args))
            net = m.LaloNet(len(env.channels), env.count_numbers(), len(env.cards))
            for method in ("multi2","hybrid"):
                job = m.candidates(method, len(layout.openings), args, 0, [])[0]
                row = m.fight(env, layout, net, method, job)
                self.assertTrue(row["moves"])


if __name__ == "__main__":
    unittest.main()
