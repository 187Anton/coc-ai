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

import multi3 as m
import serve
from engine_live import Battle
from lalo_tactics import staged_count, cone, SQUAD, DUKE


class FixtureBattle(Battle):
    def __enter__(self):
        self.actors = []
        return self

    def __exit__(self, *errors):
        pass

    def deploy(self, kind, source, x, y):
        super().deploy(kind, source, x, y)
        if kind in ("hero", "squad", "troop"):
            if kind == "hero":
                source = self.engine.library.groups["heroes"][source]["nativeId"]
            if kind == "squad":
                source = 4000005
            self.actors.append(dict(team=0, data_id=source, x=x, y=y, hp=100, max_hp=100,
                                    id=1+len(self.actors)))

    def step_to(self, tick):
        self.tick = min(tick, self.end_tick)
        actors = self.actors.copy()
        if self.tick < 2400:
            for a in self.actors:
                if a["data_id"] == 4000005:
                    actors.append(dict(a, team=1, data_id=28000001, id=900))
                    break
        self.state = dict(actors=actors, buildings={}, stars=0, destruction=0,
                          tick=self.tick, rejected=[], finished=self.tick >= self.end_tick)
        self.queued.clear()
        return self.state


class FixtureEngine(m.Engine):
    def battle(self, setup):
        return FixtureBattle(self, setup)


def fixture(name):
    engine = FixtureEngine()
    engine.sprites = serve.Sprites(serve.DERIVED / "village-viewer/assets", None)
    engine.library = serve.CompositionLibrary(serve.DERIVED / "village-viewer/compositions", engine.sprites)
    with contextlib.redirect_stdout(io.StringIO()):
        setup, _ = m.prepare(engine, f"bases/{name}.json")
    env = m.LaloEnv(engine, setup)
    return env, m.Layout(env)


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
