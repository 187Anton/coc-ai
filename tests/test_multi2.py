"""Integration test with a real network and short synthetic episodes."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import support  # noqa: F401  (sets the import paths)
import multi2
from multi_data import discover, report, score
from policy import LaloNet


class Arena:
    cards = [{"kind": "hero_ability"}, {"kind": "hero_ability"}]
    channels = ["deployable"]
    def __init__(self, engine, setup):
        self.setup = setup

    def count_numbers(self):
        return 2

    def reset(self):
        self.done = False
        self.actions = []
        return {"map": np.zeros((1, 50, 50), np.float32), "numbers": np.zeros(2, np.float32)}

    def card_mask(self):
        return np.ones(2, dtype=bool)

    def step(self, action):
        self.done = True
        self.actions.append(action)
        return None, 1 + action[0], True, dict(tick=1, stars=action[0]+1, destruction=60)

    def close(self):
        pass


class Tests(unittest.TestCase):
    def test_scoring(self):
        games = [dict(base=k, turn=0, reward=v, stars=3 if v > 2 else 1, destruction=100 if v > 2 else 50)
                 for k, v in [('a', 1), ('a', 1), ('b', 2.5)]]
        data = report(games)
        self.assertEqual(score(data), 1.75)
        self.assertEqual(data["bases"]["b"]["triple_pct"], 100)
        self.assertEqual(data["turns"]["0"]["stars"], [0, 2, 0, 1])

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "bases"
            shutil.copytree(multi2.ROOT / "data/bases", target)
            shutil.copyfile(target / "Base04.json", target / "Base20.json")
            with self.assertRaisesRegex(ValueError, "Same wall layout"):
                discover(target)

    def test_rotated_or_mirrored_duplicate(self):
        def quarter_turn(document):
            for item in document["layout"]["boards"][0]["items"]:
                item["x"], item["y"] = 43 - item["y"], item["x"]

        def transpose(document):
            for item in document["layout"]["boards"][0]["items"]:
                item["x"], item["y"] = item["y"], item["x"]

        for change in (quarter_turn, transpose):
            with self.subTest(change.__name__), tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "bases"
                shutil.copytree(multi2.ROOT / "data/bases", target)
                document = json.loads((target / "Base04.json").read_bytes())
                change(document)
                positions = {}
                for item in document["layout"]["boards"][0]["items"]:
                    positions[f"{item['x']},{item['y']}"] = "unused"
                document["defense"]["positions"] = positions
                (target / "Base20.json").write_text(json.dumps(document))
                with self.assertRaisesRegex(ValueError, "Same wall layout as Base04"):
                    discover(target)

    def test_run(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            start = Path(folder)
            out = start / "test"
            net = LaloNet(1, 2, 2)
            multi2.save_net(dict(settings=net.settings, weights=net.state_dict()), start / "net_best.pt")
            stack.enter_context(patch.object(multi2, "Engine", lambda workers: contextlib.nullcontext(object())))
            stack.enter_context(patch.object(multi2, "ENGINE_DIR", multi2.ROOT.parent / "clash-battle-engine"))
            stack.enter_context(patch("learn.prepare", return_value=(None, None)))
            stack.enter_context(patch("learn.LaloEnv", Arena))
            stack.enter_context(patch("bases.LaloEnv", Arena))
            prepared = stack.enter_context(patch("bases.prepare", return_value=(None, None)))
            stack.enter_context(patch.object(multi2.Multi, "save_replay"))
            def execute(*extra):
                argv = ["multi2", "--out", str(out), "--start", str(start), "--workers", "1",
                        "--exam-every", "2", "--minutes", "1", *extra]
                with patch.object(sys, "argv", argv):
                    multi2.main()

            # Each round costs 20 synthetic seconds here.
            clock = [0]
            original = multi2.Multi.train_round
            def step(*args):
                clock[0] += 20
                return original(*args)
            stack.enter_context(patch.object(multi2.Multi, "train_round", step))
            stack.enter_context(patch.object(multi2, "time", type("Clock", (), {"monotonic": lambda: clock[0]})))
            execute()
            checkpoint = multi2.torch.load(out / "improve.pt")
            self.assertEqual(len(checkpoint["history"]), 3)
            self.assertEqual(checkpoint["baseline"]["training"]["total"]["n"], 160)
            self.assertEqual(checkpoint["history"][1]["validation"]["total"]["n"], 80)
            self.assertTrue(checkpoint["optimizer"]["state"])
            self.assertEqual(len(checkpoint["history"][0]["training"]["turns"]), 8)
            self.assertNotIn("Base20.json", str(prepared.call_args_list))
            self.assertNotIn("Base21.json", str(prepared.call_args_list))
            with self.assertRaises(SystemExit):
                execute()
            execute("--resume")
            rows = json.loads((out / "history.json").read_text())
            self.assertEqual(len(rows), 6)
            best = multi2.torch.load(out / "net_best.pt")
            self.assertEqual(best["score"], max(score(r["validation"]) for r in
                [checkpoint["baseline"], *rows] if "validation" in r))
            execute("--final-test")
            self.assertEqual(json.loads((out / "final_test.json").read_text())["total"]["n"], 80)
            with self.assertRaises(SystemExit):
                execute("--resume")


if __name__ == "__main__":
    unittest.main()
