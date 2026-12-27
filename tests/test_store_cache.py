"""The cached ranker inputs give exactly the weights of a full archive decode."""
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import support  # noqa: F401  (sets the import paths)
import benchmark_simulation
import continuous
import continuous_strategy
from continuous_store import pack


def fill(store, rng, count, start=0):
    for index in range(start, start + count):
        public = index % 4 == 0
        base = ("Base04", "Base08", "Base12")[index % 3]
        features = [rng.uniform(-1, 1) for _ in range(12)]
        candidate = dict(public_features=features) if public else dict(features=features, params=dict(seed=index))
        if index % 11 == 0:
            candidate.pop("public_features", None) if not public else None
        row = dict(valid=index % 7 != 0, stars=rng.randrange(4), destruction=rng.randrange(101),
                   actions=[[rng.randrange(20), rng.randrange(2500)] for _ in range(30)])
        if index % 13 == 0:
            row.pop("stars")
        ident = ("public-" if public else "offline-") + f"{index:05}"
        store.add(ident, base, f"setup{index % 2}", candidate, row)


class StoreCacheTests(unittest.TestCase):
    def test_benchmark_preserves_configured_archive(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "experience.sqlite"
            store = continuous.Store(path, {"schema": 4, "seed": 123})
            fill(store, random.Random(5), 120)
            store.close()
            before = path.read_bytes()
            report = {}
            benchmark_simulation.run_storage(SimpleNamespace(archive=path), report)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(report["storage"]["rows"], 120)
            self.assertTrue(report["storage"]["offline_weights_identical"])
            self.assertTrue(report["storage"]["strategic_weights_identical"])

    def test_weights_match_full_decode_before_and_after_new_rows(self):
        rng = random.Random(3)
        with TemporaryDirectory() as folder:
            store = continuous.Store(Path(folder) / "archive", {})
            fill(store, rng, 120)
            for added in (0, 40, 1):
                if added:
                    fill(store, rng, added, start=1000 + added)
                original = continuous.fit_ranker(store.experiences())
                cached = continuous.fit_ranker(store.ranker_inputs())
                self.assertTrue(np.array_equal(original, cached))
                strategic = continuous.fit_ranker(
                    (i, b, s, dict(features=c["public_features"]), r) for i, b, s, c, r in store.strategic_experiences())
                self.assertTrue(np.array_equal(strategic, continuous_strategy.fit(store, continuous.fit_ranker)))
                self.assertEqual([row[:3] for row in store.experiences()], [row[:3] for row in store.ranker_inputs()])
                self.assertEqual([row[:3] for row in store.strategic_experiences()],
                                 [row[:3] for row in store.strategic_ranker_inputs()])
            store.close()

    def test_rows_added_by_another_connection_are_seen(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "archive"
            store = continuous.Store(path, {})
            fill(store, random.Random(1), 20)
            self.assertEqual(len(store.ranker_inputs()), 20)
            other = continuous.Store(path, {})
            fill(other, random.Random(2), 5, start=500)
            other.close()
            self.assertEqual(len(store.ranker_inputs()), 25)
            store.close()

    def test_too_few_rows_still_return_none(self):
        with TemporaryDirectory() as folder:
            store = continuous.Store(Path(folder) / "archive", {})
            store.db.execute("INSERT INTO experience VALUES(?,?,?,?,?)",
                             ("x", "Base04", "s", pack(dict(features=[1.0])), pack(dict(valid=True))))
            self.assertIsNone(continuous.fit_ranker(store.ranker_inputs()))
            store.close()


if __name__ == "__main__":
    unittest.main()
