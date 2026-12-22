"""Offline regression checks for the local Base01 v3 artifacts. No APK required."""
from collections import Counter
import json
from pathlib import Path
import os
import unittest

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("COC_BASE01_DIR", ROOT / "local-test"))


@unittest.skipUnless((DATA / "Base01-v3.draft.json").exists(), "Set COC_BASE01_DIR to the v3 folder")
class Base01Test(unittest.TestCase):
    def test_artifacts(self):
        def read(name):
            return json.loads((DATA / name).read_bytes())

        draft = read("Base01-v3.draft.json")
        export = read("Base01-v3.json")
        self.assertEqual([draft["active"], draft["turns"]], [1, 3])
        self.assertEqual(sorted(v["n"] for v in draft["series"]), [1, 2, 3])
        items = draft["layout"]["boards"][0]["items"]
        self.assertEqual(len(items), 479)
        self.assertEqual(Counter(i.pop("variant", None) for i in items),
                         Counter({None: 477, "fast_attack": 1, "multi_mortar": 1}))
        self.assertEqual(draft["layout"], export)
        self.assertEqual(read("Base01-v3-defense.json"),
                         {"format": "defense_spec", "gear_tower": "fast_attack"})
        counts = Counter(i["key"] for i in items)
        for key, n in {"Wall":350, "Firespitter":2, "Bomb Tower":2,
                       "Giga Bomb":1, "Guardian Building":1, "Crafting Station":1,
                       "Mortar":4, "Air Defense":5, "Ricochet Cannon":3}.items():
            self.assertEqual(counts[key], n, key)
        self.assertEqual(sorted(i["level"] for i in items if i["key"] == "Air Defense"),
                         [1, 17, 17, 17, 17])
        if (DATA / "Base01.json").exists():
            def walls(doc):
                return sorted((i["x"], i["y"], i["level"])
                              for i in doc["boards"][0]["items"] if i["key"] == "Wall")
            self.assertEqual(walls(export), walls(read("Base01.json")))


if __name__ == "__main__":
    unittest.main()
