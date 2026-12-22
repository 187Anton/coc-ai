"""Offline regression checks for the local Base01 v3 and v4 artifacts. No APK required."""
from collections import Counter
import json
from pathlib import Path
import os
import unittest

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("COC_BASE01_DIR", ROOT / "local-test"))


class Base01Test(unittest.TestCase):
    def test_v3(self):
        self.check_version("v3", 479)

    def test_v4(self):
        self.check_version("v4", 500)

    def check_version(self, version, total):
        if not (DATA / f"Base01-{version}.draft.json").exists():
            self.skipTest(f"Set COC_BASE01_DIR to the {version} folder")
        def read(name):
            return json.loads((DATA / name).read_bytes())

        draft = read(f"Base01-{version}.draft.json")
        export = read(f"Base01-{version}.json")
        self.assertEqual([draft["active"], draft["turns"]], [1, 3])
        self.assertEqual(sorted(v["n"] for v in draft["series"]), [1, 2, 3])
        items = draft["layout"]["boards"][0]["items"]
        self.assertEqual(len(items), total)
        self.assertEqual(Counter(i.pop("variant", None) for i in items),
                         Counter({None: total - 2, "fast_attack": 1, "multi_mortar": 1}))
        self.assertEqual(draft["layout"], export)
        self.assertEqual(read(f"Base01-{version}-defense.json"),
                         {"format": "defense_spec", "gear_tower": "fast_attack"})
        counts = Counter(i["key"] for i in items)
        for key, n in {"Wall":350, "Firespitter":2, "Bomb Tower":2,
                       "Giga Bomb":1, "Guardian Building":1, "Crafting Station":1,
                       "Mortar":4, "Air Defense":5, "Ricochet Cannon":3}.items():
            self.assertEqual(counts[key], n, key)
        self.assertEqual(sorted(i["level"] for i in items if i["key"] == "Air Defense"),
                         [1, 17, 17, 17, 17])
        if version == "v4":
            for key, n in {"Air Bomb": 8, "Bomb": 8, "Giant Bomb": 8,
                           "Tornado Trap": 1, "Skeleton Trap": 4, "Spring Trap": 10,
                           "Seeking Air Mine": 9, "Builders Hut": 5, "BOBs Hut": 1}.items():
                self.assertEqual(counts[key], n, key)
            spots = {(i["x"], i["y"]): i["key"] for i in items}
            self.assertEqual(len(spots), total)
            self.assertEqual(spots[15, 19], "Tornado Trap")
            self.assertEqual(spots[24, 39], "Skeleton Trap")
            self.assertEqual(spots[34, 23], "Seeking Air Mine")
        if (DATA / "Base01.json").exists():
            def walls(doc):
                return sorted((i["x"], i["y"], i["level"])
                              for i in doc["boards"][0]["items"] if i["key"] == "Wall")
            self.assertEqual(walls(export), walls(read("Base01.json")))


if __name__ == "__main__":
    unittest.main()
