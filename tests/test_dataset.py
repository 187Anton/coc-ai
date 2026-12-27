"""Layout identity and dataset integrity."""
import contextlib
import copy
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import support
import multi_data
from defense_profile import ANGLES
from layout_identity import (
    BOARD_SIZE, check_placement, footprints, geometry_signature, settings_signature, wall_signature,
)
from orientation import DIRECTION_ANGLES, ORIENTATIONS, turn_direction, turn_point

BASES = support.REPOSITORY / "data/bases"


def load(name):
    return json.loads((BASES / f"{name}.json").read_bytes())


def items_of(document):
    return document["layout"]["boards"][0]["items"]


def turned(document, turn):
    """Rotate or mirror a complete base including its defense settings."""
    result = copy.deepcopy(document)
    positions = {}
    for item in items_of(result):
        width, height = footprints()[item["key"]]
        old = f"{item['x']},{item['y']}"
        item["x"], item["y"] = turn_point(item["x"], item["y"], turn, BOARD_SIZE, width, height)
        if old in document["defense"]["positions"]:
            value = document["defense"]["positions"][old]
            if item["key"] in ("Air Sweeper", "Firespitter"):
                value = turn_direction(value, turn)
            positions[f"{item['x']},{item['y']}"] = value
    result["defense"]["positions"] = positions
    return result


def exchange(document, first, second):
    """Exchange two buildings of equal size together with their settings."""
    result = copy.deepcopy(document)
    a = next(item for item in items_of(result) if item["key"] == first)
    b = next(item for item in items_of(result) if item["key"] == second)
    assert footprints()[first] == footprints()[second]
    here, there = f"{a['x']},{a['y']}", f"{b['x']},{b['y']}"
    (a["x"], a["y"]), (b["x"], b["y"]) = (b["x"], b["y"]), (a["x"], a["y"])
    positions = result["defense"]["positions"]
    values = {there: positions.pop(here, None), here: positions.pop(there, None)}
    positions.update({key: value for key, value in values.items() if value is not None})
    return result


class DatasetCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bases = self.root / "bases"
        shutil.copytree(BASES, self.bases)
        self.relations = self.root / "relations.json"
        self.relate()

    def relate(self, variants=(), distinct=()):
        self.relations.write_text(json.dumps(dict(
            format="coc-ai-layout-relations", version=1,
            variants=[dict(bases=names, reason="test") for names in variants],
            distinct=[dict(bases=names, reason="test") for names in distinct])))

    def save(self, name, document):
        (self.bases / f"{name}.json").write_text(json.dumps(document))

    def inspect(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return multi_data.inspect_dataset(self.bases, self.relations)


class LayoutIdentityTests(DatasetCase):
    def test_directions_match_the_engine(self):
        self.assertEqual(DIRECTION_ANGLES, ANGLES)

    def test_signatures_are_equal_in_all_orientations(self):
        for name in ("Base04", "Base17"):
            document = load(name)
            items, positions = items_of(document), document["defense"]["positions"]
            layouts = set()
            for turn in range(ORIENTATIONS):
                with self.subTest(name, turn=turn):
                    other = turned(document, turn)
                    check_placement(items_of(other))
                    layouts.add(tuple(sorted((i["key"], i["x"], i["y"]) for i in items_of(other))))
                    self.assertEqual(geometry_signature(items), geometry_signature(items_of(other)))
                    self.assertEqual(wall_signature(items), wall_signature(items_of(other)))
                    self.assertEqual(settings_signature(items, positions),
                                     settings_signature(items_of(other), other["defense"]["positions"]))
            self.assertEqual(len(layouts), ORIENTATIONS)

    def test_direction_has_to_turn_with_the_base(self):
        document = load("Base04")
        items, positions = items_of(document), document["defense"]["positions"]
        other = turned(document, 2)
        sweeper = next(i for i in items_of(other) if i["key"] == "Air Sweeper")
        changed = dict(other["defense"]["positions"])
        position = f"{sweeper['x']},{sweeper['y']}"
        changed[position] = turn_direction(changed[position], 6)
        self.assertNotEqual(settings_signature(items, positions), settings_signature(items_of(other), changed))

    def test_different_buildings_change_only_the_geometry(self):
        document = load("Base04")
        # A different Town Hall position changes the attack although all walls stay in place.
        other = exchange(document, "Town Hall", "Army Camp")
        check_placement(items_of(other))
        self.assertEqual(wall_signature(items_of(document)), wall_signature(items_of(other)))
        self.assertNotEqual(geometry_signature(items_of(document)), geometry_signature(items_of(other)))

    def test_level_does_not_change_the_identity(self):
        document = load("Base04")
        other = copy.deepcopy(items_of(document))
        other[0]["level"] -= 1
        self.assertEqual(geometry_signature(items_of(document)), geometry_signature(other))

    def test_board_limits_use_the_footprint(self):
        width, height = footprints()["Town Hall"]
        check_placement([dict(key="Town Hall", x=BOARD_SIZE - width, y=BOARD_SIZE - height)])
        for x, y in ((BOARD_SIZE - width + 1, 0), (0, BOARD_SIZE - height + 1), (-1, 0)):
            with self.subTest(x=x, y=y), self.assertRaisesRegex(ValueError, "outside the 44 x 44 board"):
                check_placement([dict(key="Town Hall", x=x, y=y)])


class DatasetTests(DatasetCase):
    def test_repository_dataset(self):
        with contextlib.redirect_stdout(io.StringIO()):
            layouts = multi_data.inspect_dataset()
        self.assertEqual({group: sum(row["group"] == group for row in layouts.values())
                          for group in ("training", "validation", "test")}, dict(training=13, validation=3, test=2))
        self.assertEqual(len({row["walls"] for row in layouts.values()}), len(layouts))

    def test_duplicate_in_every_orientation(self):
        for turn in range(ORIENTATIONS):
            with self.subTest(turn=turn):
                self.save("Base20", turned(load("Base04"), turn))
                with self.assertRaisesRegex(ValueError, r"Base20 \(test\) and Base04 \(training\) are the same "
                                                        "layout with the same defense settings"):
                    self.inspect()

    def test_duplicate_with_other_settings(self):
        document = turned(load("Base04"), 5)
        positions = document["defense"]["positions"]
        inferno = next(key for key, value in positions.items() if value == "multi")
        positions[inferno] = "single"
        self.save("Base17", document)
        with self.assertRaisesRegex(ValueError, "same layout with different defense settings"):
            self.inspect()

    def test_equal_walls_need_a_decision(self):
        for turn in range(ORIENTATIONS):
            with self.subTest(turn=turn):
                self.relate()
                self.save("Base18", turned(exchange(load("Base04"), "Town Hall", "Army Camp"), turn))
                with self.assertRaisesRegex(ValueError, "same walls but different objects.*layout_relations.json"):
                    self.inspect()
                self.relate(variants=[["Base04", "Base18"]])
                with self.assertRaisesRegex(ValueError, "known variants of one layout. Move them to the same group"):
                    self.inspect()
                self.relate(distinct=[["Base04", "Base18"]])
                self.assertEqual(self.inspect()["Base18"]["group"], "validation")

    def test_equal_walls_in_one_group_are_only_reported(self):
        self.save("Base05", exchange(load("Base04"), "Town Hall", "Army Camp"))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            multi_data.inspect_dataset(self.bases, self.relations)
        self.assertIn("Note: Base05 (training) and Base04 (training) have the same walls", output.getvalue())

    def test_known_variants_with_other_walls(self):
        self.relate(variants=[["Base04", "Base17"]])
        with self.assertRaisesRegex(ValueError, "known variants"):
            self.inspect()

    def test_distinct_does_not_allow_an_identical_layout(self):
        self.save("Base20", turned(load("Base04"), 3))
        self.relate(distinct=[["Base04", "Base20"]])
        with self.assertRaisesRegex(ValueError, "are the same layout"):
            self.inspect()

    def test_invalid_relations(self):
        for variants, distinct, message in (
                ([["Base04", "Base99"]], [], "Unknown bases"),
                ([["Base04", "Base05"], ["Base05", "Base06"]], [], "two families"),
                ([["Base04", "Base05"]], [["Base04", "Base05"]], "as variants and as distinct")):
            with self.subTest(message):
                self.relate(variants, distinct)
                with self.assertRaisesRegex(ValueError, message):
                    self.inspect()
        self.relations.unlink()
        with self.assertRaisesRegex(ValueError, "relations.json"):
            self.inspect()

    def test_missing_base(self):
        (self.bases / "Base18.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing bases.*Base18"):
            self.inspect()

    def test_invalid_layouts(self):
        overlap, outside, orphan = load("Base09"), load("Base09"), load("Base09")
        hall = next(i for i in items_of(overlap) if i["key"] == "Town Hall")
        wall = next(i for i in items_of(overlap) if i["key"] == "Wall")
        wall["x"], wall["y"] = hall["x"] + 1, hall["y"] + 1
        next(i for i in items_of(outside) if i["key"] == "Town Hall")["x"] = 42
        orphan["defense"]["positions"]["0,43"] = "multi"
        for document, message in ((overlap, "overlaps"), (outside, "outside"), (orphan, "without a building")):
            with self.subTest(message):
                self.save("Base09", document)
                with self.assertRaisesRegex(ValueError, f"Base09.json: .*{message}"):
                    self.inspect()

    def test_base_in_two_groups(self):
        with patch.dict(multi_data.GROUPS, validation=range(16, 20)):
            with self.assertRaisesRegex(ValueError, "Base16 is assigned to training and validation"):
                self.inspect()


if __name__ == "__main__":
    unittest.main()
