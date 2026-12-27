"""Orientation-independent identity of a base layout, usable without the engine.

geometry_signature covers the type and footprint of every object. Two bases with the same
signature are the same layout, possibly rotated or mirrored. Levels and defense settings are
not part of it, because an upgraded or reconfigured base is still the same layout.

wall_signature covers only the walls. Equal walls indicate a related layout, but the
buildings may be arranged differently.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from orientation import DIRECTION_ANGLES, ORIENTATIONS, turn_direction, turn_point

EDITOR_PAGE = Path(__file__).resolve().parents[1] / "editor/index.html"
BOARD_SIZE = 44
DIRECTIONAL = {"Air Sweeper", "Firespitter"}


@lru_cache(maxsize=1)
def footprints():
    """Width and height of each object type, from the catalogue embedded in the editor."""
    page = EDITOR_PAGE.read_text(encoding="utf-8")
    catalogue = page.split('<script id="catalogue" type="application/json">')[1].split("</script>")[0]
    return {key: (entry["w"], entry["h"]) for key, entry in json.loads(catalogue).items()}


def check_placement(items):
    """Raise ValueError for unknown objects, positions outside the board and overlaps."""
    sizes = footprints()
    used = {}
    for item in items:
        key, x, y = item["key"], item["x"], item["y"]
        if key not in sizes:
            raise ValueError(f"Unknown object type {key!r}")
        if type(x) is not int or type(y) is not int:
            raise ValueError(f"{key} has invalid coordinates {x},{y}")
        width, height = sizes[key]
        if not (0 <= x <= BOARD_SIZE - width and 0 <= y <= BOARD_SIZE - height):
            raise ValueError(f"{key} at {x},{y} reaches outside the {BOARD_SIZE} x {BOARD_SIZE} board")
        for column in range(x, x + width):
            for row in range(y, y + height):
                if (column, row) in used:
                    raise ValueError(f"{key} at {x},{y} overlaps {used[column, row]}")
                used[column, row] = f"{key} at {x},{y}"


def _turned(items, turn):
    sizes = footprints()
    result = []
    for item in items:
        width, height = sizes[item["key"]]
        x, y = turn_point(item["x"], item["y"], turn, size=BOARD_SIZE, width=width, height=height)
        result.append((item["key"], x, y))
    return tuple(sorted(result))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def geometry_signature(items):
    """Same value for a complete layout in all eight orientations."""
    return _digest(min(_turned(items, turn) for turn in range(ORIENTATIONS)))


def wall_signature(items):
    """Same value for the wall layout in all eight orientations."""
    return geometry_signature([item for item in items if item["key"] == "Wall"])


def settings_signature(items, positions):
    """Same value for equal defense settings of the same layout in all eight orientations.

    Directions of Air Sweepers and Firespitters turn with the base. The order of clan castle
    troops is irrelevant. The value is only meaningful for layouts with equal geometry."""
    sizes = footprints()
    settings = []
    for item in items:
        position = f"{item['x']},{item['y']}"
        if position in positions:
            value = positions[position]
            if isinstance(value, list):
                value = sorted(value, key=lambda entry: json.dumps(entry, sort_keys=True))
            settings.append((item, value))
    variants = []
    for turn in range(ORIENTATIONS):
        turned = []
        for item, value in settings:
            width, height = sizes[item["key"]]
            x, y = turn_point(item["x"], item["y"], turn, size=BOARD_SIZE, width=width, height=height)
            if item["key"] in DIRECTIONAL and value in DIRECTION_ANGLES:
                value = turn_direction(value, turn)
            turned.append((item["key"], x, y, json.dumps(value, sort_keys=True)))
        # The geometry fixes the orientation, so equal settings in a different place do not match.
        variants.append((_turned(items, turn), tuple(sorted(turned))))
    return _digest(min(variants))


def content_digest(items, positions):
    """Exact content relevant for a battle, independent of names and file formatting."""
    return _digest([sorted(json.dumps(item, sort_keys=True) for item in items), positions])
