#!/usr/bin/env python3
"""Build the defense settings of a base from a short description.

The village layout cannot store settings such as Inferno mode, guardian, banner heroes or
the direction of rotating defenses. The engine draws missing values from a fixed seed.
This module turns rules into the document the engine expects:
    {"format_version": 1, "placements": {"<placement ID>": <choice>, ...}}

All keys except "format" are optional:
    {
      "format": "defense_spec",
      "inferno": "multi",                  # "single" or "multi"
      "x_bow": "air_ground",               # "ground" or "air_ground"
      "gear_tower": "long_range",          # "long_range" or "fast_attack"
      "guardian": "smasher",               # "longshot", "logger" or "smasher", highest level
      "crafting_station": "pult",          # part of the crafted defense name
      "firespitter": ["7:30", "4:30"],     # allowed directions as clock positions on screen
      "air_sweeper": ["7:30", "4:30"],
      "heroes": ["Dragon Duke", "Archer Queen", "Minion Prince", "Barbarian King"],
      "spell_tower": "rage",               # "rage", "poison", "invisibility" or "earthquake"
      "castle": [{"name": "Ice Golem", "count": 1}, {"name": "Archer", "count": 9}],
      "positions": {"25,15": "multi"},     # single buildings by editor position (see position_choice)
      "placements": {}                     # single placement IDs, overrides everything else
    }

Clock positions refer to the base as seen on screen: 12:00 is up, 3:00 is right. They map to
the nearest of the eight engine directions. With several allowed directions, each building
takes the one that points outwards most. Banners are counted clockwise from 12 o'clock around
the base centre and receive the heroes in list order.
"""

import math

from defense_profile import ANGLES, guardians, hero_choices


def screen_vector(dx: float, dy: float) -> tuple[float, float]:
    """Convert a grid direction to the isometric screen, like iso() in the playground (viewer.js)."""
    return dx - dy, dx + dy


def clock_vector(text: str) -> tuple[float, float]:
    """Convert a clock position such as "7:30" or 7.5 to a screen direction (y points down)."""
    if isinstance(text, (int, float)):
        hours = float(text)
    else:
        hour, _, minute = str(text).replace(",", ":").replace(".", ":").partition(":")
        hours = int(hour) + (int(minute) / 60 if minute and len(minute) == 2 else float("0." + minute) if minute else 0)
    angle = math.radians(hours % 12 * 30)
    return math.sin(angle), -math.cos(angle)


def direction_from_clock(text) -> str:
    """Nearest of the eight engine directions for a clock position."""
    wanted = clock_vector(text)
    return max(ANGLES, key=lambda name: _cosine(wanted, _direction_screen(name)))


def _direction_screen(name: str) -> tuple[float, float]:
    angle = math.radians(ANGLES[name])             # engine: 0 degrees = +x, 90 degrees = +y
    return screen_vector(math.cos(angle), math.sin(angle))


def _cosine(a, b) -> float:
    return (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b) or 1)


def _center(item) -> tuple[float, float]:
    return item["x"] + (item.get("width") or 1) / 2, item["y"] + (item.get("height") or 1) / 2


def clock_of(item, base_center) -> float:
    """Clock position (0-12) of a building as seen from the base centre on screen."""
    x, y = _center(item)
    sx, sy = screen_vector(x - base_center[0], y - base_center[1])
    return math.degrees(math.atan2(sx, -sy)) % 360 / 30


def clock_text(hours: float) -> str:
    whole = int(hours) or 12
    return f"{whole}:{int(round((hours - int(hours)) * 60)) % 60:02d}"


EDITOR_OFFSET = 3        # editor cell 0 is engine cell 3


def castle_roster(entries: list, units: dict) -> list[dict]:
    """Convert clan castle troop names to engine IDs at their highest level."""
    roster = []
    for entry in entries:
        wanted = entry["name"].lower()
        exact = [key for key, row in units.items() if row["name"].lower() == wanted]
        similar = [key for key, row in units.items() if wanted in row["name"].lower()]
        found = exact or similar
        if len(found) != 1:
            raise SystemExit(f"Clan castle troop '{entry['name']}' is ambiguous or unknown. Matches: "
                             f"{[units[key]['name'] for key in found] or 'none'}")
        roster.append({"id": found[0], "level": units[found[0]]["levels"][-1], "count": entry["count"]})
    return roster


def position_choice(settings: dict, value, units: dict):
    """Convert a layout editor setting to the value the engine expects for this building."""
    role = settings["role"]
    if role in ("inferno", "x_bow", "gear_tower"):
        return {"mode": value}
    if role == "guardian":                              # highest level for this town hall
        return {"id": value, "level": max(level for level in guardians()[value]["levels"]
                                          if level <= settings["maxLevel"])}
    if role == "crafting_station" and isinstance(value, dict):
        return value                                    # {"id": name, "levels": [health, attack, effect]}
    if role == "crafting_station":                      # name only: all modules at the highest level
        return {"id": value, "levels": [levels[-1] for levels in settings["crafted"][value]["modules"]]}
    if role == "castle":
        return castle_roster(value, units)
    if role == "hero" and value["id"] == "none":        # banner without a hero
        return None
    return value


def build_document(spec: dict, scene: dict, groups: dict) -> tuple[dict, list[str]]:
    """Convert rules to an engine document. Also returns notes to print."""
    notes = []
    placements = {}
    buildings = [item for item in scene["objects"] if item.get("kind") == "building"]
    xs = [_center(item) for item in buildings] or [(0, 0)]
    base_center = (sum(x for x, _ in xs) / len(xs), sum(y for _, y in xs) / len(xs))
    town_hall = scene["generation"]["target_town_hall_level"]
    heroes = hero_choices(town_hall, groups)

    def by_role(role):
        return [item for item in scene["objects"] if (item.get("defense") or {}).get("role") == role]

    # Mode switches keep their full ammunition.
    for role in ("inferno", "x_bow"):
        if role in spec:
            for item in by_role(role):
                if spec[role] not in item["defense"].get("options", ()):
                    raise SystemExit(f"{role}: '{spec[role]}' does not exist, allowed: {item['defense'].get('options')}")
                placements[str(item["id"])] = {"mode": spec[role]}
    if "gear_tower" in spec:
        for item in by_role("gear_tower"):
            placements[str(item["id"])] = {"mode": spec["gear_tower"]}

    if "guardian" in spec:
        for item in by_role("guardian"):
            levels = [level for level in guardians()[spec["guardian"]]["levels"]
                      if level <= item["defense"]["maxLevel"]]
            placements[str(item["id"])] = {"id": spec["guardian"], "level": levels[-1]}

    if "crafting_station" in spec:
        for item in by_role("crafting_station"):
            crafted = item["defense"]["crafted"]
            matches = [name for name in crafted if spec["crafting_station"].lower() in name.lower()]
            if len(matches) != 1:
                notes.append(f"Crafted defense '{spec['crafting_station']}' does not match exactly one option. "
                             f"Available: {sorted(crafted)}. The engine draws one.")
                continue
            name = matches[0]
            placements[str(item["id"])] = {"id": name, "levels": [levels[-1] for levels in crafted[name]["modules"]]}

    if "spell_tower" in spec:
        for item in by_role("spell_tower"):
            if spec["spell_tower"] not in item["defense"]["options"]:
                raise SystemExit(f"Spell tower: '{spec['spell_tower']}' does not exist, "
                                 f"allowed: {item['defense']['options']}")
            placements[str(item["id"])] = spec["spell_tower"]

    if "castle" in spec:
        units = {key: row for key, row in groups["units"].items() if row.get("canDonate")}
        roster = castle_roster(spec["castle"], units)
        for item in by_role("castle"):
            capacity = item["defense"]["capacity"]
            used = sum(units[row["id"]]["space"] * row["count"] for row in roster)
            # Remove the smallest troops while the roster exceeds the capacity.
            while used > capacity:
                smallest = min((row for row in roster if row["count"] > 0), key=lambda row: units[row["id"]]["space"])
                smallest["count"] -= 1
                used -= units[smallest["id"]]["space"]
            notes.append(f"Clan castle ({used}/{capacity} housing space): " + ", ".join(
                f"{row['count']}x {units[row['id']]['name']} L{row['level']}" for row in roster if row["count"]))
            placements[str(item["id"])] = [row for row in roster if row["count"]]

    # Each rotating defense takes the allowed direction that points outwards most.
    for role in ("firespitter", "air_sweeper"):
        if role not in spec:
            continue
        allowed = [direction_from_clock(text) for text in spec[role]]
        for item in by_role(role):
            options = [name for name in allowed if name in item["defense"]["options"]]
            if not options:
                notes.append(f"{item['name']}: none of the directions {allowed} is possible "
                             f"(allowed: {item['defense']['options']}). The engine draws one.")
                continue
            x, y = _center(item)
            outward = screen_vector(x - base_center[0], y - base_center[1])
            placements[str(item["id"])] = max(options, key=lambda name: _cosine(outward, _direction_screen(name)))

    if "heroes" in spec:
        banners = sorted(by_role("hero"), key=lambda item: clock_of(item, base_center))
        if len(spec["heroes"]) > len(banners):
            notes.append(f"{len(spec['heroes'])} heroes, but only {len(banners)} banners")
        for item, name in zip(banners, spec["heroes"]):
            if name not in heroes or not heroes[name]["levels"]:
                raise SystemExit(f"Hero '{name}' is unknown. Available: {sorted(heroes)}")
            placements[str(item["id"])] = {"id": name, "level": heroes[name]["levels"][-1]}

    # Settings from the layout editor, keyed by the building position "x,y"
    if "positions" in spec:
        units = {key: row for key, row in groups["units"].items() if row.get("canDonate")}
        by_position = {f"{item['x'] - EDITOR_OFFSET},{item['y'] - EDITOR_OFFSET}": item
                       for item in scene["objects"] if item.get("defense")}
        for position, value in spec["positions"].items():
            if position not in by_position:
                raise SystemExit(f"Setting for position {position}, but no matching building stands there")
            item = by_position[position]
            placements[str(item["id"])] = position_choice(item["defense"], value, units)

    placements.update({str(key): value for key, value in spec.get("placements", {}).items()})

    for item in scene["objects"]:
        if str(item["id"]) in placements and item["defense"]["role"] in ("firespitter", "air_sweeper", "hero"):
            notes.append(f"Placement {item['id']}: {item['name']} at {clock_text(clock_of(item, base_center))} "
                         f"from the centre: {placements[str(item['id'])]}")
    # Drawn values can distort a comparison with the real base, so they are always reported.
    missing = {}
    for item in scene["objects"]:
        if item.get("defense") and item["defense"]["role"] != "hero_hall" and str(item["id"]) not in placements:
            missing[item["name"]] = missing.get(item["name"], 0) + 1
    if missing:
        notes.append("Not specified, drawn by the engine: " + ", ".join(f"{count}x {name}" for name, count in missing.items()))
    return {"format_version": 1, "placements": placements}, notes
