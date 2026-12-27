#!/usr/bin/env python3
# Builds and checks the Lalo army for the engine.
#
#   1. Load the engine catalogue (GET /api/army-catalogue) and find every part of the army by name.
#   2. Let the engine raise all levels to the maximum for town hall 19 (POST /api/army).
#   3. Insert the player's own equipment levels.
#   4. Validate the army and save it as data/armies/lalo_army.json.
#
# Usage (the Playground must be running):
#     python3 archive/lalo_army.py

import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from simulator import DEFAULT_LAYOUT, DEFAULT_SERVER, post

TOWN_HALL = 19
OUTPUT = Path(__file__).resolve().parents[1] / "data/armies/lalo_army.json"

# The game data is only available in the Codespace, so each part lists several possible names. The first
# match wins.

# Troops: (candidates, count)
UNITS = [
    (["Lava Hound"], 1),
    (["Inferno Dragon"], 3),
    (["Minion"], 4),
    (["Archer"], 3),
]
# Squads: (candidates, count, squad level)
SQUADS = [
    ([4_000_199, "Balloon Squad"], 16, 3),
]
# Spells: (candidates, count)
SPELLS = [
    (["Totem"], 2),
    (["Earthquake", "Earth Quake"], 3),
    (["Freeze"], 3),
    (["Root", "Overgrowth"], 1),
    (["Poison"], 1),
]
# Heroes: (candidates, [(equipment candidates, own level), ...])
HEROES = [
    (["Dragon Duke"], [(["Rocket Backpack", "Rocket"], 26), (["Fire Heart", "Fireheart"], 11)]),
    (["Archer Queen"], [(["Giant Arrow"], 18), (["Action Figure"], 27)]),
    (["Minion Prince"], [(["Dark Orb"], 18), (["Dark Crown"], 21)]),
    (["Grand Warden"], [(["Eternal Tome"], 18), (["Life Gem"], 18)]),
]
# Clan castle: siege machine with troops inside and clan castle spells
CASTLE_SIEGE = ["Air Troop Launcher"]
CASTLE_TROOPS = [(["Lava Hound"], 1), (["Dragon"], 1)]
CASTLE_SPELLS = [(["Haste"], 4)]


def find(group_rows: list, candidates: list, group: str) -> dict:
    """Find a catalogue row by exact id or name, then by partial name (ignoring case)."""
    for candidate in candidates:
        for row in group_rows:
            if row["id"] == candidate or row["name"] == candidate:
                return row
    for candidate in candidates:
        if isinstance(candidate, str):
            matches = [row for row in group_rows if candidate.lower() in row["name"].lower()]
            # Of several partial matches, take the shortest name ("Minion" instead of "Super Minion")
            if matches:
                return min(matches, key=lambda row: len(row["name"]))

    names = sorted(row["name"] for row in group_rows)
    print(f"\nNOT FOUND in '{group}': {candidates}")
    print(f"Available names in '{group}':\n  " + "\n  ".join(names))
    sys.exit(1)


def main():

    with urlopen(DEFAULT_SERVER + "/api/army-catalogue", timeout=60) as response:
        groups = json.load(response)["groups"]

    # Level 1 is a placeholder, the engine sets the real levels below
    units = [{"id": find(groups["units"], names, "units")["id"], "level": 1, "count": count}
             for names, count in UNITS]
    squads = [{"id": find(groups["squads"], names, "squads")["id"], "level": level, "count": count}
              for names, count, level in SQUADS]
    spells = [{"id": find(groups["spells"], names, "spells")["id"], "level": 1, "count": count}
              for names, count in SPELLS]
    heroes, my_equipment_levels = [], {}
    for names, equipment in HEROES:
        hero = find(groups["heroes"], names, "heroes")
        # Only equipment that this hero may carry
        allowed = [row for row in groups["equipment"] if hero["id"] in row["owners"]]
        items = []
        for item_names, level in equipment:
            item = find(allowed, item_names, f"equipment of {hero['name']}")
            items.append({"id": item["id"], "level": 1})
            my_equipment_levels[item["id"]] = level
        heroes.append({"id": hero["id"], "level": 1, "equipment": items})

    # Donated clan castle troops have the maximum level
    def castle_row(group, names, count):
        row = find(groups[group], names, group)
        return {"id": row["id"], "level": max(row["levels"]), "count": count}

    siege = find(groups["sieges"], CASTLE_SIEGE, "sieges")
    sieges = [{"id": siege["id"], "level": max(siege["levels"]), "count": 1,
               "garrison": [castle_row("units", names, count) for names, count in CASTLE_TROOPS]}]
    castle = {"units": [], "spells": [castle_row("spells", names, count) for names, count in CASTLE_SPELLS]}

    composition = {"format_version": 2, "units": units, "squads": squads, "spells": spells,
                   "sieges": sieges, "heroes": heroes, "castle": castle}

    # "uniform" with 100 % sets the maximum level for town hall 19
    try:
        maxed = post(DEFAULT_SERVER, "/api/army", {
            "composition": composition,
            "armyProgression": {"townHall": TOWN_HALL, "method": "uniform", "percent": 100}})["composition"]
    except HTTPError as error:
        print("The engine rejected the army:", error.read().decode("utf-8", errors="replace"))
        sys.exit(1)

    for hero in maxed["heroes"]:
        for item in hero["equipment"]:
            if item["id"] in my_equipment_levels:
                item["level"] = my_equipment_levels[item["id"]]

    try:
        checked = post(DEFAULT_SERVER, "/api/army", {"composition": maxed})["composition"]
    except HTTPError as error:
        print("The engine rejected the final army:", error.read().decode("utf-8", errors="replace"))
        sys.exit(1)
    OUTPUT.write_text(json.dumps(checked, indent=2, ensure_ascii=False), encoding="utf-8")

    names = {row["id"]: row["name"] for group in groups.values() for row in group}
    print(f"Army for town hall {TOWN_HALL} saved in {OUTPUT}:")
    for group in ("units", "squads", "spells", "sieges"):
        for row in checked[group]:
            extra = ""
            if row.get("garrison"):
                extra = " with " + ", ".join(f"{g['count']}x {names[g['id']]} L{g['level']}" for g in row["garrison"])
            print(f"  {group:7} {row['count']:>2}x {names[row['id']]} level {row['level']}{extra}")
    for row in checked.get("castle", {}).get("spells", []):
        print(f"  castle  {row['count']:>2}x {names[row['id']]} level {row['level']}")
    for hero in checked["heroes"]:
        gear = ", ".join(f"{item['id']} L{item['level']}" for item in hero["equipment"])
        print(f"  hero       {hero['id']} level {hero['level']} ({gear})")

    # Building names of the test base
    layout = json.loads(DEFAULT_LAYOUT.read_bytes())
    scene = post(DEFAULT_SERVER, "/api/scene", {"th": TOWN_HALL, "mode": "max", "document": layout})
    counts = {}
    for item in scene["objects"]:
        if item["kind"] not in ("wall", "trap"):
            key = (item["name"], item["buildingClass"])
            counts[key] = counts.get(key, 0) + 1
    print("\nBuildings of the test base (name, class, count):")
    for (name, building_class), count in sorted(counts.items(), key=lambda entry: str(entry[0])):
        print(f"  {name} | {building_class} | {count}")


if __name__ == "__main__":
    main()
