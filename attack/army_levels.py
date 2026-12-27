"""Apply level, troop and pet overrides to an army using the engine catalogue."""
import json


def simple(name):
    """Normalize a name for comparison: lower case letters and digits only."""
    return "".join(char for char in str(name).lower() if char.isalnum())


def find_row(rows, name, group):
    """Find a catalogue row by exact or partial name. Ambiguous names raise an error with all options."""
    exact = [row for row in rows if simple(row["name"]) == simple(name)]
    similar = [row for row in rows if simple(name) in simple(row["name"])]
    found = exact or similar
    if len(found) != 1:
        raise SystemExit(f"'{name}' does not match exactly one entry in group {group}. "
                         f"Available: {sorted(row['name'] for row in rows)}")
    return found[0]


def check_level(row, level):
    if row.get("levels") and level not in row["levels"]:
        raise SystemExit(f"{row['name']}: level {level} does not exist (available: {row['levels']})")
    return level


def apply_levels(army, edits, catalogue):
    """Apply army changes from a levels file. Names are the English catalogue names. Two forms:

      {"Dragon Duke": 25}
      {"levels": {...}, "replace": {"Lava Hound": "Ice Hound"}, "pets": {"Dragon Duke": ["Phoenix", 10]}}
    """
    army = json.loads(json.dumps(army))
    if "levels" not in edits and "replace" not in edits and "pets" not in edits:
        edits = {"levels": edits}
    levels = edits.get("levels", {})
    groups = catalogue["groups"]
    # A replaced troop keeps its count and gets the highest level unless "levels" sets one.
    for old, new in edits.get("replace", {}).items():
        for group in ("units", "squads", "spells", "sieges"):
            rows = {row["id"]: row for row in groups.get(group, [])}
            for entry in army.get(group, []):
                if simple(rows.get(entry["id"], {}).get("name")) == simple(old):
                    row = find_row(groups[group], new, group)
                    entry["id"], entry["level"] = row["id"], max(row.get("levels") or [entry["level"]])
                    print(f"  {old} -> {row['name']}")
    used = set()
    for group in ("units", "squads", "spells", "sieges", "heroes"):
        rows = {row["id"]: row for row in groups.get(group, [])}
        for entry in army.get(group, []):
            row = rows.get(entry["id"], {"name": entry["id"]})
            for name, level in levels.items():
                if simple(name) == simple(row["name"]):
                    entry["level"] = check_level(row, level)
                    used.add(name)
    unknown = set(levels) - used
    if unknown:
        raise SystemExit(f"Not in the army: {sorted(unknown)}")
    heroes = {row["id"]: row for row in groups.get("heroes", [])}
    for hero_name, (pet_name, pet_level) in edits.get("pets", {}).items():
        hero = next((entry for entry in army.get("heroes", [])
                     if simple(heroes.get(entry["id"], {"name": entry["id"]})["name"]) == simple(hero_name)), None)
        if hero is None:
            raise SystemExit(f"Hero '{hero_name}' is not in the army")
        pet = find_row(groups.get("pets", []), pet_name, "pets")
        hero["pet"] = {"id": pet["id"], "level": check_level(pet, pet_level)}
        print(f"  {hero_name}: pet {pet['name']} level {pet_level}")
    return army
