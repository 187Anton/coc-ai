"""Apply level, troop and pet overrides to an army using the engine catalogue."""
import json


def simple(name):
    """Name zum Vergleichen: klein, ohne Leerzeichen/Bindestriche ("Greedy Raven" = "greedyraven")."""
    return "".join(char for char in str(name).lower() if char.isalnum())


def find_row(rows, name, group):
    """Zeile im Engine-Katalog per Name finden (genau oder als Teilwort). Sonst Fehler mit allen Namen."""
    exact = [row for row in rows if simple(row["name"]) == simple(name)]
    similar = [row for row in rows if simple(name) in simple(row["name"])]
    found = exact or similar
    if len(found) != 1:
        raise SystemExit(f"'{name}' in Gruppe {group} nicht eindeutig gefunden. "
                         f"Möglich: {sorted(row['name'] for row in rows)}")
    return found[0]


def check_level(row, level):
    if row.get("levels") and level not in row["levels"]:
        raise SystemExit(f"{row['name']}: Level {level} gibt es nicht (möglich: {row['levels']})")
    return level


def apply_levels(army, edits, catalogue):
    """Deine Armee-Änderungen eintragen (Datei für --levels). Zwei Formen:
      - einfach: {"Name": Level, ...}, z. B. {"Dragon Duke": 25}
      - ausführlich: {"levels": {...},
                      "replace": {"Lava Hound": "Ice Hound"},          (Truppe austauschen)
                      "pets": {"Dragon Duke": ["Phoenix", 10], ...}}   (Held -> [Pet, Level])
    Namen = englische Namen aus dem Engine-Katalog. Unbekannte Namen -> Fehler mit Liste."""
    army = json.loads(json.dumps(army))
    if "levels" not in edits and "replace" not in edits and "pets" not in edits:
        edits = {"levels": edits}
    levels = edits.get("levels", {})
    groups = catalogue["groups"]
    # 1. Truppen austauschen (z. B. Lavahund -> Eishund). Anzahl bleibt, Level = höchstes, falls nicht angegeben.
    for old, new in edits.get("replace", {}).items():
        for group in ("units", "squads", "spells", "sieges"):
            rows = {row["id"]: row for row in groups.get(group, [])}
            for entry in army.get(group, []):
                if simple(rows.get(entry["id"], {}).get("name")) == simple(old):
                    row = find_row(groups[group], new, group)
                    entry["id"], entry["level"] = row["id"], max(row.get("levels") or [entry["level"]])
                    print(f"  {old} -> {row['name']}")
    # 2. Level setzen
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
        raise SystemExit(f"Diese Namen stehen nicht in der Armee: {sorted(unknown)}")
    # 3. Pets an die Helden hängen (die Engine kann Pets: attack_plan.py setzt sie in den Avatar)
    heroes = {row["id"]: row for row in groups.get("heroes", [])}
    for hero_name, (pet_name, pet_level) in edits.get("pets", {}).items():
        hero = next((entry for entry in army.get("heroes", [])
                     if simple(heroes.get(entry["id"], {"name": entry["id"]})["name"]) == simple(hero_name)), None)
        if hero is None:
            raise SystemExit(f"Held '{hero_name}' ist nicht in der Armee")
        pet = find_row(groups.get("pets", []), pet_name, "pets")
        hero["pet"] = {"id": pet["id"], "level": check_level(pet, pet_level)}
        print(f"  {hero_name}: Pet {pet['name']} Level {pet_level}")
    return army
