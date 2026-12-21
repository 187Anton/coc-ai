#!/usr/bin/env python3
# lalo_army.py - Antons Lalo-Armee für die Engine bauen und prüfen.
#
# Was das Skript macht:
#   1. Holt den Katalog der Engine (GET /api/army-catalogue): alle Truppen, Squads,
#      Zauber, Belagerungsmaschinen, Helden und Ausrüstungen mit ihren IDs und Levels.
#   2. Sucht darin jedes Teil deiner Armee über seinen ENGLISCHEN Namen aus den Spieldaten.
#      Findet es einen Namen nicht, zeigt es alle Namen dieser Gruppe an. Dann trägst du
#      den richtigen Namen unten in ARMY_NAMES ein und startest neu.
#   3. Lässt die Engine alle Level auf das Maximum für Rathaus 19 setzen
#      (POST /api/army mit "armyProgression", Code in troop_progression.py).
#   4. Setzt danach DEINE Ausrüstungs-Level ein (Raketenrucksack 26 usw.).
#   5. Lässt die fertige Armee noch einmal von der Engine prüfen und speichert sie
#      als lalo_army.json. Diese Datei benutzt lalo_strategy.py.
#
# Aufruf (Playground muss laufen):
#     cd /workspaces/clash-battle-engine
#     python3 /workspaces/coc-ai/lalo_army.py

import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from simulator import DEFAULT_LAYOUT, DEFAULT_SERVER, post

TOWN_HALL = 19
OUTPUT = Path("lalo_army.json")

# ---------------------------------------------------------------------------
# Deine Armee. Links: Gruppe in der Engine. Namen = englische Namen aus den Spieldaten.
# Zu jedem Teil gibt es mehrere Namens-Kandidaten, weil ich die genauen Namen nicht
# kenne (die Spieldaten liegen nur in deinem Codespace). Der erste Treffer gewinnt.
# ---------------------------------------------------------------------------

# Truppen: (Kandidaten, Anzahl)
UNITS = [
    (["Lava Hound"], 1),
    (["Inferno Dragon"], 3),
    (["Minion"], 4),
    (["Archer"], 3),
]
# Squads: (Kandidaten, Anzahl, Squad-Level). Die ID 4000199 kennen wir aus squads.txt.
SQUADS = [
    ([4_000_199, "Balloon Squad"], 16, 3),
]
# Zauber: (Kandidaten, Anzahl)
SPELLS = [
    (["Totem"], 2),
    (["Earthquake", "Earth Quake"], 3),
    (["Freeze"], 3),
    (["Root", "Overgrowth"], 1),
    (["Poison"], 1),
]
# Helden: (Kandidaten, [(Ausrüstungs-Kandidaten, dein Level), ...])
HEROES = [
    (["Dragon Duke"], [(["Rocket Backpack", "Rocket"], 26), (["Fire Heart", "Fireheart"], 11)]),
    (["Archer Queen"], [(["Giant Arrow"], 18), (["Action Figure"], 27)]),
    (["Minion Prince"], [(["Dark Orb"], 18), (["Dark Crown"], 21)]),
    (["Grand Warden"], [(["Eternal Tome"], 18), (["Life Gem"], 18)]),
]
# Clanburg: Belagerungsmaschine mit Truppen darin, dazu Clanburg-Zauber.
# "Himmelsbrecher" heißt englisch vermutlich "Sky Wrecker" (nicht sicher!).
CASTLE_SIEGE = ["Sky Wrecker", "Skywrecker", "Sky Breaker"]
CASTLE_TROOPS = [(["Lava Hound"], 1), (["Dragon"], 1)]
CASTLE_SPELLS = [(["Haste"], 4)]


def find(group_rows: list, candidates: list, group: str) -> dict:
    """Ein Teil im Katalog finden. Zuerst exakte ID/Name, dann Teilwort (Groß/klein egal)."""
    for candidate in candidates:
        for row in group_rows:
            if row["id"] == candidate or row["name"] == candidate:
                return row
    for candidate in candidates:
        if isinstance(candidate, str):
            matches = [row for row in group_rows if candidate.lower() in row["name"].lower()]
            # Bei mehreren Teiltreffern den kürzesten Namen nehmen ("Minion" statt "Super Minion")
            if matches:
                return min(matches, key=lambda row: len(row["name"]))
    # Nichts gefunden -> alle Namen dieser Gruppe zeigen und abbrechen
    names = sorted(row["name"] for row in group_rows)
    print(f"\nNICHT GEFUNDEN in '{group}': {candidates}")
    print(f"Verfügbare Namen in '{group}':\n  " + "\n  ".join(names))
    sys.exit(1)


def main():
    # 1. Katalog holen (GET-Anfrage, darum urlopen direkt statt post)
    with urlopen(DEFAULT_SERVER + "/api/army-catalogue", timeout=60) as response:
        groups = json.load(response)["groups"]

    # 2. Alles im Katalog suchen und eine Armee im Format 2 bauen.
    #    Level 1 ist nur ein Platzhalter, Schritt 3 setzt die echten Level.
    units = [{"id": find(groups["units"], names, "units")["id"], "level": 1, "count": count}
             for names, count in UNITS]
    squads = [{"id": find(groups["squads"], names, "squads")["id"], "level": level, "count": count}
              for names, count, level in SQUADS]
    spells = [{"id": find(groups["spells"], names, "spells")["id"], "level": 1, "count": count}
              for names, count in SPELLS]
    heroes, my_equipment_levels = [], {}
    for names, equipment in HEROES:
        hero = find(groups["heroes"], names, "heroes")
        # Nur Ausrüstung, die dieser Held tragen darf ("owners")
        allowed = [row for row in groups["equipment"] if hero["id"] in row["owners"]]
        items = []
        for item_names, level in equipment:
            item = find(allowed, item_names, f"Ausrüstung von {hero['name']}")
            items.append({"id": item["id"], "level": 1})
            my_equipment_levels[item["id"]] = level
        heroes.append({"id": hero["id"], "level": 1, "equipment": items})

    # Clanburg: Level auf das höchste vorhandene Level setzen (gespendet = maximal)
    def castle_row(group, names, count):
        row = find(groups[group], names, group)
        return {"id": row["id"], "level": max(row["levels"]), "count": count}

    siege = find(groups["sieges"], CASTLE_SIEGE, "sieges")
    sieges = [{"id": siege["id"], "level": max(siege["levels"]), "count": 1,
               "garrison": [castle_row("units", names, count) for names, count in CASTLE_TROOPS]}]
    castle = {"units": [], "spells": [castle_row("spells", names, count) for names, count in CASTLE_SPELLS]}

    composition = {"format_version": 2, "units": units, "squads": squads, "spells": spells,
                   "sieges": sieges, "heroes": heroes, "castle": castle}

    # 3. Engine setzt Maximal-Level für Rathaus 19 ("uniform" + 100 % = ganz oben)
    try:
        maxed = post(DEFAULT_SERVER, "/api/army", {
            "composition": composition,
            "armyProgression": {"townHall": TOWN_HALL, "method": "uniform", "percent": 100}})["composition"]
    except HTTPError as error:
        print("Engine lehnt die Armee ab:", error.read().decode("utf-8", errors="replace"))
        sys.exit(1)

    # 4. Deine echten Ausrüstungs-Level einsetzen
    for hero in maxed["heroes"]:
        for item in hero["equipment"]:
            if item["id"] in my_equipment_levels:
                item["level"] = my_equipment_levels[item["id"]]

    # 5. Fertige Armee prüfen lassen (validate) und speichern
    try:
        checked = post(DEFAULT_SERVER, "/api/army", {"composition": maxed})["composition"]
    except HTTPError as error:
        print("Engine lehnt die fertige Armee ab:", error.read().decode("utf-8", errors="replace"))
        sys.exit(1)
    OUTPUT.write_text(json.dumps(checked, indent=2, ensure_ascii=False), encoding="utf-8")

    # Übersicht ausgeben, damit du die Level mit dem Spiel vergleichen kannst
    names = {row["id"]: row["name"] for group in groups.values() for row in group}
    print(f"Armee für Rathaus {TOWN_HALL} gespeichert in {OUTPUT}:")
    for group in ("units", "squads", "spells", "sieges"):
        for row in checked[group]:
            extra = ""
            if row.get("garrison"):
                extra = " mit " + ", ".join(f"{g['count']}x {names[g['id']]} L{g['level']}" for g in row["garrison"])
            print(f"  {group:7} {row['count']:>2}x {names[row['id']]} Level {row['level']}{extra}")
    for row in checked.get("castle", {}).get("spells", []):
        print(f"  castle  {row['count']:>2}x {names[row['id']]} Level {row['level']}")
    for hero in checked["heroes"]:
        gear = ", ".join(f"{item['id']} L{item['level']}" for item in hero["equipment"])
        print(f"  hero       {hero['id']} Level {hero['level']} ({gear})")

    # Zusatz für lalo_strategy.py: Welche Gebäudenamen hat die Testbasis?
    # Die Schablone sucht später z. B. "Air Defense" oder "Clan Castle" über diese Namen.
    layout = json.loads(DEFAULT_LAYOUT.read_bytes())
    scene = post(DEFAULT_SERVER, "/api/scene", {"th": TOWN_HALL, "mode": "max", "document": layout})
    counts = {}
    for item in scene["objects"]:
        if item["kind"] not in ("wall", "trap"):
            key = (item["name"], item["buildingClass"])
            counts[key] = counts.get(key, 0) + 1
    print("\nGebäude der Testbasis (Name, Klasse, Anzahl):")
    for (name, building_class), count in sorted(counts.items(), key=lambda entry: str(entry[0])):
        print(f"  {name} | {building_class} | {count}")


if __name__ == "__main__":
    main()
