#!/usr/bin/env python3
"""Verteidigungs-Einstellungen einer Basis aus einer kurzen Beschreibung bauen.

Wofür: Im Village-Editor kann man Inferno Single/Multi, den Beschützer, die Helden auf den
Bannern, die Richtung von Feuerspucker/Luftfeger usw. NICHT einstellen. Ohne Angabe würfelt die
Engine diese Werte (fest pro Basis, aber eben nicht wie im echten Spiel).

Statt jedes Gebäude einzeln anzuklicken, schreibst du hier nur REGELN auf, z. B. "alle Infernos
multi", und dieses Modul macht daraus das Dokument, das die Engine versteht:
    {"format_version": 1, "placements": {"<Platz-ID>": <Wahl>, ...}}

Beispiel (defense_anton.json):
    {
      "format": "defense_spec",
      "inferno": "multi",                  # alle Inferno-Türme: "single" oder "multi"
      "x_bow": "air_ground",               # alle X-Bögen: "ground" oder "air_ground" (= Luft im Spiel)
      "gear_tower": "long_range",          # Multi-Gear-Tower: "long_range" oder "fast_attack"
      "guardian": "smasher",               # "longshot", "logger" oder "smasher" (höchstes Level)
      "crafting_station": "pult",          # Teil des Namens der Handwerks-Verteidigung
      "firespitter": ["7:30", "4:30"],     # erlaubte Richtungen als Uhrzeit auf dem Bildschirm
      "air_sweeper": ["7:30", "4:30"],
      "heroes": ["Dragon Duke", "Archer Queen", "Minion Prince", "Barbarian King"],
      "spell_tower": "rage",               # alle Zaubertürme: "rage", "poison", "invisibility", "earthquake"
      "castle": [{"name": "Ice Golem", "count": 1}, {"name": "Archer", "count": 9}],
                                           # Clan-Truppen der Basis (Level = höchstes im Spiel)
      "positions": {"25,15": "multi"},     # optional: einzelne Gebäude über ihre Position im Editor
                                           # (so speichert der Layout-Editor, siehe position_choice)
      "placements": {}                     # optional: einzelne Platz-IDs genau festlegen
    Was hier fehlt (z. B. Skelettfallen), würfelt die Engine.
    }

Richtungen als Uhrzeit: so, wie du die Basis im Spiel (und in der Playground-Ansicht) siehst.
12:00 = nach oben, 3:00 = nach rechts, 7:30 = nach links unten. Die Engine kennt nur 8 Richtungen
(Nord, Nordost, ...). Wir rechnen die Uhrzeit in die passende Engine-Richtung um.

Gibt es mehrere Richtungen in der Liste (z. B. 2 Feuerspucker, 2 Richtungen), bekommt jedes
Gebäude die Richtung, die am ehesten NACH AUSSEN zeigt (vom Basis-Zentrum weg). Das Skript gibt
am Anfang aus, was es gewählt hat. Stimmt etwas nicht, trägst du es unter "placements" ein.

Helden: die Banner werden im Uhrzeigersinn ab 12 Uhr (vom Zentrum aus gesehen) durchgezählt und
bekommen die Helden der Liste in dieser Reihenfolge. Auch das steht in der Ausgabe.
"""

import math

from defense_profile import ANGLES, guardians, hero_choices   # Engine-Werkzeuge (village-viewer)


def screen_vector(dx: float, dy: float) -> tuple[float, float]:
    """Raster-Richtung (dx, dy) -> Richtung auf dem Bildschirm (isometrische Ansicht).

    Genau wie iso() im Playground (viewer.js): x_bildschirm = x - y, y_bildschirm = x + y."""
    return dx - dy, dx + dy


def clock_vector(text: str) -> tuple[float, float]:
    """Uhrzeit "7:30" (oder 7.5) -> Richtung auf dem Bildschirm (y zeigt nach unten)."""
    if isinstance(text, (int, float)):
        hours = float(text)
    else:
        hour, _, minute = str(text).replace(",", ":").replace(".", ":").partition(":")
        hours = int(hour) + (int(minute) / 60 if minute and len(minute) == 2 else float("0." + minute) if minute else 0)
    angle = math.radians(hours % 12 * 30)          # 12 Uhr = 0°, im Uhrzeigersinn
    return math.sin(angle), -math.cos(angle)


def direction_from_clock(text) -> str:
    """Uhrzeit -> nächste der 8 Engine-Richtungen (east, southeast, ...)."""
    wanted = clock_vector(text)
    return max(ANGLES, key=lambda name: _cosine(wanted, _direction_screen(name)))


def _direction_screen(name: str) -> tuple[float, float]:
    angle = math.radians(ANGLES[name])             # Engine: 0° = +x, 90° = +y (Süd)
    return screen_vector(math.cos(angle), math.sin(angle))


def _cosine(a, b) -> float:
    return (a[0] * b[0] + a[1] * b[1]) / (math.hypot(*a) * math.hypot(*b) or 1)


def _center(item) -> tuple[float, float]:
    return item["x"] + (item.get("width") or 1) / 2, item["y"] + (item.get("height") or 1) / 2


def clock_of(item, base_center) -> float:
    """Wo liegt das Gebäude vom Zentrum aus gesehen, als Uhrzeit auf dem Bildschirm (0-12)?"""
    x, y = _center(item)
    sx, sy = screen_vector(x - base_center[0], y - base_center[1])
    return math.degrees(math.atan2(sx, -sy)) % 360 / 30


def clock_text(hours: float) -> str:
    whole = int(hours) or 12
    return f"{whole}:{int(round((hours - int(hours)) * 60)) % 60:02d}"


EDITOR_OFFSET = 3        # Editor-Feld 0 ist Engine-Feld 3 (rundherum liegen 3 Felder Rand)


def castle_roster(entries: list, units: dict) -> list[dict]:
    """Clan-Truppen mit Namen -> Engine-IDs, jeweils auf höchstem Level."""
    roster = []
    for entry in entries:
        wanted = entry["name"].lower()
        exact = [key for key, row in units.items() if row["name"].lower() == wanted]
        similar = [key for key, row in units.items() if wanted in row["name"].lower()]
        found = exact or similar
        if len(found) != 1:
            raise SystemExit(f"Clan-Truppe '{entry['name']}' nicht eindeutig. Treffer: "
                             f"{[units[key]['name'] for key in found] or 'keine'}")
        roster.append({"id": found[0], "level": units[found[0]]["levels"][-1], "count": entry["count"]})
    return roster


def position_choice(settings: dict, value, units: dict):
    """Eine Einstellung aus dem Layout-Editor -> Wert, den die Engine für dieses Gebäude erwartet."""
    role = settings["role"]
    if role in ("inferno", "x_bow", "gear_tower"):
        return {"mode": value}
    if role == "guardian":                              # Level = höchstes für dieses Rathaus
        return {"id": value, "level": max(level for level in guardians()[value]["levels"]
                                          if level <= settings["maxLevel"])}
    if role == "crafting_station" and isinstance(value, dict):
        return value                                    # {"id": Name, "levels": [Leben, Angriff, Effekt]}
    if role == "crafting_station":                      # nur der Name: alle Module auf höchstem Level
        return {"id": value, "levels": [levels[-1] for levels in settings["crafted"][value]["modules"]]}
    if role == "castle":
        return castle_roster(value, units)
    if role == "hero" and value["id"] == "none":        # Banner ohne Held
        return None
    return value                                        # Held mit Level, Zauberturm, Richtung, Skelettfalle


def build_document(spec: dict, scene: dict, groups: dict) -> tuple[dict, list[str]]:
    """Regeln -> Engine-Dokument. Gibt auch eine Liste mit Hinweisen zurück (zum Ausgeben)."""
    notes = []
    placements = {}
    buildings = [item for item in scene["objects"] if item.get("kind") == "building"]
    xs = [_center(item) for item in buildings] or [(0, 0)]
    base_center = (sum(x for x, _ in xs) / len(xs), sum(y for _, y in xs) / len(xs))
    town_hall = scene["generation"]["target_town_hall_level"]
    heroes = hero_choices(town_hall, groups)

    def by_role(role):
        return [item for item in scene["objects"] if (item.get("defense") or {}).get("role") == role]

    # --- Modus-Schalter: Inferno, X-Bogen (behalten ihre volle Munition) ---
    for role in ("inferno", "x_bow"):
        if role in spec:
            for item in by_role(role):
                if spec[role] not in item["defense"].get("options", ()):
                    raise SystemExit(f"{role}: '{spec[role]}' gibt es nicht, erlaubt: {item['defense'].get('options')}")
                placements[str(item["id"])] = {"mode": spec[role]}
    if "gear_tower" in spec:
        for item in by_role("gear_tower"):
            placements[str(item["id"])] = {"mode": spec["gear_tower"]}

    # --- Beschützer: Typ fest, Level = höchstes für dieses Rathaus ---
    if "guardian" in spec:
        for item in by_role("guardian"):
            levels = [level for level in guardians()[spec["guardian"]]["levels"]
                      if level <= item["defense"]["maxLevel"]]
            placements[str(item["id"])] = {"id": spec["guardian"], "level": levels[-1]}

    # --- Handwerks-Verteidigung: Name per Teilwort finden, alle Module auf höchstes Level ---
    if "crafting_station" in spec:
        for item in by_role("crafting_station"):
            crafted = item["defense"]["crafted"]
            matches = [name for name in crafted if spec["crafting_station"].lower() in name.lower()]
            if len(matches) != 1:
                notes.append(f"Handwerks-Verteidigung '{spec['crafting_station']}' nicht eindeutig gefunden. "
                             f"Zur Auswahl: {sorted(crafted)} -> bleibt gewürfelt")
                continue
            name = matches[0]
            placements[str(item["id"])] = {"id": name, "levels": [levels[-1] for levels in crafted[name]["modules"]]}

    # --- Zaubertürme: ein Zauber für alle ---
    if "spell_tower" in spec:
        for item in by_role("spell_tower"):
            if spec["spell_tower"] not in item["defense"]["options"]:
                raise SystemExit(f"Zauberturm: '{spec['spell_tower']}' gibt es nicht, "
                                 f"erlaubt: {item['defense']['options']}")
            placements[str(item["id"])] = spec["spell_tower"]

    # --- Clan-Truppen der Basis: Namen -> Engine-IDs ---
    if "castle" in spec:
        units = {key: row for key, row in groups["units"].items() if row.get("canDonate")}
        roster = castle_roster(spec["castle"], units)
        for item in by_role("castle"):
            capacity = item["defense"]["capacity"]
            used = sum(units[row["id"]]["space"] * row["count"] for row in roster)
            # Passt nicht alles rein? Dann die kleinsten Truppen (z. B. Bogenschützen) kürzen
            while used > capacity:
                smallest = min((row for row in roster if row["count"] > 0), key=lambda row: units[row["id"]]["space"])
                smallest["count"] -= 1
                used -= units[smallest["id"]]["space"]
            notes.append(f"Clanburg ({used}/{capacity} Plätze): " + ", ".join(
                f"{row['count']}x {units[row['id']]['name']} L{row['level']}" for row in roster if row["count"]))
            placements[str(item["id"])] = [row for row in roster if row["count"]]

    # --- Drehbare Verteidigungen: erlaubte Richtungen, jedes Gebäude nimmt die "äußerste" ---
    for role in ("firespitter", "air_sweeper"):
        if role not in spec:
            continue
        allowed = [direction_from_clock(text) for text in spec[role]]
        for item in by_role(role):
            options = [name for name in allowed if name in item["defense"]["options"]]
            if not options:
                notes.append(f"{item['name']}: keine der Richtungen {allowed} möglich "
                             f"(erlaubt: {item['defense']['options']}) -> bleibt gewürfelt")
                continue
            x, y = _center(item)
            outward = screen_vector(x - base_center[0], y - base_center[1])
            placements[str(item["id"])] = max(options, key=lambda name: _cosine(outward, _direction_screen(name)))

    # --- Helden auf den Bannern: Banner im Uhrzeigersinn ab 12 Uhr ---
    if "heroes" in spec:
        banners = sorted(by_role("hero"), key=lambda item: clock_of(item, base_center))
        if len(spec["heroes"]) > len(banners):
            notes.append(f"{len(spec['heroes'])} Helden, aber nur {len(banners)} Banner")
        for item, name in zip(banners, spec["heroes"]):
            if name not in heroes or not heroes[name]["levels"]:
                raise SystemExit(f"Held '{name}' unbekannt. Möglich: {sorted(heroes)}")
            placements[str(item["id"])] = {"id": name, "level": heroes[name]["levels"][-1]}

    # --- Einstellungen aus dem Layout-Editor: Schlüssel ist die Position "x,y" des Gebäudes ---
    if "positions" in spec:
        units = {key: row for key, row in groups["units"].items() if row.get("canDonate")}
        by_position = {f"{item['x'] - EDITOR_OFFSET},{item['y'] - EDITOR_OFFSET}": item
                       for item in scene["objects"] if item.get("defense")}
        for position, value in spec["positions"].items():
            if position not in by_position:
                raise SystemExit(f"Einstellung für Position {position}, aber dort steht kein passendes Gebäude")
            item = by_position[position]
            placements[str(item["id"])] = position_choice(item["defense"], value, units)

    # --- Einzelne Plätze genau festlegen (überschreibt alles oben) ---
    placements.update({str(key): value for key, value in spec.get("placements", {}).items()})

    # Hinweise: wo stehen die Gebäude, damit Anton die Zuordnung prüfen kann
    for item in scene["objects"]:
        if str(item["id"]) in placements and item["defense"]["role"] in ("firespitter", "air_sweeper", "hero"):
            notes.append(f"Platz {item['id']}: {item['name']} bei {clock_text(clock_of(item, base_center))} "
                         f"vom Zentrum -> {placements[str(item['id'])]}")
    # Was nirgends steht, würfelt die Engine. Das soll man sehen, denn es kann das Ergebnis verfälschen.
    missing = {}
    for item in scene["objects"]:
        if item.get("defense") and item["defense"]["role"] != "hero_hall" and str(item["id"]) not in placements:
            missing[item["name"]] = missing.get(item["name"], 0) + 1
    if missing:
        notes.append("Nicht angegeben, wird ausgewürfelt: " + ", ".join(f"{count}x {name}" for name, count in missing.items()))
    return {"format_version": 1, "placements": placements}, notes
