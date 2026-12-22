#!/usr/bin/env python3
# max_levels.py - Setzt in einem Layout aus dem Village-Editor ALLE Gebäude und Fallen
# auf das höchste Level, das bei Rathaus 19 erlaubt ist.
#
# Warum? Im Editor bekommt jedes Gebäude das Level, mit dem du es setzt. Für die Simulation
# zählt der Editor-Export genau so (der Regler "Building levels 100 %" wirkt dort nicht).
# Statt jedes Gebäude einzeln hochzustellen, baust du die Basis mit irgendeinem Level
# nach und lässt dieses Skript danach alles auf Maximum setzen.
#
# Regel (wie in data_model.py): höchstes Level, dessen Zeile "TownHallLevel" <= 19 ist.
# Leere Felder in den Spieltabellen erben den Wert der Zeile davor.
#
# Aufruf im Codespace:
#     cd /workspaces/clash-battle-engine
#     .tools/clash-playground-linux-venv/bin/python /workspaces/coc-ai/tools/max_levels.py /workspaces/coc-ai/data/bases/meine_basis.json
# Ergebnis: meine_basis_max.json daneben. Die importierst du im Playground mit "Import a layout".

import json
import sys
from pathlib import Path

ENGINE_DIR = Path("/workspaces/clash-battle-engine")
sys.path.insert(0, str(ENGINE_DIR / "tools/village-viewer"))

from village_editor import catalogue      # noqa: E402  (Engine: welcher Editor-Name steckt in welcher Datei)

TOWN_HALL = 19


def max_level(path, town_hall=TOWN_HALL):
    """Höchstes Level dieses Gebäudes, das bei diesem Rathaus-Level gebaut werden darf."""
    rows = json.loads(Path(path).read_bytes())["rows"]
    best, required = 1, None
    for level, row in enumerate(rows, start=1):
        value = row["raw_fields"].get("TownHallLevel", "")
        if value != "":                      # leer = wie die Zeile davor
            required = int(value)
        if required is None or required <= town_hall:
            best = level
    return best


def main():
    source = Path(sys.argv[1])
    layout = json.loads(source.read_text(encoding="utf-8"))
    _, files = catalogue()                   # Editor-Name -> (Tabelle, Datei in game_database)
    changed = 0
    for item in layout["boards"][0]["items"]:
        if item["key"] == "Town Hall":
            new_level = TOWN_HALL               # die Simulation verlangt genau Rathaus 19
        else:
            new_level = max_level(files[item["key"]][1])
        if item["level"] != new_level:
            item["level"] = new_level
            changed += 1
    target = source.with_name(source.stem + "_max.json")
    target.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{changed} von {len(layout['boards'][0]['items'])} Teilen hochgestuft -> {target}")


if __name__ == "__main__":
    main()
