#!/usr/bin/env python3
# base_file.py - Eine Basis aus dem Layout-Editor laden.
#
# Der Knopf "Für die KI speichern" im Editor schreibt EINE Datei mit zwei Teilen:
#     {"format": "coc-ai-base", "name": ..., "layout": {...}, "defense": {...}}
#   layout  = welches Gebäude steht wo (das versteht der Playground)
#   defense = Einstellungen wie Inferno-Modus, Helden, Clanburg (das versteht defense_spec.py)
# Ältere Dateien enthalten nur das Layout. Dafür gibt es weiter eine eigene Verteidigungs-Datei.

import json
from pathlib import Path


def load_base(path, defense_path=None):
    """Gibt (Layout, Verteidigungs-Einstellungen) zurück.

    Eine ausdrücklich angegebene Verteidigungs-Datei hat Vorrang vor den Einstellungen in der Basis.
    Steht nirgends etwas, ist der zweite Wert None, und die Engine würfelt die Einstellungen aus."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    defense = None
    if document.get("format") == "coc-ai-base":
        document, defense = document["layout"], document["defense"]
    if defense_path:
        defense = json.loads(Path(defense_path).read_text(encoding="utf-8"))
    return document, defense
