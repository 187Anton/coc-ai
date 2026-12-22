#!/usr/bin/env python3
"""
explore_tables.py - Aufgabe 2.1: die game_database der Engine erkunden.

Was dieses Skript macht (jeder Schritt ist unten als eigener Block markiert):
  Schritt 1: Alle Tabellen (= Unterordner) auflisten und Dateien zählen.
  Schritt 2: Das Labor laden und pro Level "BuildingLevel" + "TownHallLevel" zeigen.
  Schritt 3: Den Ballon laden und pro Level Labor-Anforderung + Werte zeigen.
  Schritt 4: Die Spaltennamen von Gebäude, Falle, Held und Clanburg ausgeben.

Aufruf im Codespace (dauert nur ein paar Sekunden):
    cd /workspaces/coc-ai
    python3 tools/explore_tables.py                # Ausgabe im Terminal
    python3 tools/explore_tables.py > tables.txt   # Ausgabe in eine Datei speichern

Hinweis zu Namen: Alle Variablennamen sind Englisch, die Erklärungen Deutsch.
"""

import json      # JSON-Dateien lesen
import sys       # Kommandozeilen-Argumente
from pathlib import Path   # bequemer Umgang mit Pfaden

# ---------------------------------------------------------------------------
# Pfad zur Datenbank. Optional als erstes Argument überschreibbar, z. B. wenn
# du den Ordner später auf deinen Mac oder PC kopierst:
#     python3 tools/explore_tables.py ~/Downloads/game_database
# ---------------------------------------------------------------------------
DEFAULT_DATABASE = Path(
    "/workspaces/clash-battle-engine/extracts/derived/game-data-19.32.4/game_database"
)
DATABASE = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATABASE


# ===========================================================================
# Hilfsfunktionen
# ===========================================================================

def entity_files(table: str) -> list[Path]:
    """Alle Objekt-Dateien einer Tabelle (ohne Verwaltungsdateien wie manifest.json).

    Die Engine überspringt Dateien, die mit "_" anfangen; das machen wir auch.
    """
    folder = DATABASE / table
    return sorted(
        path for path in folder.glob("*.json")
        if not path.name.startswith("_") and path.name != "manifest.json"
    )


def load_entity(path: Path) -> dict:
    """Eine JSON-Datei laden und als Python-dict zurückgeben."""
    return json.loads(path.read_text(encoding="utf-8"))


def find_entity(table: str, name: str) -> dict | None:
    """Ein Objekt über seinen (internen, englischen) Namen finden.

    Erst wird exakt gesucht (ohne Groß/Klein), dann "Name enthält Suchwort".
    Gibt None zurück, wenn nichts passt.
    """
    wanted = name.lower()
    partial_match = None
    for path in entity_files(table):
        entity = load_entity(path)
        entity_name = entity["identity"]["name"]
        if entity_name.lower() == wanted:
            return entity                       # exakter Treffer: sofort fertig
        if partial_match is None and wanted in entity_name.lower():
            partial_match = entity              # merken, falls kein exakter kommt
    return partial_match


def filled_rows(entity: dict) -> list[dict]:
    """Die Level-Zeilen mit aufgefüllten Lücken.

    WICHTIG: In den Spieltabellen steht ein Wert oft nur in der ersten Zeile.
    Ein leeres Feld ("") bedeutet dann "gleicher Wert wie in der Zeile davor".
    Ohne dieses Auffüllen würdest du z. B. bei Level 5 keine Trefferpunkte sehen.
    """
    last_values: dict[str, str] = {}   # merkt sich den letzten nicht-leeren Wert je Spalte
    result = []
    for row in entity["rows"]:
        raw_fields = row["raw_fields"]
        complete_row = {}
        for column, value in raw_fields.items():
            if value != "":
                last_values[column] = value     # neuer Wert: merken
            complete_row[column] = last_values.get(column, "")
        result.append(complete_row)
    return result


def print_level_table(entity: dict, columns: list[str]) -> None:
    """Eine kleine Tabelle ausgeben: eine Zeile pro Level, nur die gewünschten Spalten.

    Spalten, die es in diesem Objekt gar nicht gibt, werden mit einem Hinweis
    übersprungen (so siehst du sofort, wenn ein Spaltenname anders heißt).
    """
    rows = filled_rows(entity)
    existing = [column for column in columns if column in rows[0]]
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        print(f"  (Spalten nicht vorhanden: {', '.join(missing)})")
    # Kopfzeile, jede Spalte 16 Zeichen breit
    print("  " + "".join(f"{column:>16}" for column in existing))
    for row in rows:
        print("  " + "".join(f"{row[column]:>16}" for column in existing))


def print_columns(entity: dict) -> None:
    """Alle Spaltennamen eines Objekts ausgeben, mit Beispielwert aus der ersten Zeile."""
    rows = filled_rows(entity)
    print(f"  {len(rows)} Level-Zeilen, {len(rows[0])} Spalten:")
    for column, value in rows[0].items():
        if value != "":                      # leere Spalten weglassen, sonst wird es zu lang
            shown = value if len(value) <= 50 else value[:47] + "..."
            print(f"    {column:<32} = {shown}")


def headline(text: str) -> None:
    """Eine gut sichtbare Überschrift ausgeben."""
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


# ===========================================================================
# Schritt 1: Tabellen auflisten und zählen
# ===========================================================================
headline("Schritt 1: Welche Tabellen gibt es?")

if not DATABASE.is_dir():
    sys.exit(f"Ordner nicht gefunden: {DATABASE}")

tables = sorted(folder.name for folder in DATABASE.iterdir() if folder.is_dir())
for table in tables:
    print(f"  {table:<32} {len(entity_files(table)):>5} Dateien")


# ===========================================================================
# Schritt 2: Das Labor (global_id 1000007)
# Frage: Welches Labor-Level ist bei welchem Rathaus erlaubt?
# ===========================================================================
headline("Schritt 2: Labor - Level und benötigtes Rathaus")

laboratory = find_entity("buildings", "Laboratory")
if laboratory:
    print(f"  Datei-ID: {laboratory['identity']['global_id']}")
    print_level_table(laboratory, ["BuildingLevel", "TownHallLevel", "Hitpoints", "BuildTimeD"])
else:
    print("  Labor nicht gefunden")


# ===========================================================================
# Schritt 3: Der Ballon (eine Truppe)
# Frage: Welches Labor-Level braucht welches Ballon-Level, und welche Werte hat es?
# ===========================================================================
headline("Schritt 3: Ballon - Level, Labor-Anforderung, Werte")

balloon = find_entity("troops", "Balloon")
if balloon:
    print_level_table(balloon, ["VisualLevel", "LaboratoryLevel", "Hitpoints", "Damage", "DPS"])
    print("\n  Alle Spalten des Ballons (so findest du die richtige Schadens-Spalte):")
    print_columns(balloon)
else:
    print("  Ballon nicht gefunden")


# ===========================================================================
# Schritt 4: Spalten von Gebäude, Falle, Held und Clanburg
# ===========================================================================
headline("Schritt 4a: Ein Verteidigungsgebäude (Bogenschützenturm)")
archer_tower = find_entity("buildings", "Archer Tower")
if archer_tower:
    print_columns(archer_tower)

headline("Schritt 4b: Eine Falle (Riesenbombe)")
# Fallen könnten in einem eigenen Ordner "traps" liegen. Wir prüfen das.
if "traps" in tables:
    giant_bomb = find_entity("traps", "Giant Bomb") or find_entity("traps", "Bomb")
    if giant_bomb:
        print_columns(giant_bomb)
else:
    print("  Kein Ordner 'traps' - schau in der Liste aus Schritt 1, wo Fallen liegen.")

headline("Schritt 4c: Ein Held (Bogenschützenkönigin)")
archer_queen = find_entity("heroes", "Archer Queen")
if archer_queen:
    print_level_table(archer_queen, ["VisualLevel", "RequiredTownHallLevel", "RequiredHeroTavernLevel", "Hitpoints"])
    print()
    print_columns(archer_queen)

headline("Schritt 4d: Clanburg (intern heißt sie oft 'Alliance Castle')")
clan_castle = find_entity("buildings", "Alliance Castle") or find_entity("buildings", "Clan Castle")
if clan_castle:
    print(f"  Gefunden als: {clan_castle['identity']['name']}")
    print_level_table(clan_castle, ["BuildingLevel", "TownHallLevel", "HousingSpace",
                                    "HousingSpaceAlt", "AltHousingSpace"])
    print()
    print_columns(clan_castle)
else:
    print("  Clanburg nicht gefunden - suche mit: grep -l -i castle buildings/*.json")

print("\nFertig.")
