#!/usr/bin/env python3
"""
explore_tables.py - Print an overview of the engine's game_database.

  1. All tables (subfolders) with their number of files.
  2. Laboratory levels with the required town hall.
  3. Balloon levels with laboratory requirement and stats.
  4. Column names of a building, a trap, a hero and the clan castle.

Usage:
    python3 tools/explore_tables.py [path/to/game_database]
"""

import json
import sys
from pathlib import Path


DEFAULT_DATABASE = Path(
    "/workspaces/clash-battle-engine/extracts/derived/game-data-19.32.4/game_database"
)
DATABASE = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATABASE


def entity_files(table: str) -> list[Path]:
    """Return all object files of a table without administrative files such as manifest.json."""
    folder = DATABASE / table
    return sorted(
        path for path in folder.glob("*.json")
        if not path.name.startswith("_") and path.name != "manifest.json"
    )


def load_entity(path: Path) -> dict:
    """Load a JSON file as a dictionary."""
    return json.loads(path.read_text(encoding="utf-8"))


def find_entity(table: str, name: str) -> dict | None:
    """Find an object by its internal English name: first an exact match, then a partial match.
    Both ignore case. Returns None if nothing matches."""
    wanted = name.lower()
    partial_match = None
    for path in entity_files(table):
        entity = load_entity(path)
        entity_name = entity["identity"]["name"]
        if entity_name.lower() == wanted:
            return entity
        if partial_match is None and wanted in entity_name.lower():
            partial_match = entity
    return partial_match


def filled_rows(entity: dict) -> list[dict]:
    """Return the level rows with gaps filled. An empty field means "same value as in the previous row"."""
    last_values: dict[str, str] = {}
    result = []
    for row in entity["rows"]:
        raw_fields = row["raw_fields"]
        complete_row = {}
        for column, value in raw_fields.items():
            if value != "":
                last_values[column] = value
            complete_row[column] = last_values.get(column, "")
        result.append(complete_row)
    return result


def print_level_table(entity: dict, columns: list[str]) -> None:
    """Print one line per level with the requested columns. Missing columns are reported."""
    rows = filled_rows(entity)
    existing = [column for column in columns if column in rows[0]]
    missing = [column for column in columns if column not in rows[0]]
    if missing:
        print(f"  (missing columns: {', '.join(missing)})")
    print("  " + "".join(f"{column:>16}" for column in existing))
    for row in rows:
        print("  " + "".join(f"{row[column]:>16}" for column in existing))


def print_columns(entity: dict) -> None:
    """Print all column names of an object with the value of the first row."""
    rows = filled_rows(entity)
    print(f"  {len(rows)} level rows, {len(rows[0])} columns:")
    for column, value in rows[0].items():
        if value != "":
            shown = value if len(value) <= 50 else value[:47] + "..."
            print(f"    {column:<32} = {shown}")


def headline(text: str) -> None:
    """Print a visible heading."""
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


headline("1: Tables")

if not DATABASE.is_dir():
    sys.exit(f"Folder not found: {DATABASE}")

tables = sorted(folder.name for folder in DATABASE.iterdir() if folder.is_dir())
for table in tables:
    print(f"  {table:<32} {len(entity_files(table)):>5} files")


headline("2: Laboratory - levels and required town hall")

laboratory = find_entity("buildings", "Laboratory")
if laboratory:
    print(f"  Data id: {laboratory['identity']['global_id']}")
    print_level_table(laboratory, ["BuildingLevel", "TownHallLevel", "Hitpoints", "BuildTimeD"])
else:
    print("  Laboratory not found")


headline("3: Balloon - levels, laboratory requirement, stats")

balloon = find_entity("troops", "Balloon")
if balloon:
    print_level_table(balloon, ["VisualLevel", "LaboratoryLevel", "Hitpoints", "Damage", "DPS"])
    print("\n  All columns of the balloon:")
    print_columns(balloon)
else:
    print("  Balloon not found")


headline("4a: Defensive building (Archer Tower)")
archer_tower = find_entity("buildings", "Archer Tower")
if archer_tower:
    print_columns(archer_tower)

headline("4b: Trap (Giant Bomb)")
if "traps" in tables:
    giant_bomb = find_entity("traps", "Giant Bomb") or find_entity("traps", "Bomb")
    if giant_bomb:
        print_columns(giant_bomb)
else:
    print("  No folder 'traps', see the table list above.")

headline("4c: Hero (Archer Queen)")
archer_queen = find_entity("heroes", "Archer Queen")
if archer_queen:
    print_level_table(archer_queen, ["VisualLevel", "RequiredTownHallLevel", "RequiredHeroTavernLevel", "Hitpoints"])
    print()
    print_columns(archer_queen)

headline("4d: Clan castle (internal name 'Alliance Castle')")
clan_castle = find_entity("buildings", "Alliance Castle") or find_entity("buildings", "Clan Castle")
if clan_castle:
    print(f"  Found as: {clan_castle['identity']['name']}")
    print_level_table(clan_castle, ["BuildingLevel", "TownHallLevel", "HousingSpace",
                                    "HousingSpaceAlt", "AltHousingSpace"])
    print()
    print_columns(clan_castle)
else:
    print("  Clan castle not found")

print("\nDone.")
