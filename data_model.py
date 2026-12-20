# data_model.py
# Unser eigenes, sauberes Datenmodell über der game_database der Engine.
from dataclasses import dataclass, field
from pathlib import Path
import json
import os

DATABASE = Path(os.environ.get(
    "COC_DATABASE",
    "/workspaces/clash-battle-engine/extracts/derived/game-data-19.32.4/game_database",
)).expanduser()

# Visible level column and prerequisite columns for each database folder.
CATEGORY_RULES = {
    "buildings": ("BuildingLevel", ("TownHallLevel",)),
    "traps": ("Level", ("TownHallLevel",)),
    "troops": ("VisualLevel", ("BarrackLevel", "LaboratoryLevel")),
    "spells": ("Level", ("SpellForgeLevel", "LaboratoryLevel")),
    "heroes": ("VisualLevel", ("RequiredTownHallLevel", "RequiredHeroTavernLevel")),
    "character_items": ("Level", ("RequiredBlacksmithLevel", "RequiredCharacterLevel")),
    "pets": ("TroopLevel", ("LaboratoryLevel",)),
}


@dataclass
class LevelStats:
    """Werte EINES Levels eines Objekts (z. B. Bogenschützenturm Level 21)."""
    level: int                 # sichtbares Level wie im Spiel
    native_index: int          # Zeilenindex (1-basiert), die Engine will native_index - 1
    requirements: dict         # z. B. {"TownHallLevel": 15} oder {"LaboratoryLevel": 12}
    stats: dict                # übrige Spalten, Zahlen bereits umgewandelt


@dataclass
class GameObject:
    """Ein Gebäude, eine Truppe, ein Zauber ... mit allen Leveln."""
    name: str
    global_id: int | None
    category: str              # "buildings", "troops", ...
    levels: list[LevelStats] = field(default_factory=list)


def fill_continuation_rows(rows: list[dict]) -> list[dict]:
    """Leere Felder bekommen den Wert der Zeile darüber."""
    last_values = {}
    filled_rows = []

    for row in rows:
        for key, value in row.items():
            if value not in ("", None):
                last_values[key] = value

        filled_rows.append(last_values.copy())

    return filled_rows


def load_object(path: Path, category: str) -> GameObject:
    level_column, requirement_keys = CATEGORY_RULES[category]
    data = json.loads(path.read_text(encoding="utf-8"))
    identity = data["identity"]
    game_object = GameObject(identity["name"], identity["global_id"], category)

    fields_by_row = [
        {**row["raw_fields"], **row["parsed_scalar_fields"]}
        for row in data["rows"]
    ]

    for index, fields in enumerate(fill_continuation_rows(fields_by_row), start=1):
        level = fields.get(level_column) or index
        requirements = {
            key: int(fields[key]) for key in requirement_keys if key in fields
        }
        stats = {
            key: value
            for key, value in fields.items()
            if key != level_column and key not in requirement_keys
        }
        game_object.levels.append(LevelStats(int(level), index, requirements, stats))

    return game_object

def max_building_level(building: GameObject, town_hall: int) -> int:
    """Höchstes Level, das bei diesem Rathaus erlaubt ist (0 = noch nicht freigeschaltet)."""
    highest = 0

    for level in building.levels:
        required = level.requirements.get("TownHallLevel", 0)
        if 0 < required <= town_hall:
            highest = max(highest, level.level)

    return highest

if __name__ == "__main__":
    lab_path = next((DATABASE / "buildings").glob("1000007-*.json"))
    lab = load_object(lab_path, "buildings")
    print(max_building_level(lab, 12))   # erwartet: 10
    print(max_building_level(lab, 19))   # erwartet: 17