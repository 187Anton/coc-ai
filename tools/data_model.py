# data_model.py
# Data model on top of the engine's game_database.
#
# 1. Loads an object (building, troop, spell, hero ...) with the requirements and stats of every level.
# 2. Computes the maximum level of each object for a town hall. The chain is the one used by the game:
#    town hall -> building (laboratory, barracks, blacksmith, hero hall ...) -> troop, spell, hero, equipment
# 3. town_hall_caps(th) returns all maximum levels for one town hall.
#
# Usage outside the Codespace:
#     COC_DATABASE=/path/to/game_database python3 tools/data_model.py

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import json
import os

DATABASE = Path(os.environ.get(
    "COC_DATABASE",
    "/workspaces/clash-battle-engine/extracts/derived/game-data-19.32.4/game_database",
)).expanduser()

# Visible level column and requirement columns per database folder.
CATEGORY_RULES = {
    "buildings": ("BuildingLevel", ("TownHallLevel",)),
    "traps": ("Level", ("TownHallLevel",)),
    "troops": ("VisualLevel", ("BarrackLevel", "LaboratoryLevel")),
    "spells": ("Level", ("SpellForgeLevel", "LaboratoryLevel")),
    "heroes": ("VisualLevel", ("RequiredTownHallLevel", "RequiredHeroTavernLevel")),
    "character_items": ("Level", ("RequiredBlacksmithLevel", "RequiredCharacterLevel")),
    # NOT VERIFIED: for pets, the column is probably also called "LaboratoryLevel" although it refers to
    # the level of the pet house.
    "pets": ("TroopLevel", ("LaboratoryLevel",)),
}

# Production buildings of home village troops and their group, as in the engine's composition_library.py.
TROOP_GROUPS = {
    "Barracks": "troops",
    "Dark Barracks": "troops",
    "Siege Workshop": "sieges",
    "Squad Barracks": "squads",
}
SPELL_FACTORIES = ("Spell Factory", "Dark Spell Factory")

# Possible internal names of the pet house (the exact name is not verified).
PET_HOUSE_NAMES = ("Pet Shop", "Pet House")


# ===========================================================================
# Data classes
# ===========================================================================

@dataclass
class LevelStats:
    """Stats of ONE level of an object (for example Archer Tower level 21)."""
    level: int                 # visible level as in the game
    native_index: int          # row index (1-based), the engine expects native_index - 1
    requirements: dict         # for example {"TownHallLevel": 15} or {"LaboratoryLevel": 12}
    stats: dict                # remaining columns, numbers already converted


@dataclass
class GameObject:
    """A building, troop, spell ... with all its levels."""
    name: str
    global_id: int | None
    category: str              # "buildings", "troops", ...
    levels: list[LevelStats] = field(default_factory=list)

    def first_stats(self) -> dict:
        """Return the stats of level 1, which hold values shared by all levels, such as ProductionBuilding
        or VillageType."""
        return self.levels[0].stats if self.levels else {}


# ===========================================================================
# Loading
# ===========================================================================

def fill_continuation_rows(rows: list[dict]) -> list[dict]:
    """Fill empty fields with the value from the row above."""
    last_values = {}
    filled_rows = []

    for row in rows:
        for key, value in row.items():
            if value not in ("", None):
                last_values[key] = value

        filled_rows.append(last_values.copy())

    return filled_rows


def load_object(path: Path, category: str) -> GameObject:
    """Load a JSON file as a GameObject."""
    level_column, requirement_keys = CATEGORY_RULES[category]
    data = json.loads(path.read_text(encoding="utf-8"))
    identity = data["identity"]
    game_object = GameObject(identity["name"], identity["global_id"], category)

    # raw_fields holds the text from the table, parsed_scalar_fields the converted numbers that replace it.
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


@lru_cache(maxsize=None)
def load_category(category: str) -> dict[str, GameObject]:
    """Load all objects of a folder as {name: GameObject}."""
    folder = DATABASE / category
    if not folder.is_dir():
        raise SystemExit(f"Database folder not found: {folder} (check COC_DATABASE)")

    objects = {}
    for path in sorted(folder.glob("*.json")):
        # Skip administrative files
        if path.name.startswith("_") or path.name == "manifest.json":
            continue
        game_object = load_object(path, category)
        objects[game_object.name] = game_object
    return objects


def find_object(category: str, name: str) -> GameObject:
    """Find an object by its internal English name, for example ("troops", "Balloon")."""
    objects = load_category(category)
    if name not in objects:
        raise KeyError(f"'{name}' not found in '{category}'")
    return objects[name]


def find_first_object(category: str, names: tuple[str, ...]) -> GameObject | None:
    """Like find_object, but try several possible names. Returns None if none matches."""
    objects = load_category(category)
    for name in names:
        if name in objects:
            return objects[name]
    return None


# ===========================================================================
# Filters
# ===========================================================================

def is_true(value) -> bool:
    """Boolean values appear as True (converted) or "TRUE" (text) in the data."""
    return value is True or value == "TRUE"


def is_home_village(game_object: GameObject) -> bool:
    """Tell whether an object belongs to the home village and is neither deprecated nor an event object.

    VillageType: 0 or empty = home village, 1 = builder base, 2 = clan capital.
    """
    stats = game_object.first_stats()
    village_type = stats.get("VillageType", 0)
    return (
            village_type in (0, "0", "")
            and not is_true(stats.get("Deprecated"))
            and not is_true(stats.get("EnabledByCalendar"))
    )


def highest_level(game_object: GameObject, limits: dict[str, int]) -> int:
    """Return the highest level whose requirements are ALL within their limits (0 = none).

    limits maps each requirement column to the available level, for example
    {"LaboratoryLevel": 10, "BarrackLevel": 18}. A requirement missing in a row counts as fulfilled.
    """
    highest = 0
    for level in game_object.levels:
        if all(level.requirements.get(key, 0) <= limit for key, limit in limits.items()):
            highest = max(highest, level.level)
    return highest


# ===========================================================================
# Buildings and traps (depend only on the town hall)
# ===========================================================================

def max_building_level(building: GameObject, town_hall: int) -> int:
    """Return the highest level allowed at this town hall (0 = not unlocked)."""
    highest = 0

    for level in building.levels:
        required = level.requirements.get("TownHallLevel", 0)
        if 0 < required <= town_hall:
            highest = max(highest, level.level)

    return highest


@lru_cache(maxsize=None)
def building_level_by_name(name: str, town_hall: int) -> int:
    """Return max_building_level for a building name, for example ("Laboratory", 12)."""
    return max_building_level(find_object("buildings", name), town_hall)


# ===========================================================================
# Objects that depend on a building
# ===========================================================================

def max_troop_level(troop: GameObject, town_hall: int) -> int:
    """Return the maximum level of a troop, siege machine or squad.

    The production building must be high enough for level 1 (BarrackLevel). The laboratory then limits the
    level (LaboratoryLevel).

    Not covered: super troops (EnabledBySuperLicence), which depend on the level of the normal troop and on
    a minimum town hall (table super_licences).
    """
    production_building = troop.first_stats().get("ProductionBuilding", "")
    building_level = building_level_by_name(production_building, town_hall)
    required_building = troop.levels[0].requirements.get("BarrackLevel", 0)
    if building_level == 0 or building_level < required_building:
        return 0

    laboratory = building_level_by_name("Laboratory", town_hall)
    # BarrackLevel was checked above
    return highest_level(troop, {"LaboratoryLevel": laboratory})


def max_spell_level(spell: GameObject, town_hall: int) -> int:
    """Return the maximum level of a spell from its factory (normal or dark) and the laboratory."""
    factory = spell.first_stats().get("ProductionBuilding", "")
    factory_level = building_level_by_name(factory, town_hall)
    if factory_level == 0:
        return 0
    laboratory = building_level_by_name("Laboratory", town_hall)
    return highest_level(spell, {"SpellForgeLevel": factory_level, "LaboratoryLevel": laboratory})


def max_hero_level(hero: GameObject, town_hall: int) -> int:
    """Return the maximum level of a hero from the town hall and the hero hall (RequiredHeroTavernLevel)."""
    hero_hall = building_level_by_name("Hero Hall", town_hall)
    return highest_level(hero, {"RequiredTownHallLevel": town_hall, "RequiredHeroTavernLevel": hero_hall})


def max_equipment_level(item: GameObject, town_hall: int) -> int:
    """Return the maximum level of an equipment item from the blacksmith and its owner's hero level.

    AllowedCharacters lists the owners, for example "Archer Queen". The highest possible hero level at this
    town hall counts.
    """
    owners = [name.strip() for name in str(item.first_stats().get("AllowedCharacters", "")).split(";") if name.strip()]
    heroes = load_category("heroes")
    hero_level = max((max_hero_level(heroes[name], town_hall) for name in owners if name in heroes), default=0)
    if hero_level == 0:
        return 0
    blacksmith = building_level_by_name("Blacksmith", town_hall)
    return highest_level(item, {"RequiredBlacksmithLevel": blacksmith, "RequiredCharacterLevel": hero_level})


def max_pet_level(pet: GameObject, town_hall: int) -> int:
    """Return the maximum level of a pet from the pet house (not verified, see CATEGORY_RULES)."""
    pet_house = find_first_object("buildings", PET_HOUSE_NAMES)
    if pet_house is None:
        return 0
    house_level = max_building_level(pet_house, town_hall)
    if house_level == 0:
        return 0
    return highest_level(pet, {"LaboratoryLevel": house_level})


# ===========================================================================
# Number of buildings and traps per town hall (table townhall_levels)
# ===========================================================================

@lru_cache(maxsize=1)
def load_town_hall_table() -> dict[int, dict]:
    """Load all files of townhall_levels as {town hall: columns}. The number comes from identity["name"]."""
    table = {}
    for path in (DATABASE / "townhall_levels").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data["identity"]["name"]
        if str(name).isdigit():
            table[int(name)] = data["rows"][0]["raw_fields"]
    return table


@lru_cache(maxsize=None)
def building_counts(town_hall: int) -> dict[str, int]:
    """Return the allowed number of each building and trap, for example {"Cannon": 7, "Wall": 300, ...}.

    townhall_levels has one file per town hall with one column per building name. Other columns (AttackCost,
    loot values ...) are filtered by the known names. An empty field means "as at the previous town hall",
    so the values are accumulated from town hall 1 upwards. A later 0 removes a building, such as old altars.
    """
    table = load_town_hall_table()
    if town_hall not in table:
        raise KeyError(f"Town hall {town_hall} not found in townhall_levels")

    known_names = set(load_category("buildings")) | set(load_category("traps"))
    current_counts: dict[str, int] = {}
    for level in sorted(table):
        if level > town_hall:
            break
        for name, value in table[level].items():
            if name in known_names and str(value).isdigit():
                current_counts[name] = int(value)

    return {name: count for name, count in current_counts.items() if count > 0}


# ===========================================================================
# Maximum levels for a town hall
# ===========================================================================

def town_hall_caps(town_hall: int) -> dict[str, dict[str, int]]:
    """Return all maximum levels for a town hall, grouped:

        {"buildings": {"Archer Tower": 21, ...}, "traps": {...}, "troops": {...},
         "sieges": {...}, "squads": {...}, "spells": {...}, "heroes": {...},
         "equipment": {...}, "pets": {...}}

    Objects that are locked at this town hall (level 0) are omitted.
    """
    caps = {group: {} for group in
            ("buildings", "traps", "troops", "sieges", "squads", "spells", "heroes", "equipment", "pets")}

    def add(group: str, name: str, level: int) -> None:
        if level > 0:
            caps[group][name] = level

    # Only buildings and traps listed in townhall_levels. This removes cages, tutorial cannons, old altars
    # and event traps.
    allowed = building_counts(town_hall)

    for building in load_category("buildings").values():
        if building.name == "Town Hall":
            # For the town hall itself, TownHallLevel is the previously required town hall.
            caps["buildings"]["Town Hall"] = town_hall
        elif building.name in allowed and is_home_village(building):
            add("buildings", building.name, max_building_level(building, town_hall))

    for trap in load_category("traps").values():
        if trap.name in allowed and is_home_village(trap):
            add("traps", trap.name, max_building_level(trap, town_hall))

    for troop in load_category("troops").values():
        stats = troop.first_stats()
        group = TROOP_GROUPS.get(stats.get("ProductionBuilding", ""))
        if (group and is_home_village(troop) and not is_true(stats.get("DisableProduction"))
                and not is_true(stats.get("EnabledBySuperLicence"))):
            add(group, troop.name, max_troop_level(troop, town_hall))

    for spell in load_category("spells").values():
        stats = spell.first_stats()
        if (stats.get("ProductionBuilding") in SPELL_FACTORIES and is_home_village(spell)
                and not is_true(stats.get("DisableProduction"))):
            add("spells", spell.name, max_spell_level(spell, town_hall))

    for hero in load_category("heroes").values():
        if is_home_village(hero):
            add("heroes", hero.name, max_hero_level(hero, town_hall))

    for item in load_category("character_items").values():
        if item.first_stats().get("AllowedCharacters") and is_home_village(item):
            add("equipment", item.name, max_equipment_level(item, town_hall))

    for pet in load_category("pets").values():
        if not is_true(pet.first_stats().get("IsSecondaryTroop")) and is_home_village(pet):
            add("pets", pet.name, max_pet_level(pet, town_hall))

    return caps


# ===========================================================================
# Self-check: python3 tools/data_model.py
# ===========================================================================

if __name__ == "__main__":
    # Expected values from the game tables
    checks = [
        ("Laboratory TH 12", building_level_by_name("Laboratory", 12), 10),
        ("Laboratory TH 19", building_level_by_name("Laboratory", 19), 17),
        ("Balloon TH 3", max_troop_level(find_object("troops", "Balloon"), 3), 0),
        ("Balloon TH 12", max_troop_level(find_object("troops", "Balloon"), 12), 8),
        ("Balloon TH 19", max_troop_level(find_object("troops", "Balloon"), 19), 14),
        ("Queen TH 7", max_hero_level(find_object("heroes", "Archer Queen"), 7), 0),
        ("Queen TH 19", max_hero_level(find_object("heroes", "Archer Queen"), 19), 115),
        ("Cannon TH 19", building_counts(19).get("Cannon", 0) > 0, True),
        ("No altar TH 12", "Archer Queen Altar" in town_hall_caps(12)["buildings"], False),
        ("Town hall TH 12", town_hall_caps(12)["buildings"]["Town Hall"], 12),
    ]
    for label, actual, expected in checks:
        status = "OK   " if actual == expected else "ERROR"
        print(f"{status} {label:<16} actual {actual!s:>5}, expected {expected!s:>5}")

    # Overview for one town hall
    town_hall = 12
    print(f"\nMaximum levels at town hall {town_hall}:")
    for group, levels in town_hall_caps(town_hall).items():
        print(f"\n[{group}] {len(levels)} entries")
        counts = building_counts(town_hall)
        for name, level in sorted(levels.items()):
            # Buildings and traps also show their allowed number
            count = f"  x{counts[name]}" if group in ("buildings", "traps") and name in counts else ""
            print(f"  {name:<32} {level}{count}")
