# data_model.py
# Unser eigenes, sauberes Datenmodell über der game_database der Engine.
#
# Was diese Datei kann:
#   1. Ein Objekt (Gebäude, Truppe, Zauber, Held ...) aus der game_database laden
#      und jedes Level mit Voraussetzungen und Werten speichern.
#   2. Für ein Rathaus-Level ausrechnen, welches Level jedes Objekt höchstens haben darf.
#      Dabei folgen wir der Kette, die auch das Spiel benutzt:
#          Rathaus -> Gebäude (Labor, Kaserne, Schmiede, Heldenhalle ...) -> Truppe/Zauber/Held/Ausrüstung
#   3. Mit town_hall_caps(th) alles für ein Rathaus auf einmal liefern.
#
# Start im Terminal (Mac):
#     COC_DATABASE=/Users/anton/Projekte/game_database python3 tools/data_model.py
# In PyCharm: COC_DATABASE in der Run-Konfiguration setzen (hast du schon).
#
# Regel: Variablennamen Englisch, Kommentare Deutsch.

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import json
import os

DATABASE = Path(os.environ.get(
    "COC_DATABASE",
    "/workspaces/clash-battle-engine/extracts/derived/game-data-19.32.4/game_database",
)).expanduser()

# Sichtbare Level-Spalte und Voraussetzungs-Spalten pro Datenbank-Ordner.
CATEGORY_RULES = {
    "buildings": ("BuildingLevel", ("TownHallLevel",)),
    "traps": ("Level", ("TownHallLevel",)),
    "troops": ("VisualLevel", ("BarrackLevel", "LaboratoryLevel")),
    "spells": ("Level", ("SpellForgeLevel", "LaboratoryLevel")),
    "heroes": ("VisualLevel", ("RequiredTownHallLevel", "RequiredHeroTavernLevel")),
    "character_items": ("Level", ("RequiredBlacksmithLevel", "RequiredCharacterLevel")),
    # ACHTUNG, noch nicht geprüft: Bei Haustieren heißt die Spalte vermutlich auch
    # "LaboratoryLevel", gemeint ist aber das Level des Haustierhauses.
    "pets": ("TroopLevel", ("LaboratoryLevel",)),
}

# Produktionsgebäude, deren Truppen wir im Heimatdorf zählen, und in welche Gruppe sie gehören.
# (Diese Zuordnung benutzt die Engine genauso, siehe composition_library.py.)
TROOP_GROUPS = {
    "Barracks": "troops",
    "Dark Barracks": "troops",
    "Siege Workshop": "sieges",
    "Squad Barracks": "squads",
}
SPELL_FACTORIES = ("Spell Factory", "Dark Spell Factory")

# Mögliche interne Namen des Haustierhauses (der genaue Name ist noch nicht geprüft).
PET_HOUSE_NAMES = ("Pet Shop", "Pet House")


# ===========================================================================
# Datenklassen
# ===========================================================================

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

    def first_stats(self) -> dict:
        """Die Werte von Level 1. Dort stehen Dinge, die für alle Level gelten,
        z. B. ProductionBuilding oder VillageType."""
        return self.levels[0].stats if self.levels else {}


# ===========================================================================
# Laden
# ===========================================================================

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
    """Eine JSON-Datei laden und in ein GameObject umwandeln."""
    level_column, requirement_keys = CATEGORY_RULES[category]
    data = json.loads(path.read_text(encoding="utf-8"))
    identity = data["identity"]
    game_object = GameObject(identity["name"], identity["global_id"], category)

    # raw_fields = Texte aus der Tabelle, parsed_scalar_fields = schon umgewandelte Zahlen.
    # Die umgewandelten Werte überschreiben die Texte.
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
    """Alle Objekte eines Ordners laden, als dict {Name: GameObject}.

    @lru_cache merkt sich das Ergebnis: Der Ordner wird nur beim ersten Aufruf
    von der Festplatte gelesen, danach kommt alles aus dem Speicher.
    """
    folder = DATABASE / category
    if not folder.is_dir():
        raise SystemExit(f"Datenbank-Ordner nicht gefunden: {folder} (COC_DATABASE prüfen)")

    objects = {}
    for path in sorted(folder.glob("*.json")):
        # Verwaltungsdateien (manifest.json, _irgendwas.json) überspringen
        if path.name.startswith("_") or path.name == "manifest.json":
            continue
        game_object = load_object(path, category)
        objects[game_object.name] = game_object
    return objects


def find_object(category: str, name: str) -> GameObject:
    """Objekt über seinen internen englischen Namen finden, z. B. ("troops", "Balloon")."""
    objects = load_category(category)
    if name not in objects:
        raise KeyError(f"'{name}' nicht in '{category}' gefunden")
    return objects[name]


def find_first_object(category: str, names: tuple[str, ...]) -> GameObject | None:
    """Wie find_object, probiert aber mehrere mögliche Namen. None, wenn keiner passt."""
    objects = load_category(category)
    for name in names:
        if name in objects:
            return objects[name]
    return None


# ===========================================================================
# Kleine Helfer zum Filtern
# ===========================================================================

def is_true(value) -> bool:
    """Wahrheitswerte stehen als True (umgewandelt) oder "TRUE" (Text) in den Daten."""
    return value is True or value == "TRUE"


def is_home_village(game_object: GameObject) -> bool:
    """Nur Heimatdorf, nichts Veraltetes.

    VillageType: 0 oder leer = Heimatdorf, 1 = Bauarbeiterbasis, 2 = Clanstadt.
    """
    stats = game_object.first_stats()
    village_type = stats.get("VillageType", 0)
    return (
            village_type in (0, "0", "")                       # nur Heimatdorf
            and not is_true(stats.get("Deprecated"))           # nichts Veraltetes
            and not is_true(stats.get("EnabledByCalendar"))    # keine Event-Objekte
    )


def highest_level(game_object: GameObject, limits: dict[str, int]) -> int:
    """Höchstes Level, bei dem JEDE Voraussetzung <= ihrem Limit ist (0 = keins).

    limits ordnet jeder Voraussetzungs-Spalte das vorhandene Level zu, z. B.
    {"LaboratoryLevel": 10, "BarrackLevel": 18}.
    Eine Voraussetzung, die in einer Zeile nicht vorkommt, zählt als erfüllt.
    """
    highest = 0
    for level in game_object.levels:
        if all(level.requirements.get(key, 0) <= limit for key, limit in limits.items()):
            highest = max(highest, level.level)
    return highest


# ===========================================================================
# Glied 1 der Kette: Gebäude und Fallen (hängen nur am Rathaus)
# ===========================================================================

def max_building_level(building: GameObject, town_hall: int) -> int:
    """Höchstes Level, das bei diesem Rathaus erlaubt ist (0 = noch nicht freigeschaltet)."""
    highest = 0

    for level in building.levels:
        required = level.requirements.get("TownHallLevel", 0)
        if 0 < required <= town_hall:
            highest = max(highest, level.level)

    return highest


@lru_cache(maxsize=None)
def building_level_by_name(name: str, town_hall: int) -> int:
    """Kurzform: max_building_level über den Gebäudenamen, z. B. ("Laboratory", 12)."""
    return max_building_level(find_object("buildings", name), town_hall)


# ===========================================================================
# Glied 2 der Kette: alles, was von einem Gebäude abhängt
# ===========================================================================

def max_troop_level(troop: GameObject, town_hall: int) -> int:
    """Truppen, Belagerungsmaschinen und Squads.

    1. In welchem Gebäude wird die Truppe gebaut? (ProductionBuilding)
    2. Ist dieses Gebäude bei diesem Rathaus hoch genug? (BarrackLevel von Level 1)
    3. Welches Labor-Level gibt es bei diesem Rathaus?
    4. Höchstes Truppenlevel, dessen LaboratoryLevel <= Labor-Level ist.

    Noch nicht abgedeckt: Supertruppen (EnabledBySuperLicence). Die hängen am
    Level der normalen Truppe und an einem Mindest-Rathaus (Tabelle super_licences).
    """
    production_building = troop.first_stats().get("ProductionBuilding", "")
    building_level = building_level_by_name(production_building, town_hall)
    required_building = troop.levels[0].requirements.get("BarrackLevel", 0)
    if building_level == 0 or building_level < required_building:
        return 0   # Gebäude fehlt oder ist zu niedrig: Truppe ist gesperrt

    laboratory = building_level_by_name("Laboratory", town_hall)
    # BarrackLevel prüfen wir oben schon, hier zählt nur noch das Labor.
    return highest_level(troop, {"LaboratoryLevel": laboratory})


def max_spell_level(spell: GameObject, town_hall: int) -> int:
    """Zauber: Zauberfabrik (normal oder dunkel) + Labor."""
    factory = spell.first_stats().get("ProductionBuilding", "")
    factory_level = building_level_by_name(factory, town_hall)
    if factory_level == 0:
        return 0
    laboratory = building_level_by_name("Laboratory", town_hall)
    return highest_level(spell, {"SpellForgeLevel": factory_level, "LaboratoryLevel": laboratory})


def max_hero_level(hero: GameObject, town_hall: int) -> int:
    """Helden: benötigtes Rathaus + Heldenhalle (intern 'Hero Hall', Spalte RequiredHeroTavernLevel)."""
    hero_hall = building_level_by_name("Hero Hall", town_hall)
    return highest_level(hero, {"RequiredTownHallLevel": town_hall, "RequiredHeroTavernLevel": hero_hall})


def max_equipment_level(item: GameObject, town_hall: int) -> int:
    """Ausrüstung: Schmiede-Level + Level des Helden, der sie tragen darf.

    AllowedCharacters nennt die Helden, z. B. "Archer Queen". Wir nehmen das
    höchste mögliche Heldenlevel bei diesem Rathaus.
    """
    owners = [name.strip() for name in str(item.first_stats().get("AllowedCharacters", "")).split(";") if name.strip()]
    heroes = load_category("heroes")
    hero_level = max((max_hero_level(heroes[name], town_hall) for name in owners if name in heroes), default=0)
    if hero_level == 0:
        return 0   # Held noch nicht freigeschaltet
    blacksmith = building_level_by_name("Blacksmith", town_hall)
    return highest_level(item, {"RequiredBlacksmithLevel": blacksmith, "RequiredCharacterLevel": hero_level})


def max_pet_level(pet: GameObject, town_hall: int) -> int:
    """Haustiere: Level des Haustierhauses (noch nicht geprüft, siehe CATEGORY_RULES)."""
    pet_house = find_first_object("buildings", PET_HOUSE_NAMES)
    if pet_house is None:
        return 0
    house_level = max_building_level(pet_house, town_hall)
    if house_level == 0:
        return 0
    return highest_level(pet, {"LaboratoryLevel": house_level})


# ===========================================================================
# Wie viele Gebäude/Fallen darf ein Rathaus haben? (Tabelle townhall_levels)
# ===========================================================================

@lru_cache(maxsize=1)
def load_town_hall_table() -> dict[int, dict]:
    """Alle Dateien aus townhall_levels laden: {Rathaus-Nummer: Spalten}.

    Der Dateiname der Engine ist nicht nach Zahl sortiert ("10" kommt vor "2"),
    deshalb nehmen wir die Nummer aus identity["name"].
    """
    table = {}
    for path in (DATABASE / "townhall_levels").glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        name = data["identity"]["name"]
        if str(name).isdigit():
            table[int(name)] = data["rows"][0]["raw_fields"]
    return table


@lru_cache(maxsize=None)
def building_counts(town_hall: int) -> dict[str, int]:
    """Anzahl je Gebäude/Falle bei diesem Rathaus, z. B. {"Cannon": 7, "Wall": 300, ...}.

    In townhall_levels gibt es eine Datei pro Rathaus. Jede Spalte mit einem
    Gebäudenamen enthält die erlaubte Anzahl. Andere Spalten (AttackCost,
    Loot-Werte ...) sind keine Gebäude, die filtern wir über die bekannten Namen.

    WICHTIG (von deinem Testlauf bestätigt): Ein leeres Feld heißt "wie beim
    vorherigen Rathaus", genau wie bei den Level-Zeilen. Wir laufen deshalb von
    Rathaus 1 bis zum gewünschten Rathaus hoch und merken uns jeden neuen Wert.
    Steht irgendwann eine 0 drin (z. B. bei alten Altären), ist das Gebäude weg.
    """
    table = load_town_hall_table()
    if town_hall not in table:
        raise KeyError(f"Rathaus {town_hall} nicht in townhall_levels gefunden")

    known_names = set(load_category("buildings")) | set(load_category("traps"))
    current_counts: dict[str, int] = {}
    for level in sorted(table):
        if level > town_hall:
            break
        for name, value in table[level].items():
            if name in known_names and str(value).isdigit():
                current_counts[name] = int(value)   # neuer Wert überschreibt den alten

    return {name: count for name, count in current_counts.items() if count > 0}


# ===========================================================================
# Alles zusammen: Maximallevel für ein Rathaus
# ===========================================================================

def town_hall_caps(town_hall: int) -> dict[str, dict[str, int]]:
    """Für ein Rathaus alle Maximallevel, gruppiert:

        {"buildings": {"Archer Tower": 21, ...}, "traps": {...}, "troops": {...},
         "sieges": {...}, "squads": {...}, "spells": {...}, "heroes": {...},
         "equipment": {...}, "pets": {...}}

    Objekte, die bei diesem Rathaus gesperrt sind (Level 0), fehlen im Ergebnis.
    """
    caps = {group: {} for group in
            ("buildings", "traps", "troops", "sieges", "squads", "spells", "heroes", "equipment", "pets")}

    def add(group: str, name: str, level: int) -> None:
        if level > 0:
            caps[group][name] = level

    # Nur Gebäude und Fallen, die dieses Rathaus laut townhall_levels bauen darf.
    # So fliegen Käfige, Tutorial-Kanone, alte Altäre, Event-Fallen usw. raus.
    allowed = building_counts(town_hall)

    for building in load_category("buildings").values():
        if building.name == "Town Hall":
            # Sonderfall: Beim Rathaus bedeutet TownHallLevel "vorher nötiges Rathaus".
            # Sein Level ist einfach das Rathaus-Level selbst.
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
# Selbsttest: python3 tools/data_model.py
# ===========================================================================

if __name__ == "__main__":
    # Erwartete Werte aus deiner tables.txt
    checks = [
        ("Labor RH 12", building_level_by_name("Laboratory", 12), 10),
        ("Labor RH 19", building_level_by_name("Laboratory", 19), 17),
        ("Ballon RH 3", max_troop_level(find_object("troops", "Balloon"), 3), 0),
        ("Ballon RH 12", max_troop_level(find_object("troops", "Balloon"), 12), 8),
        ("Ballon RH 19", max_troop_level(find_object("troops", "Balloon"), 19), 14),
        ("Königin RH 7", max_hero_level(find_object("heroes", "Archer Queen"), 7), 0),
        ("Königin RH 19", max_hero_level(find_object("heroes", "Archer Queen"), 19), 115),
        ("Kanone RH 19", building_counts(19).get("Cannon", 0) > 0, True),
        ("Altar weg RH12", "Archer Queen Altar" in town_hall_caps(12)["buildings"], False),
        ("Rathaus RH 12", town_hall_caps(12)["buildings"]["Town Hall"], 12),
    ]
    for label, actual, expected in checks:
        status = "OK  " if actual == expected else "FEHLER"
        print(f"{status} {label:<14} ist {actual!s:>5}, erwartet {expected!s:>5}")

    # Übersicht für ein Rathaus. Vergleiche ein paar Werte mit dem Spiel/Wiki!
    town_hall = 12
    print(f"\nMaximallevel bei Rathaus {town_hall}:")
    for group, levels in town_hall_caps(town_hall).items():
        print(f"\n[{group}] {len(levels)} Einträge")
        counts = building_counts(town_hall)
        for name, level in sorted(levels.items()):
            # Bei Gebäuden und Fallen zusätzlich die erlaubte Anzahl anzeigen
            count = f"  x{counts[name]}" if group in ("buildings", "traps") and name in counts else ""
            print(f"  {name:<32} {level}{count}")
