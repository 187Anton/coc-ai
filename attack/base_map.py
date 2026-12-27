#!/usr/bin/env python3
# base_map.py - Was wir über eine Basis wissen, BEVOR der Kampf losgeht.
#
# Geometrie (Mitte, Radius, erlaubte Absetzfelder), Kampfwerte jedes Gebäudes aus den
# Spieldaten (Reichweite, Luft/Boden, Schaden, Flächenradius, Inferno-Modus) und den
# WERT eines Gebäudes für einen Lalo-Angriff.
#
# Benutzt von hero_planner.py (Helden-Planung mit Probe-Kämpfen) und lalo_live.py (Kampfregeln).

import math

from engine_live import building_profiles, deployable

BUILDING_ID_OFFSET = 500_000_000   # Engine-ID eines Gebäudes = 500000000 + Platz in der Szene (local_replay.py)

# WERT für Lalo (Antons Rangliste vom 21.12.):
#   Feuerwerksturm am höchsten, dann Multi-Inferno = Super-Magierturm = Clanburg, dann Luftabwehr.
# Die mit "geschätzt" markierten Werte sind von Claude, bitte bei Gelegenheit korrigieren.
VALUE = {
    "Firecracker Tower": 10,
    "Super Wizard Tower": 8,
    "Clan Castle": 6,            # Anton 21.12. abends: 2 weniger, Ballons visieren sie nicht an -> bricht den Ring kaum
    "Air Defense": 6,
    "Town Hall": 5,              # geschätzt (bringt einen Stern)
    "Air Sweeper": 4,            # geschätzt
    "Wizard Tower": 4,           # geschätzt
    "Revenge Tower": 8,          # Anton 21.12.: Ring-Brecher, gezielt mit dem Drachenfürst rausgenommen
    "Monolith": 1.5,             # Anton: gegen Spam-Armeen nicht gefährlich
    "Spell Tower": 1.5,          # Anton: kein gutes Ziel
}
MULTI_INFERNO_VALUE = 8          # Anton: Multi-Inferno auf einer Stufe mit Super-Magierturm
SINGLE_INFERNO_VALUE = 5         # geschätzt
OTHER_AIR_DEFENSE_VALUE = 3      # geschätzt: sonstige Verteidigung, die Ballons trifft
GROUND_DEFENSE_VALUE = 1         # geschätzt: trifft nur Bodentruppen
JUNK_VALUE = 0.2                 # Lager, Minen, Kasernen ... ("Müll", zählt nur für Prozent)
CRAFTED_VALUE = 7                # Anton: Cake-a-pult (Handwerks-Verteidigung) "so 7, 8", hoher Flächenschaden
# Gegnerischer Held (auf einem Banner) getötet. Anton (Video 21.12.): "unten sind noch alle 4 Helden,
# was ja ein riesiger Wert ist". Zahl GESCHÄTZT: etwa wie ein Super-Magierturm.
ENEMY_HERO_VALUE = 8
HERO_TYPES = range(28_000_000, 29_000_000)


def enemy_heroes(state, start_ids=None):
    """IDs der lebenden GEGNERISCHEN Helden (Team 1). Ohne Team-Info: Helden, die schon bei Tick 0 da waren."""
    alive = set()
    for actor in state.get("actors", []):
        if actor["data_id"] not in HERO_TYPES or actor["hp"] <= 0:
            continue
        if actor.get("team") == 1 or (actor.get("team") is None and start_ids and actor["id"] in start_ids):
            alive.add(actor["id"])
    return alive


def center(item):
    """Mittelpunkt eines Gebäudes in Feldern."""
    return item["x"] + (item["width"] or 1) / 2, item["y"] + (item["height"] or 1) / 2


def cell_of(point):
    """Cell (x, y) within 0..49 that contains a position in map coordinates."""
    return tuple(min(49, max(0, math.floor(value))) for value in point)


def unit_vector(dx, dy):
    length = math.hypot(dx, dy) or 1
    return dx / length, dy / length


def angle_between(vector_a, vector_b):
    """Winkel zwischen zwei Richtungen in Grad (0 = gleiche Richtung, 180 = entgegengesetzt)."""
    angle = math.atan2(vector_a[1], vector_a[0]) - math.atan2(vector_b[1], vector_b[0])
    return abs(math.degrees(math.atan2(math.sin(angle), math.cos(angle))))


def line_distance(point, start, end):
    """Abstand eines Punktes von der (unendlichen) Linie durch start und end."""
    (px, py), (ax, ay), (bx, by) = point, start, end
    length = math.dist(start, end) or 1
    return abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / length


class BaseMap:
    """Basis-Geometrie und Gebäudewerte, einmal pro Basis berechnet."""

    def __init__(self, scene):
        self.buildings = [item for item in scene["objects"] if item["kind"] not in ("wall", "trap") and item["hitpoints"]]
        centers = [center(item) for item in self.buildings]
        self.center = (sum(x for x, _ in centers) / len(centers), sum(y for _, y in centers) / len(centers))
        self.radius = max(math.dist(point, self.center) for point in centers)
        # Erlaubte Absetzfelder nahe der roten Zone
        free = {(x, y) for x in range(50) for y in range(50) if deployable(scene, x + 0.5, y + 0.5)}
        self.cells = [(x, y) for x, y in free
                      if any((x + dx, y + dy) not in free for dx in (-2, 0, 2) for dy in (-2, 0, 2))] or list(free)
        # Kampfwerte aus den Spieldaten (Reichweite, Luft/Boden, DPS, Flächenradius, Modus)
        self.profiles = building_profiles(scene)
        # Engine-ID -> Gebäude (z. B. "auf welches Gebäude zielt die Königin gerade?")
        self.by_native = {BUILDING_ID_OFFSET + item["id"]: item for item in self.buildings}

    # --- Kampfwerte ---------------------------------------------------------------
    def is_defense(self, item):
        """Verteidigung = Gebäude mit Schaden (Luft oder Boden)."""
        return self.profiles.get(item["id"], {}).get("dps", 0) > 0

    def air_threat(self, item):
        """Wie gefährlich ist ein Gebäude für Ballons? Luft-DPS, Flächenschaden zählt stark.
        Grobe Formel: DPS x (1 + 2 x Flächenradius), Multi-Inferno x3."""
        profile = self.profiles.get(item["id"], {})
        if not profile.get("air"):
            return 0
        threat = profile.get("dps", 0) * (1 + 2 * profile.get("splash", 0))
        if profile.get("mode") == "multi":
            threat *= 3
        return threat

    def is_multi_inferno(self, item):
        return item["name"] == "Inferno Tower" and self.profiles.get(item["id"], {}).get("mode") == "multi"

    def value(self, item):
        """Wert eines Gebäudes für den Lalo-Angriff (Antons Rangliste + Schätzungen, siehe VALUE)."""
        if (item.get("defense") or {}).get("role") == "crafting_station":
            return CRAFTED_VALUE
        if item["name"] == "Inferno Tower":
            return MULTI_INFERNO_VALUE if self.is_multi_inferno(item) else SINGLE_INFERNO_VALUE
        if item["name"] in VALUE:
            return VALUE[item["name"]]
        if self.air_threat(item) > 0:
            return OTHER_AIR_DEFENSE_VALUE
        if self.is_defense(item):
            return GROUND_DEFENSE_VALUE
        return JUNK_VALUE

    def destroyed_value(self, state, heroes_seen=None):
        """Summe der Werte aller zerstörten Gebäude in einem Kampfzustand.
        heroes_seen = IDs der gegnerischen Helden, die im Kampf schon da waren: jeder davon, der
        jetzt nicht mehr lebt, zählt ENEMY_HERO_VALUE (die Helden-Ecke ist viel wert)."""
        total = 0.0
        if heroes_seen:
            total += ENEMY_HERO_VALUE * len(heroes_seen - enemy_heroes(state))
        for native_id, item in self.by_native.items():
            row = state["buildings"].get(native_id)
            if row is not None and row[1] <= 0:
                total += self.value(item)
        return total

    def destroyed_names(self, state, minimum_value=3):
        """Namen der zerstörten wertvollen Gebäude (für den Bericht)."""
        return sorted(item["name"] for native_id, item in self.by_native.items()
                      if self.value(item) >= minimum_value and state["buildings"].get(native_id, (0, 1))[1] <= 0)

    # --- Geometrie ----------------------------------------------------------------
    def nearest_cell(self, point):
        return min(self.cells, key=lambda cell: math.dist(cell, point))

    def nearest_building(self, point):
        return min(self.buildings, key=lambda item: math.dist(center(item), point))

    def ring_angle(self, point):
        """Winkel eines Punktes um die Basismitte (Bogenmaß). Für "am Ring entlang"."""
        return math.atan2(point[1] - self.center[1], point[0] - self.center[0])

    def edge_cells_by_sector(self, sectors=24):
        """Pro Himmelsrichtung (sectors Stück rundherum) das Absetzfeld, das der Mitte am nächsten ist.
        Das sind die Startfelder, die der Planer für den Drachenfürst ausprobiert."""
        best = {}
        for cell in self.cells:
            sector = int((self.ring_angle(cell) + math.pi) / (2 * math.pi) * sectors) % sectors
            if sector not in best or math.dist(cell, self.center) < math.dist(best[sector], self.center):
                best[sector] = cell
        return [best[sector] for sector in sorted(best)]
