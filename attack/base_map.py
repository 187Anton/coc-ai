#!/usr/bin/env python3
"""Static knowledge about a base: geometry, combat values and target values for a Lalo attack."""

import math

from engine_live import building_profiles, deployable

BUILDING_ID_OFFSET = 500_000_000   # engine ID of a building = offset + scene placement (local_replay.py)

# Target values for Lalo, ranked by Anton. Values marked "estimate" have not been confirmed.
VALUE = {
    "Firecracker Tower": 10,
    "Super Wizard Tower": 8,
    "Clan Castle": 6,            # balloons do not target it, so it rarely breaks the ring
    "Air Defense": 6,
    "Town Hall": 5,              # estimate, worth one star
    "Air Sweeper": 4,            # estimate
    "Wizard Tower": 4,           # estimate
    "Revenge Tower": 8,          # breaks the ring, preferred Dragon Duke target
    "Monolith": 1.5,             # not dangerous for many small units
    "Spell Tower": 1.5,
}
MULTI_INFERNO_VALUE = 8
SINGLE_INFERNO_VALUE = 5         # estimate
OTHER_AIR_DEFENSE_VALUE = 3      # estimate
GROUND_DEFENSE_VALUE = 1         # estimate
NON_DEFENSE_VALUE = 0.2          # counts only towards destruction
CRAFTED_VALUE = 7                # crafted defense with high splash damage
HERO_TYPES = range(28_000_000, 29_000_000)


def center(item):
    """Centre of a building in tiles."""
    return item["x"] + (item["width"] or 1) / 2, item["y"] + (item["height"] or 1) / 2


def cell_of(point):
    """Cell (x, y) within 0..49 that contains a position in map coordinates."""
    return tuple(min(49, max(0, math.floor(value))) for value in point)


def unit_vector(dx, dy):
    length = math.hypot(dx, dy) or 1
    return dx / length, dy / length


def angle_between(vector_a, vector_b):
    """Angle between two directions in degrees, 0 to 180."""
    angle = math.atan2(vector_a[1], vector_a[0]) - math.atan2(vector_b[1], vector_b[0])
    return abs(math.degrees(math.atan2(math.sin(angle), math.cos(angle))))


def line_distance(point, start, end):
    """Distance of a point from the infinite line through start and end."""
    (px, py), (ax, ay), (bx, by) = point, start, end
    length = math.dist(start, end) or 1
    return abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / length


class BaseMap:
    """Geometry and building values, computed once per base."""

    def __init__(self, scene):
        self.buildings = [item for item in scene["objects"] if item["kind"] not in ("wall", "trap") and item["hitpoints"]]
        centers = [center(item) for item in self.buildings]
        self.center = (sum(x for x, _ in centers) / len(centers), sum(y for _, y in centers) / len(centers))
        self.radius = max(math.dist(point, self.center) for point in centers)
        # Deployable cells close to the restricted zone
        free = {(x, y) for x in range(50) for y in range(50) if deployable(scene, x + 0.5, y + 0.5)}
        self.cells = [(x, y) for x, y in free
                      if any((x + dx, y + dy) not in free for dx in (-2, 0, 2) for dy in (-2, 0, 2))] or list(free)
        self.profiles = building_profiles(scene)
        # Engine ID -> building, for example to resolve the target of a unit
        self.by_native = {BUILDING_ID_OFFSET + item["id"]: item for item in self.buildings}

    # --- Combat values ------------------------------------------------------------
    def is_defense(self, item):
        """Whether the building deals damage to air or ground units."""
        return self.profiles.get(item["id"], {}).get("dps", 0) > 0

    def air_threat(self, item):
        """Rough danger for balloons: air DPS * (1 + 2 * splash radius), tripled for a multi Inferno."""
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
        """Target value for a Lalo attack (see VALUE)."""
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
        return NON_DEFENSE_VALUE

    # --- Geometry -----------------------------------------------------------------
    def nearest_cell(self, point):
        return min(self.cells, key=lambda cell: math.dist(cell, point))

    def nearest_building(self, point):
        return min(self.buildings, key=lambda item: math.dist(center(item), point))

    def ring_angle(self, point):
        """Angle of a point around the base centre in radians."""
        return math.atan2(point[1] - self.center[1], point[0] - self.center[0])

    def edge_cells_by_sector(self, sectors=24):
        """For each direction, the deployable cell closest to the base centre."""
        best = {}
        for cell in self.cells:
            sector = int((self.ring_angle(cell) + math.pi) / (2 * math.pi) * sectors) % sectors
            if sector not in best or math.dist(cell, self.center) < math.dist(best[sector], self.center):
                best[sector] = cell
        return [best[sector] for sector in sorted(best)]
