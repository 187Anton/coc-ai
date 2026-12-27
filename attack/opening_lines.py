"""Hero opening lines: start, landing side and quake targets derived from the base geometry."""
import math

from base_map import center, line_distance


def facing(actor, state, base, previous_position):
    """Blickrichtung (dx, dy) einer Einheit oder None.
    1) Hat sie ein Ziel (Gebäude oder Einheit), schaut sie dorthin (so dreht auch der Playground die Figuren).
    2) Sonst ihre Laufrichtung seit dem letzten Schritt."""
    position = (actor["x"], actor["y"])
    target = actor.get("target", -1)
    if target is not None and target > 0:
        building = base.by_native.get(target)
        if building is not None:
            goal = center(building)
            return goal[0] - position[0], goal[1] - position[1]
        other = next((unit for unit in state.get("actors", []) if unit["id"] == target), None)
        if other is not None:
            return other["x"] - position[0], other["y"] - position[1]
    if previous_position and math.dist(previous_position, position) > 0.05:
        return position[0] - previous_position[0], position[1] - previous_position[1]
    return None


def screen_to_grid(sx, sy):
    """Bildschirm-Richtung (isometrisch) -> Raster-Richtung. Umkehrung von x_b = x - y, y_b = x + y."""
    return (sx + sy) / 2, (sy - sx) / 2


def clock_direction(hours):
    """Uhrzeit auf dem Bildschirm (12 = oben, 3 = rechts) -> Raster-Richtung (Einheitsvektor)."""
    angle = math.radians(hours % 12 * 30)
    dx, dy = screen_to_grid(math.sin(angle), -math.cos(angle))
    length = math.hypot(dx, dy) or 1
    return dx / length, dy / length


def clock_of_direction(dx, dy):
    """Raster-Richtung -> Uhrzeit auf dem Bildschirm (für die Ausgabe)."""
    hours = math.degrees(math.atan2(dx - dy, -(dx + dy))) % 360 / 30
    whole = int(hours) or 12
    return f"{whole}:{int((hours - int(hours)) * 60) // 15 * 15:02d}"


def _cell_on_line(base, through, direction, width=1.5):
    """Absetzfeld auf der Linie (durch `through`, Richtung `direction`), auf dieser Seite, möglichst NAH an der
    Basis. Lauf 9: Die alte Version nahm das Feld weit draußen (Kartenecke 1,1 / 49,49), die Königin lief
    dann ewig. Anton setzt beide Helden direkt am Rand der Basis ab."""
    end = (through[0] + direction[0], through[1] + direction[1])
    on_side = [cell for cell in base.cells
               if (cell[0] - through[0]) * direction[0] + (cell[1] - through[1]) * direction[1] > 0]
    near_line = [cell for cell in on_side if line_distance(cell, through, end) <= width]
    pool = near_line or on_side or base.cells
    if near_line:
        return min(pool, key=lambda cell: math.dist(cell, through))
    # nichts direkt auf der Linie: das Feld mit dem kleinsten Abstand zur Linie (und dann zur Basis)
    return min(pool, key=lambda cell: (round(line_distance(cell, through, end)), math.dist(cell, through)))


def line_plan(base, direction, label=None):
    """Ein Auftakt als Linie. direction = Raster-Richtung von der Mitte zum STARTPUNKT des Drachenfürsten."""
    cx, cy = base.center
    start = _cell_on_line(base, base.center, direction)
    queen = _cell_on_line(base, base.center, (-direction[0], -direction[1]))
    sx, sy = start
    landing = (cx - direction[0] * base.radius * 0.8, cy - direction[1] * base.radius * 0.8)
    queen_angle = math.degrees(math.atan2(cy - queen[1], cx - queen[0]))   # Pfeil zurück zur Mitte
    # Erdbeben-Ziele: die 3 wertvollsten Gebäude höchstens 3 Felder neben der Linie (näher an der Mitte = besser).
    # Welches davon genommen wird, entscheidet die Suche (Stellschraube quake_choice).
    near_line = sorted((item for item in base.buildings if base.value(item) >= 4
                        and line_distance(center(item), start, queen) <= 3),
                       key=lambda item: base.value(item) - 0.2 * math.dist(center(item), base.center), reverse=True)
    options = [{"spot": [round(v, 2) for v in center(item)], "name": item["name"]} for item in near_line[:3]]
    options = options or [{"spot": [round(cx, 2), round(cy, 2)], "name": "Mitte"}]
    clock = clock_of_direction(sx - cx, sy - cy)
    return {"duke_cell": list(start), "duke_landing": [round(v, 1) for v in landing],
            "queen_cell": list(queen), "queen_angle": round(queen_angle, 1),
            "quake_options": options, "quake_spot": options[0]["spot"], "quake_targets": [options[0]["name"]],
            "label": label or f"Linie {clock} Uhr", "clock": clock}


def line_plans(base, sectors=24, extra_clocks=()):
    """Alle Linien rundherum (sectors Stück) + Vorgaben als Uhrzeit (z. B. Antons 12 Uhr)."""
    plans = []
    for index in range(sectors):
        angle = 2 * math.pi * index / sectors
        plans.append(line_plan(base, (math.cos(angle), math.sin(angle))))
    for hours in extra_clocks:
        plans.append(line_plan(base, clock_direction(hours), label=f"Vorgabe: Drachenfürst von {hours} Uhr"))
    # doppelte Startfelder entfernen (nahe Winkel landen manchmal auf demselben Absetzfeld)
    unique, seen = [], set()
    for plan in reversed(plans):           # Vorgaben zuerst behalten
        key = (tuple(plan["duke_cell"]), tuple(plan["queen_cell"]))
        if key not in seen:
            seen.add(key)
            unique.append(plan)
    return list(reversed(unique))
