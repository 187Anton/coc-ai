#!/usr/bin/env python3
# hero_planner.py - Plant den Helden-Auftakt (Drachenfürst, Königin, Erdbeben) mit PROBE-KÄMPFEN.
#
# Antons Punkt (21.12.): "Das Modell muss die genauen Schadenswerte kennen und daraus
# ermitteln, welche Gebäude mit Riesenpfeil + Raketenrucksack (+ 3 Erdbeben) fallen."
#
# Statt Schadenswerte nachzurechnen, fragen wir die Engine selbst: Sie IST das genaue Modell.
# Ein Probe-Kampf spielt nur den Auftakt (ein paar Sekunden, dauert Sekundenbruchteile) und
# misst, wie viel WERT danach zerstört ist (Wert = Antons Rangliste, siehe base_map.py).
#
# Ablauf (3 Stufen, jede baut auf der besten vorherigen auf):
#   1. Drachenfürst: 24 Startpunkte rundherum ausprobieren. Er fliegt von dort über die Mitte
#      zur anderen Seite. Gewinner = meister zerstörter Wert. Dabei merken wir uns, wo er LANDET.
#   2. Königin: Absetzfelder nahe der Landestelle. Pro Feld schauen wir erst zu, in welche
#      Richtungen sie nacheinander schaut (sie schaut immer auf ihr aktuelles Ziel), und probieren
#      dann jede dieser Richtungen als Pfeil-Richtung aus. Gewinner = meister Wert (zusammen
#      mit dem Drachenfürst).
#   3. Erdbeben: Kandidaten-Punkte = wertvolle Gebäude, die nach dem Heldendurchgang noch stehen
#      (und Mitte der Basis). Jeder Punkt bekommt 3 Erdbeben, ca. 1 s nach der späteren Fähigkeit.
#      Gewinner = meister Wert. So sieht man auch, was OHNE Erdbeben schon fällt.
#   Für die 3 besten Drachenfürst-Starts wird das komplett gemacht -> 3 fertige Pläne.
#
# Die Regeln, nach denen der Auftakt gespielt wird (HeroOpening), benutzt lalo_live.py im echten
# Kampf GENAUSO. Weil die Engine deterministisch ist, passiert im Kampf dann genau das, was die
# Probe gemessen hat.

import math
from concurrent.futures import ThreadPoolExecutor

from base_map import angle_between, cell_of, center, enemy_heroes
from engine_live import ticks

OBSERVE_EVERY = 8                 # alle 8 Ticks (0,128 s) hinschauen, wie in lalo_live.py
DUKE, QUEEN = 28_000_007, 28_000_001
QUEEN_AIM_TOLERANCE = 10          # Grad: so genau muss die Königin in die geplante Richtung schauen (Anton: 20 zu viel)
QUEEN_TIMEOUT = ticks(6)          # Notfall: so lange nach dem Absetzen spätestens zünden
DEFAULT_QUAKE_OFFSET = 62         # Ticks nach der späteren Fähigkeit bis zum 1. Erdbeben (~1 s)
DEFAULT_QUAKE_SPACING = 8         # Ticks zwischen den Erdbeben
# So lange nach der letzten Aktion messen wir den zerstörten Wert. v5: 25 s statt 6 s, weil die Helden
# danach noch die ganze Ecke räumen (Antons Angriff: ~35-40 s warten, bis unten alles weg war).
# Gezählt werden dann auch getötete gegnerische Helden.
MEASURE_AFTER = ticks(25)


def own_unit(state, data_id, start_ids):
    """Unsere Einheit mit diesem Datentyp (Verteidiger-Helden haben dieselben Typen!).
    Mit Team-Info: Team 0. Sonst: alles, was bei Tick 0 noch nicht da war."""
    for actor in state.get("actors", []):
        if actor["data_id"] != data_id or actor["hp"] <= 0:
            continue
        if actor["team"] == 0 or (actor["team"] is None and actor["id"] not in start_ids):
            return actor
    return None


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


class HeroOpening:
    """Der Helden-Auftakt als Regeln. Wird im Probe-Kampf UND im echten Kampf benutzt.

    plan: duke_cell (Pflicht), queen_cell, queen_angle (Grad; None = nur zuschauen),
          quake_spot, quake_offset, quake_spacing
    Regeln:
      - Tick 0: Drachenfürst auf duke_cell.
      - SOBALD er auf dem Feld ist: Raketenrucksack (fliegt von ihm über die Mitte). Im selben Tick
        die Königin auf queen_cell absetzen, damit Pfeil und Rucksack ungefähr zusammen ankommen.
      - Riesenpfeil, SOBALD die Königin in die geplante Richtung schaut (± QUEEN_AIM_TOLERANCE).
      - Erdbeben quake_offset Ticks nach der späteren Fähigkeit, quake_spacing Ticks auseinander.
    """

    def __init__(self, battle, base, plan, start_ids, log=None):
        self.battle, self.base, self.plan, self.start_ids = battle, base, plan, start_ids
        self.log = log if log is not None else []
        self.ticks = {}                # "duke", "queen", "queen_deploy", "quakes" -> Tick
        self.duke_path = []            # (Tick, x, y) des Drachenfürsten nach der Fähigkeit
        self.queen_facings = []        # (Tick, Winkel in Grad) beim Zuschauen
        self.queen_previous = None
        self.scheduled = []            # geplante Erdbeben: (Tick, Feld)
        self.queen_fired_angle = None

    def start(self):
        self.battle.deploy("hero", "Dragon Duke", *self.plan["duke_cell"])
        self.log.append((self.battle.tick, f"Drachenfürst bei {self.plan['duke_cell']}"))

    def next_tick(self):
        """Nächster Tick, an dem der Auftakt etwas tun muss (oder None)."""
        ticks_due = [tick for tick, _ in self.scheduled]
        fire = self.plan.get("queen_fire_tick")
        if fire is not None and "queen" not in self.ticks:
            ticks_due.append(fire)
        return min(ticks_due, default=None)

    def update(self, state):
        battle, plan, tick = self.battle, self.plan, self.battle.tick
        # Hat die Engine einen Befehl abgelehnt (z. B. Fähigkeit zu früh)? Ins Protokoll, damit wir es sehen.
        for command in state.get("rejected", []):
            self.log.append((tick, f"ACHTUNG: Engine hat einen Befehl abgelehnt: {command}"))
        # Fällige Erdbeben werfen
        for due_tick, cell in [entry for entry in self.scheduled if entry[0] <= tick]:
            battle.deploy("spell", plan["ids"]["Earthquake"], *cell)
            self.log.append((tick, f"Erdbeben auf {cell}"))
        self.scheduled = [entry for entry in self.scheduled if entry[0] > tick]

        duke = own_unit(state, DUKE, self.start_ids)
        if duke and "duke" not in self.ticks:
            battle.ability("Dragon Duke")
            self.ticks["duke"] = tick
            self.log.append((tick, "Raketenrucksack"))
            if plan.get("queen_cell"):
                battle.deploy("hero", "Archer Queen", *plan["queen_cell"])
                self.ticks["queen_deploy"] = tick
                self.log.append((tick, f"Königin bei {plan['queen_cell']}"))
        if duke and "duke" in self.ticks:
            self.duke_path.append((tick, duke["x"], duke["y"]))

        queen = own_unit(state, QUEEN, self.start_ids)
        if queen and "queen" not in self.ticks:
            direction = facing(queen, state, self.base, self.queen_previous)
            self.queen_previous = (queen["x"], queen["y"])
            angle = math.degrees(math.atan2(direction[1], direction[0])) if direction else None
            wanted = plan.get("queen_angle")
            fire_tick = plan.get("queen_fire_tick")
            if fire_tick is not None:
                # v6c: Pfeil auf den TICK genau, der vorher im Probe-Kampf ausprobiert wurde. Die Engine ist
                # deterministisch: Die Königin schaut in diesem Tick genau so wie in der Probe -> der Pfeil
                # trifft genau die Gebäude, die die Probe gemessen hat. Kein Schätzen der Blickrichtung mehr.
                if tick >= fire_tick:
                    battle.ability("Archer Queen")
                    self.ticks["queen"] = tick
                    self.queen_fired_angle = angle
                    hits = ", ".join(plan.get("queen_hits", [])) or "nur Kleinkram"
                    self.log.append((tick, f"Riesenpfeil auf den Tick genau (Probe: trifft {hits})"))
            elif wanted is None:
                if angle is not None:
                    self.queen_facings.append((tick, angle))      # nur zuschauen (Probe)
            else:
                error = angle_between(direction, (math.cos(math.radians(wanted)), math.sin(math.radians(wanted)))) \
                    if direction else None
                timeout = tick > self.ticks["queen_deploy"] + QUEEN_TIMEOUT
                if (error is not None and error <= QUEEN_AIM_TOLERANCE) or timeout:
                    battle.ability("Archer Queen")
                    self.ticks["queen"] = tick
                    self.queen_fired_angle = angle
                    text = f"schaut {error:.0f}° neben der Plan-Richtung" if not timeout else "Notfall nach 6 s"
                    self.log.append((tick, f"Riesenpfeil Richtung {wanted:.0f}° ({text})"))

        # Erdbeben planen, sobald beide Fähigkeiten gezündet sind (oder nur der Drachenfürst geplant ist)
        abilities_done = "duke" in self.ticks and ("queen" in self.ticks or (
            plan.get("queen_angle") is None and plan.get("queen_fire_tick") is None))
        if plan.get("quake_spot") and abilities_done and "quakes" not in self.ticks:
            later = max(self.ticks.get("duke", 0), self.ticks.get("queen", 0))
            offset = plan.get("quake_offset", DEFAULT_QUAKE_OFFSET)
            spacing = plan.get("quake_spacing", DEFAULT_QUAKE_SPACING)
            cell = cell_of(plan["quake_spot"])
            self.scheduled += [(later + offset + number * spacing, cell) for number in range(3)]
            self.ticks["quakes"] = later + offset + 2 * spacing

    def landing(self):
        """Wo ist der Drachenfürst gelandet? Der Punkt seines Weges, der am weitesten vom Start weg ist
        (innerhalb von 4 s nach der Fähigkeit)."""
        if not self.duke_path:
            return self.plan["duke_cell"]
        limit = self.ticks["duke"] + ticks(4)
        points = [(x, y) for tick, x, y in self.duke_path if tick <= limit] or [self.duke_path[-1][1:]]
        return max(points, key=lambda point: math.dist(point, self.plan["duke_cell"]))

    def last_action_tick(self):
        return max(self.ticks.values(), default=0)


class HeroPlanner:
    """Sucht mit Probe-Kämpfen die besten Helden-Auftakte für eine Basis."""

    def __init__(self, engine, setup, base, ids, workers=2):
        self.engine, self.setup, self.base, self.ids, self.workers = engine, setup, base, ids, workers
        self.probes = 0

    # --- ein Probe-Kampf -------------------------------------------------------------
    def probe(self, plan, observe_queen=False):
        """Spielt nur den Auftakt und misst danach den zerstörten Wert.
        Gibt (Wert, Auftakt-Objekt, Zustand) zurück."""
        plan = dict(plan, ids=self.ids)
        with self.engine.battle(self.setup) as battle:
            start_ids = {actor["id"] for actor in battle.state.get("actors", [])}
            opening = HeroOpening(battle, self.base, plan, start_ids)
            opening.start()
            state = battle.state
            heroes_seen = enemy_heroes(state, start_ids)     # gegnerische Helden, die wir schon gesehen haben
            while not battle.finished():
                target = battle.tick + OBSERVE_EVERY
                scheduled = opening.next_tick()
                if scheduled is not None:
                    target = min(target, scheduled)
                state = battle.step_to(max(target, battle.tick + 1))
                opening.update(state)
                heroes_seen |= enemy_heroes(state, start_ids)
                if observe_queen:
                    # zuschauen, bis die Königin 6 s auf dem Feld war
                    if "queen_deploy" in opening.ticks and battle.tick > opening.ticks["queen_deploy"] + QUEEN_TIMEOUT:
                        break
                elif "duke" in opening.ticks and not opening.scheduled \
                        and ("queen" in opening.ticks or not plan.get("queen_cell")) \
                        and ("quakes" in opening.ticks or not plan.get("quake_spot")) \
                        and battle.tick > opening.last_action_tick() + MEASURE_AFTER:
                    break
                if battle.tick > ticks(50):          # Sicherheitsnetz
                    break
        self.probes += 1
        return self.base.destroyed_value(state, heroes_seen), opening, state

    def _many(self, plans, **options):
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda plan: (plan, *self.probe(plan, **options)), plans))

    # --- Stufe 1: Drachenfürst ---------------------------------------------------------
    def plan_duke(self):
        results = self._many([{"duke_cell": cell} for cell in self.base.edge_cells_by_sector(24)])
        results.sort(key=lambda entry: entry[1], reverse=True)
        return [{"duke_cell": plan["duke_cell"], "duke_landing": opening.landing(), "value_duke": value,
                 "destroyed_duke": self.base.destroyed_names(state)}
                for plan, value, opening, state in results]

    # --- Stufe 2: Königin -----------------------------------------------------------
    def queen_cells(self, landing, count=5, spacing=3):
        """Absetzfelder nahe der Landestelle, untereinander mind. `spacing` Felder auseinander."""
        near = sorted((cell for cell in self.base.cells if math.dist(cell, landing) <= 8),
                      key=lambda cell: math.dist(cell, landing))
        chosen = []
        for cell in near:
            if all(math.dist(cell, other) >= spacing for other in chosen):
                chosen.append(cell)
            if len(chosen) == count:
                break
        return chosen or [self.base.nearest_cell(landing)]

    def plan_queen(self, duke_plan):
        cells = self.queen_cells(duke_plan["duke_landing"])
        # a) zuschauen: in welche Richtungen schaut sie nacheinander?
        watched = self._many([{"duke_cell": duke_plan["duke_cell"], "queen_cell": cell} for cell in cells],
                             observe_queen=True)
        candidates = []
        for plan, _, opening, _ in watched:
            angles = []
            for _, angle in opening.queen_facings:
                if all(angle_between((math.cos(math.radians(angle)), math.sin(math.radians(angle))),
                                     (math.cos(math.radians(seen)), math.sin(math.radians(seen)))) > 15
                       for seen in angles):
                    angles.append(angle)
            for angle in angles[:4]:
                candidates.append({"duke_cell": duke_plan["duke_cell"], "queen_cell": plan["queen_cell"],
                                   "queen_angle": round(angle, 1)})
        if not candidates:                     # Königin hat nie irgendwohin geschaut: Richtung Mitte
            cell = cells[0]
            angle = math.degrees(math.atan2(self.base.center[1] - cell[1], self.base.center[0] - cell[0]))
            candidates = [{"duke_cell": duke_plan["duke_cell"], "queen_cell": cell, "queen_angle": round(angle, 1)}]
        # b) jede Richtung als Pfeil-Richtung ausprobieren
        results = self._many(candidates)
        plan, value, opening, state = max(results, key=lambda entry: entry[1])
        return dict(duke_plan, queen_cell=plan["queen_cell"], queen_angle=plan["queen_angle"], value_heroes=value,
                    destroyed_heroes=self.base.destroyed_names(state)), state

    # --- Stufe 3: Erdbeben ------------------------------------------------------------
    def quake_spots(self, state, limit=12):
        """Kandidaten: wertvolle Gebäude, die nach dem Heldendurchgang noch stehen, ihre Gruppen-Mitte,
        und die Basismitte."""
        alive = [item for native_id, item in self.base.by_native.items()
                 if state["buildings"].get(native_id, (0, 1))[1] > 0]
        valuable = [item for item in alive if self.base.value(item) >= 3]
        spots = [self.base.center]
        for item in valuable:
            spots.append(center(item))
            group = [center(other) for other in valuable if math.dist(center(other), center(item)) <= 4]
            spots.append((sum(x for x, _ in group) / len(group), sum(y for _, y in group) / len(group)))

        def nearby_value(spot):
            return sum(self.base.value(item) for item in alive if math.dist(center(item), spot) <= 4)

        unique = []
        for spot in sorted(spots, key=nearby_value, reverse=True):
            if all(math.dist(spot, other) > 1.5 for other in unique):
                unique.append(spot)
        return unique[:limit]

    def plan_quakes(self, hero_plan, hero_state):
        candidates = [dict(hero_plan, quake_spot=spot) for spot in self.quake_spots(hero_state)]
        candidates = [{key: plan[key] for key in ("duke_cell", "queen_cell", "queen_angle", "quake_spot")}
                      for plan in candidates]
        results = self._many(candidates)
        plan, value, opening, state = max(results, key=lambda entry: entry[1])
        return dict(hero_plan, quake_spot=[round(v, 2) for v in plan["quake_spot"]], value_total=value,
                    destroyed_total=self.base.destroyed_names(state), queen_fired_angle=opening.queen_fired_angle,
                    quake_targets=self._names_near(plan["quake_spot"]))

    def _names_near(self, spot, radius=3.5):
        return sorted(item["name"] for item in self.base.buildings
                      if math.dist(center(item), spot) <= radius and self.base.value(item) >= 1)

    # --- alles zusammen -----------------------------------------------------------
    def plan(self, keep=3):
        """Die `keep` besten kompletten Auftakte (Drachenfürst + Königin + Erdbeben), bester zuerst."""
        dukes = self.plan_duke()
        plans = []
        for duke_plan in dukes[:keep]:
            hero_plan, hero_state = self.plan_queen(duke_plan)
            plans.append(self.plan_quakes(hero_plan, hero_state))
        plans.sort(key=lambda plan: plan["value_total"], reverse=True)
        return plans


def describe(plan):
    """Plan als lesbarer Text (für die Ausgabe)."""
    return (f"Drachenfürst {tuple(plan['duke_cell'])} -> landet bei {tuple(round(v) for v in plan['duke_landing'])}, "
            f"Wert {plan['value_duke']:.1f} ({', '.join(plan['destroyed_duke']) or '-'})\n"
            f"    + Königin {tuple(plan['queen_cell'])}, Pfeil Richtung {plan['queen_angle']:.0f}°: "
            f"Wert {plan['value_heroes']:.1f}\n"
            f"    + 3 Erdbeben auf {tuple(plan['quake_spot'])} ({', '.join(plan['quake_targets']) or '-'}): "
            f"Wert {plan['value_total']:.1f}\n"
            f"    zerstört: {', '.join(plan['destroyed_total'])}")


# ---------------------------------------------------------------------------
# v6: Auftakt-Kandidaten als LINIEN, bewertet durch GANZE Kämpfe (nicht durch eine Wertzahl)
# ---------------------------------------------------------------------------
# Antons Punkt (21.12. abends): Der Planer hat nach "zerstörtem Wert" gewählt und dabei immer eine
# seitliche Linie genommen. Was wirklich zählt (Ring offen, richtiger Ballon-Weg), sieht nur ein
# ganzer Kampf. Darum: pro Winkel EINE Linie bauen und jede komplett durchspielen (lalo_live.py).
#
# Eine Linie (wie in Antons Video):
#   - Drachenfürst am Rand, Raketenrucksack fliegt über die Mitte zur anderen Seite.
#   - Königin an der anderen Seite (wo der Drachenfürst landet), Pfeil zurück Richtung Mitte
#     -> beide Fähigkeiten treffen dieselbe Schneise und beide Helden enden auf derselben Seite.
#   - 3 Erdbeben auf ein wertvolles Gebäude nahe der Linie (nah an der Mitte), sonst auf die Mitte.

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
    from base_map import line_distance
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
    from base_map import line_distance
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


def describe_line(plan):
    text = (f"{plan['label']}: Drachenfürst {tuple(plan['duke_cell'])}, Königin {tuple(plan['queen_cell'])} "
            f"(Pfeil {plan['queen_angle']:.0f}°), Erdbeben-Ziele: {' / '.join(o['name'] for o in plan['quake_options'])}")
    if "opening_result" in plan:
        result = plan["opening_result"]
        text += f" -> {result['stars']} Sterne, {result['destruction']} %"
    return text


def _short_probe(engine, setup, base, ids, plan, until, quakes=False):
    """Nur der Helden-Auftakt bis Tick `until` (Erdbeben nur mit quakes=True und plan["quake_spot"]).
    Gibt die IDs der zerstörten Gebäude zurück."""
    plan = dict(plan, ids=ids) if quakes else dict(plan, ids=ids, quake_spot=None)
    with engine.battle(setup) as battle:
        start_ids = {actor["id"] for actor in battle.state.get("actors", [])}
        opening = HeroOpening(battle, base, plan, start_ids)
        opening.start()
        state = battle.state
        while not battle.finished() and battle.tick < until:
            target = battle.tick + OBSERVE_EVERY
            due = opening.next_tick()
            if due is not None:
                target = min(target, due)
            state = battle.step_to(max(min(target, until), battle.tick + 1))
            opening.update(state)
    return {item["id"] for native_id, item in base.by_native.items()
            if state["buildings"].get(native_id, (0, 1))[1] <= 0}, opening


def queen_options(engine, setup, base, ids, plan, workers=2, keep=3, step=6, window=ticks(5)):
    """Pfeil-Zeitpunkte für eine Linie VORHER ausprobieren (Antons Idee: "vorher simulieren, was man raushaben will").

    1. Probe ohne Pfeil -> was fällt schon durch den Drachenfürsten (Grundlinie).
    2. Für jeden Tick (alle `step` Ticks, bis `window` nach dem Absetzen der Königin) den Pfeil genau dann
       zünden und messen, welche Gebäude ZUSÄTZLICH fallen.
    3. Die `keep` besten Zeitpunkte (nach Wert der zusätzlich zerstörten Gebäude) zurückgeben.
    Weil die Engine deterministisch ist, passiert im echten Kampf beim selben Tick genau dasselbe."""
    watch = {key: plan[key] for key in ("duke_cell", "queen_cell")}
    baseline, opening = _short_probe(engine, setup, base, ids, watch, until=ticks(13))
    deploy = opening.ticks.get("queen_deploy")
    if deploy is None:
        return []
    fire_ticks = list(range(deploy + 1, deploy + window, step))

    def trial(fire):
        destroyed, _ = _short_probe(engine, setup, base, ids, dict(watch, queen_fire_tick=fire), until=ticks(13))
        return fire, destroyed - baseline

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(trial, fire_ticks))
    by_id = {item["id"]: item for item in base.buildings}
    options, seen = [], set()
    for fire, extra in sorted(results, key=lambda entry: (-sum(base.value(by_id[i]) for i in entry[1]), entry[0])):
        key = frozenset(extra)
        if not extra or key in seen:
            continue
        seen.add(key)
        options.append({"tick": fire, "value": round(sum(base.value(by_id[i]) for i in extra), 1),
                        "hits": sorted(by_id[i]["name"] for i in extra if base.value(by_id[i]) >= 1)})
        if len(options) == keep:
            break
    if not options and results:
        # Pfeil trifft von hier nichts Zusätzliches: trotzdem einen Zeitpunkt liefern (der späteste,
        # dann ist die Königin am weitesten in der Basis), damit das Feld nicht wegfällt
        options.append({"tick": results[-1][0], "value": 0, "hits": []})
    return options


# ---------------------------------------------------------------------------
# Plan A (Drehbuch): Auftakt KOMPLETT messen statt nach Faustregeln vorwählen
# ---------------------------------------------------------------------------

def base_corner_cell(base, direction):
    """Absetzfeld an der äußersten Ecke der Basis in Richtung `direction` (Raster-Richtung von der Mitte).
    Anton: "einfacher wäre es gewesen, die Queen einfach ganz in der Ecke zu platzieren"."""
    extreme = max((center(item) for item in base.buildings),
                  key=lambda point: (point[0] - base.center[0]) * direction[0] + (point[1] - base.center[1]) * direction[1])
    return base.nearest_cell(extreme)


def queen_cells_around(base, around, extra=(), radius=5, spacing=2, limit=6):
    """Absetzfelder um `around` (mind. `spacing` auseinander) + feste Extra-Felder (z. B. die Ecke)."""
    chosen = [tuple(cell) for cell in extra]
    for cell in sorted((cell for cell in base.cells if math.dist(cell, around) <= radius),
                       key=lambda cell: math.dist(cell, around)):
        if len(chosen) >= limit + len(extra):
            break
        if all(math.dist(cell, other) >= spacing for other in chosen):
            chosen.append(cell)
    return chosen


def measure_opening(engine, setup, base, ids, plan, queen_cells, quake_names=(), workers=2, keep=4, must_cells=()):
    """Den Auftakt einer Linie komplett durchmessen:
      1. Für jedes Königin-Feld die besten Pfeil-Ticks (queen_options).
      2. Für die 3 besten (Feld, Tick): Erdbeben auf jedes wertvolle Gebäude in Reichweite der Linie
         (und auf die Wunsch-Ziele aus dem Drehbuch) -> messen, was zusätzlich fällt.
    Gibt die `keep` besten Varianten zurück: {queen_cell, queen_fire_tick, queen_hits, quake_spot, quake_name,
    value, destroyed}. Gemessen wird mit der Engine, also mit dem echten Erdbeben-Radius."""
    from base_map import line_distance
    combos = []
    for cell in queen_cells:
        for option in queen_options(engine, setup, base, ids, dict(plan, queen_cell=list(cell)),
                                    workers=workers, keep=2, step=8):
            combos.append({"queen_cell": list(cell), "queen_fire_tick": option["tick"],
                           "queen_hits": option["hits"], "arrow_value": option["value"]})
    combos.sort(key=lambda combo: combo["arrow_value"], reverse=True)
    targets = [item for item in base.buildings if base.value(item) >= 3
               and line_distance(center(item), plan["duke_cell"], plan["queen_cell"]) <= 9]
    targets += [item for item in base.buildings if item["name"] in quake_names and item not in targets]
    by_id = {item["id"]: item for item in base.buildings}

    def trial(job):
        combo, target = job
        variant = dict(plan, queen_cell=combo["queen_cell"], queen_fire_tick=combo["queen_fire_tick"],
                       quake_spot=list(center(target)))
        variant.pop("queen_angle", None)
        destroyed, _ = _short_probe(engine, setup, base, ids, variant, until=ticks(14), quakes=True)
        value = sum(base.value(by_id[i]) for i in destroyed if i in by_id)
        return {**combo, "quake_spot": [round(v, 2) for v in center(target)], "quake_name": target["name"],
                "value": round(value, 1),
                "destroyed": sorted(by_id[i]["name"] for i in destroyed if i in by_id and base.value(by_id[i]) >= 3)}

    chosen = combos[:3]
    for cell in must_cells:             # Drehbuch-Feld (z. B. die Ecke) immer mitmessen, auch wenn es nicht top 3 ist
        best_here = next((combo for combo in combos if tuple(combo["queen_cell"]) == tuple(cell)), None)
        if best_here is not None and best_here not in chosen:
            chosen.append(best_here)
    jobs = [(combo, target) for combo in chosen for target in targets]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        variants = list(pool.map(trial, jobs))
    variants.sort(key=lambda variant: variant["value"], reverse=True)
    return variants[:keep], variants


def describe_opening(variant):
    return (f"Königin {tuple(variant['queen_cell'])}, Pfeil bei {variant['queen_fire_tick'] / 62.5:.2f} s "
            f"(trifft {', '.join(variant['queen_hits']) or '-'}), Erdbeben auf {variant['quake_name']} "
            f"-> Wert {variant['value']} ({', '.join(variant['destroyed'])})")

