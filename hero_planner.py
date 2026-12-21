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

from base_map import angle_between, cell_of, center
from engine_live import ticks

OBSERVE_EVERY = 8                 # alle 8 Ticks (0,128 s) hinschauen, wie in lalo_live.py
DUKE, QUEEN = 28_000_007, 28_000_001
QUEEN_AIM_TOLERANCE = 20          # Grad: so genau muss die Königin in die geplante Richtung schauen
QUEEN_TIMEOUT = ticks(6)          # Notfall: so lange nach dem Absetzen spätestens zünden
DEFAULT_QUAKE_OFFSET = 62         # Ticks nach der späteren Fähigkeit bis zum 1. Erdbeben (~1 s)
DEFAULT_QUAKE_SPACING = 8         # Ticks zwischen den Erdbeben
MEASURE_AFTER = ticks(6)          # so lange nach der letzten Aktion messen wir den zerstörten Wert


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
        return min((tick for tick, _ in self.scheduled), default=None)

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
            if wanted is None:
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
        abilities_done = "duke" in self.ticks and ("queen" in self.ticks or plan.get("queen_angle") is None)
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
            while not battle.finished():
                target = battle.tick + OBSERVE_EVERY
                scheduled = opening.next_tick()
                if scheduled is not None:
                    target = min(target, scheduled)
                state = battle.step_to(max(target, battle.tick + 1))
                opening.update(state)
                if observe_queen:
                    # zuschauen, bis die Königin 6 s auf dem Feld war
                    if "queen_deploy" in opening.ticks and battle.tick > opening.ticks["queen_deploy"] + QUEEN_TIMEOUT:
                        break
                elif "duke" in opening.ticks and not opening.scheduled \
                        and ("queen" in opening.ticks or not plan.get("queen_cell")) \
                        and ("quakes" in opening.ticks or not plan.get("quake_spot")) \
                        and battle.tick > opening.last_action_tick() + MEASURE_AFTER:
                    break
                if battle.tick > ticks(30):          # Sicherheitsnetz
                    break
        self.probes += 1
        return self.base.destroyed_value(state), opening, state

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
