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

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
from base_map import angle_between, cell_of, center
from engine_live import ticks
from opening_lines import facing

OBSERVE_EVERY = 8                 # alle 8 Ticks (0,128 s) hinschauen, wie in lalo_live.py
DUKE, QUEEN = 28_000_007, 28_000_001
QUEEN_AIM_TOLERANCE = 10          # Grad: so genau muss die Königin in die geplante Richtung schauen (Anton: 20 zu viel)
QUEEN_TIMEOUT = ticks(6)          # Notfall: so lange nach dem Absetzen spätestens zünden
DEFAULT_QUAKE_OFFSET = 62         # Ticks nach der späteren Fähigkeit bis zum 1. Erdbeben (~1 s)
DEFAULT_QUAKE_SPACING = 8         # Ticks zwischen den Erdbeben


def own_unit(state, data_id, start_ids):
    """Unsere Einheit mit diesem Datentyp (Verteidiger-Helden haben dieselben Typen!).
    Mit Team-Info: Team 0. Sonst: alles, was bei Tick 0 noch nicht da war."""
    for actor in state.get("actors", []):
        if actor["data_id"] != data_id or actor["hp"] <= 0:
            continue
        if actor["team"] == 0 or (actor["team"] is None and actor["id"] not in start_ids):
            return actor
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

