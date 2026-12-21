#!/usr/bin/env python3
# lalo_live.py - Antons Lalo-Strategie als REGELN, die im Kampf reagieren (Schritt-Modus).
#
# Grundsatz (Antons Regel, gilt ab jetzt immer):
#   Taktik reagiert auf den Kampf, und zwar auf den Tick genau (16 ms),
#   statt nach festen Sekunden.
#
# Aufbau:
#   - LaloController enthält deine Strategie als Regeln ("WENN ..., DANN ...").
#     Jede Regel hat Stellschrauben (Parameter), z. B. "ab wie viel Flächenschaden
#     wird der Wälzer gezündet". Die Suche findet die besten Werte.
#   - Der Kampf läuft in kleinen Schritten (alle 8 Ticks = 0,128 s schauen wir hin).
#     Wenn eine Regel etwas für einen bestimmten Tick plant (z. B. Erdbeben genau
#     20 Ticks nach dem Riesenpfeil), springt die Schleife genau auf diesen Tick.
#
# Die Regeln (deine Beschreibung):
#   R1 Trichter: Königin + Drachenfürst im selben Tick am Einstieg.
#   R2 Fähigkeiten: Riesenpfeil + Raketenrucksack, SOBALD die Königin nahe genug am
#      ersten Ziel auf der Linie ist (Abstand = Parameter).
#   R3 Erdbeben: auf die wichtigen Gebäude der Linie, eine feste Zahl Ticks NACH den
#      Fähigkeiten und schnell hintereinander, damit der Schaden gleichzeitig ankommt
#      (sonst reparieren die Bauhütten dazwischen).
#   R4 Hund + Wächter + Truppenwerfer: sobald die Erdbeben-Ziele zerstört sind
#      (oder nach einer Höchstwartezeit), bei der gewählten Luftabwehr.
#   R5 Hauptlinie: Squads kurz nach dem Hund, breit hinter dem Einstieg. Lakaienprinz dazu.
#   R6 Seiten-Squads: einzeln auf Verteidigungen links/rechts, JEWEILS WENN die
#      Hauptballons auf deren Höhe ankommen.
#   R7 Wälzer: WENN die Ballons in 1 s mehr als X % ihres Lebens verlieren (Flächenschaden).
#   R8 Frost: WENN mindestens N Ballons in Reichweite eines Infernos/Monoliths sind.
#   R9 Wurzelzauber (Overgrowth): WENN die Ballons nahe genug an der Basismitte sind.
#   R10 Gift: WENN mindestens 3 feindliche Truppen nahe bei den Ballons sind.
#   R11 Eilzauber (Clanburg): nacheinander auf die Ballongruppe, wenn sie tiefer eindringt.
#   R13 Totem (Köder): WENN Ballons gleich in Reichweite einer starken Luft-Verteidigung
#      kommen, die nicht eingefroren ist, DANN Totem daneben (höchstens 2).
#   Änderungen nach Antons Review (21.12.): Erdbeben gebündelt auf 1-2 benachbarte Gebäude,
#   Wächter + Truppenwerfer mit der Hauptlinie statt mit dem Hund.
#   R12 Aufräumen: Inferno-Drachen, Lakaien, Bogenschützen, WENN nur noch wenige Ballons
#      leben oder alles verteilt ist und 5 s lang nichts mehr zerstört wurde.
#
# Aufruf (ohne Playground):
#     cd /workspaces/clash-battle-engine
#     .tools/clash-playground-linux-venv/bin/python /workspaces/coc-ai/lalo_live.py
#     ... --random 40 --improve 80 --workers 2

import argparse
import csv
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from engine_live import ENGINE_DIR, Engine, deployable, ticks

LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"
ARMY = ENGINE_DIR / "lalo_army.json"
BUILDING_ID_OFFSET = 500_000_000   # Engine-ID eines Gebäudes = 500000000 + Platz in der Szene (local_replay.py)
BALLOON = 4_000_005                # einzelner Ballon (Mitglied der Ballon-Squads)
OBSERVE_EVERY = 8                  # alle 8 Ticks hinschauen

# Stellschrauben: Name -> (kleinster, größter Wert). Ganze Zahlen.
PARAMETER_RANGES = {
    "angle": (0, 359),             # Einstiegswinkel (Grad) vom Basismittelpunkt aus
    "ability_distance": (2, 10),   # R2: Fähigkeiten, wenn Königin so viele Felder vom 1. Ziel entfernt ist
    "quake_offset": (0, 90),       # R3: Ticks nach den Fähigkeiten bis zum 1. Erdbeben (90 = 1,4 s)
    "quake_spacing": (0, 20),      # R3: Ticks zwischen den Erdbeben
    "quake_target": (0, 3),        # R3: welches wichtige Gebäude der Linie (0 = vorderstes)
    "quake_split": (0, 1),         # R3: 0 = alle 3 auf ein Gebäude, 1 = 2 + 1 auf zwei benachbarte
    "hound_target": (0, 4),        # R4: welche Luftabwehr (0 = nächste zum Einstieg)
    "hound_max_wait": (1, 12),     # R4: höchstens so viele Sekunden nach den Erdbeben warten
    "main_squads": (5, 8),         # R5: Squads in der Hauptlinie
    "main_spread": (1, 5),         # R5: Breite der Hauptlinie in Feldern
    "main_delay": (0, 120),        # R5: Ticks nach dem Hund
    "launcher_delay": (0, 120),    # R5: Ticks nach der Hauptlinie: Truppenwerfer
    "totem_distance": (6, 14),     # R13: Totem, wenn Ballons so nah an einer starken Verteidigung sind
    "side_trigger": (2, 12),       # R6: Seiten-Squad, wenn Ballons so viele Felder vor seinem Ziel sind
    "tome_threshold": (3, 30),     # R7: Wälzer bei so viel % Ballon-Lebensverlust pro Sekunde
    "freeze_balloons": (2, 10),    # R8: Frost, wenn so viele Ballons beim Inferno/Monolith sind
    "overgrowth_distance": (3, 12),# R9: Wurzel, wenn Ballons so nah an der Mitte sind
    "haste_depth": (3, 15),        # R11: erster Eilzauber, wenn Ballons so tief in der Basis sind
    "cleanup_balloons": (0, 6),    # R12: Aufräumen, wenn nur noch so wenige Ballons leben
}

TOTEM_TARGETS = {"Air Defense", "Inferno Tower", "Monolith", "Super Wizard Tower", "Spell Tower"}
FREEZE_TARGETS = {"Inferno Tower", "Monolith", "Super Wizard Tower"}
SIDE_TARGETS = {"Air Defense", "Air Sweeper", "Inferno Tower", "X-Bow", "Multi Archer Tower", "Ricochet Cannon",
                "Wizard Tower", "Super Wizard Tower", "Firespitter", "Spell Tower", "Monolith", "Revenge Tower",
                "Firecracker Tower", "Spiky Tower"}
# Diese Gebäude sind gute Erdbeben-Ziele auf der Linie (Clanburg, Vergeltungsturm, Verteidigungen)
QUAKE_PRIORITY = {"Clan Castle", "Revenge Tower", "Monolith", "Inferno Tower", "Air Defense", "X-Bow",
                  "Multi Archer Tower", "Air Sweeper", "Wizard Tower", "Super Wizard Tower", "Spell Tower"}


def center(item):
    return item["x"] + (item["width"] or 1) / 2, item["y"] + (item["height"] or 1) / 2


def cell_of(point):
    """Kommazahl-Punkt -> Feld (x, y) innerhalb der Karte 0..49."""
    return tuple(min(49, max(0, round(value))) for value in point)


class BaseMap:
    """Basis-Geometrie, einmal pro Basis berechnet."""

    def __init__(self, scene):
        self.buildings = [item for item in scene["objects"] if item["kind"] not in ("wall", "trap") and item["hitpoints"]]
        centers = [center(item) for item in self.buildings]
        self.center = (sum(x for x, _ in centers) / len(centers), sum(y for _, y in centers) / len(centers))
        # Erlaubte Absetzfelder nahe der roten Zone
        free = {(x, y) for x in range(50) for y in range(50) if deployable(scene, x + 0.5, y + 0.5)}
        self.cells = [(x, y) for x, y in free
                      if any((x + dx, y + dy) not in free for dx in (-2, 0, 2) for dy in (-2, 0, 2))] or list(free)

    def nearest_cell(self, point):
        return min(self.cells, key=lambda cell: math.dist(cell, point))

    def entry(self, angle_degrees):
        angle = math.radians(angle_degrees)
        far = (self.center[0] + 40 * math.cos(angle), self.center[1] + 40 * math.sin(angle))
        # Feld nahe der Linie Mitte->außen, das der Mitte am nächsten ist
        close = [cell for cell in self.cells if self.line_distance(cell, self.center, far) < 2.5]
        return min(close or self.cells, key=lambda cell: math.dist(cell, self.center))

    @staticmethod
    def line_distance(point, start, end):
        """Abstand eines Punktes von der Strecke start->end."""
        (px, py), (ax, ay), (bx, by) = point, start, end
        length = math.dist(start, end) or 1
        return abs((bx - ax) * (ay - py) - (ax - px) * (by - ay)) / length


class LaloController:
    """Spielt einen Kampf nach Antons Regeln. Ein Objekt pro Kampf."""

    def __init__(self, params, battle, base, ids):
        self.p, self.battle, self.base, self.ids = params, battle, base, ids
        self.entry = base.entry(params["angle"])
        self.direction = self._unit(base.center[0] - self.entry[0], base.center[1] - self.entry[1])
        self.scheduled = []           # geplante Aktionen: (tick, Funktion)
        self.done = set()             # welche einmaligen Regeln schon ausgelöst wurden
        self.balloon_history = []     # (tick, Ballon-Leben) für die Wälzer-Regel
        self.start_actor_ids = None   # Einheiten, die schon bei Tick 0 da sind (= Verteidiger)
        self.log = []                 # was wann passiert ist (zum Nachvollziehen)
        # Gebäude auf der Linie Einstieg -> Mitte, nach Tiefe sortiert
        on_line = [item for item in base.buildings
                   if BaseMap.line_distance(center(item), self.entry, base.center) < 3.5]
        on_line.sort(key=lambda item: math.dist(center(item), self.entry))
        important = [item for item in on_line if item["name"] in QUAKE_PRIORITY] or on_line
        # R3: Erdbeben gebündelt. Hauptziel A, bei "split" ein zweites Ziel B direkt daneben.
        main_target = important[params["quake_target"] % len(important)] if important else base.buildings[0]
        neighbours = sorted((item for item in base.buildings if item is not main_target
                             and math.dist(center(item), center(main_target)) < 6),
                            key=lambda item: (item["name"] not in QUAKE_PRIORITY,
                                              math.dist(center(item), center(main_target))))
        second = neighbours[0] if params["quake_split"] and neighbours else main_target
        self.quake_targets = [main_target, main_target, second]   # 3 Erdbeben
        self.first_target = (on_line or base.buildings)[0]
        # Luftabwehren nach Abstand zum Einstieg
        defenses = sorted((item for item in base.buildings if item["name"] == "Air Defense"),
                          key=lambda item: math.dist(center(item), self.entry))
        self.hound_target = defenses[params["hound_target"] % len(defenses)] if defenses else self.first_target
        # Seitenziele: links/rechts der Linie, nach Tiefe sortiert
        self.side_targets = sorted((item for item in base.buildings if item["name"] in SIDE_TARGETS
                                    and 4 < abs(self._side(center(item))) < 16),
                                   key=lambda item: self._depth(center(item)))
        self.freeze_targets = [item for item in base.buildings if item["name"] in FREEZE_TARGETS]
        self.squads_left = 16
        self.hastes_cast = 0
        self.totems_cast = 0
        self.totem_used = set()
        self.totem_targets = [item for item in base.buildings if item["name"] in TOTEM_TARGETS]
        self.max_balloons_seen = 0
        self.main_tick = 0
        self.quakes_cast_tick = None

    # --- kleine Geometrie-Helfer --------------------------------------------------
    @staticmethod
    def _unit(dx, dy):
        length = math.hypot(dx, dy) or 1
        return dx / length, dy / length

    def _depth(self, point):
        """Wie weit liegt ein Punkt auf der Linie Richtung Mitte (in Feldern)?"""
        return (point[0] - self.entry[0]) * self.direction[0] + (point[1] - self.entry[1]) * self.direction[1]

    def _side(self, point):
        """Wie weit liegt ein Punkt seitlich der Linie (negativ = links)?"""
        return (point[0] - self.entry[0]) * -self.direction[1] + (point[1] - self.entry[1]) * self.direction[0]

    def _alive(self, item, state):
        row = state["buildings"].get(BUILDING_ID_OFFSET + item["id"])
        return row is not None and row[1] > 0

    def _attackers(self, state):
        """Unsere Einheiten. Mit Team-Info sicher, sonst: alles, was bei Tick 0 noch nicht da war."""
        actors = [actor for actor in state.get("actors", []) if actor["hp"] > 0]
        if actors and actors[0]["team"] is not None:
            return [actor for actor in actors if actor["team"] == 0]
        return [actor for actor in actors if actor["id"] not in self.start_actor_ids]

    def _schedule(self, tick, action, name):
        self.scheduled.append((tick, action, name))

    # --- Hauptschleife -------------------------------------------------------------
    def run(self):
        battle = self.battle
        state = battle.state
        self.start_actor_ids = {actor["id"] for actor in state.get("actors", [])}
        # R1: beide Helden im selben Tick
        battle.deploy("hero", "Archer Queen", *self.entry)
        battle.deploy("hero", "Dragon Duke", *self.entry)
        self.log.append((battle.tick, "Königin + Drachenfürst"))
        last_destruction, last_change = 0, 0
        while not battle.finished():
            # nächster Tick: in 8 Ticks oder früher, falls etwas geplant ist
            target = battle.tick + OBSERVE_EVERY
            if self.scheduled:
                target = min(target, min(tick for tick, _, _ in self.scheduled))
            state = battle.step_to(max(target, battle.tick + 1))
            # geplante Aktionen ausführen, deren Tick erreicht ist
            due = [entry for entry in self.scheduled if entry[0] <= battle.tick]
            self.scheduled = [entry for entry in self.scheduled if entry[0] > battle.tick]
            for _, action, name in due:
                action()
                self.log.append((battle.tick, name))
            self.apply_rules(state)
            # Abbruch, wenn alles verbraucht ist und 10 s nichts mehr passiert
            if state["destruction"] != last_destruction:
                last_destruction, last_change = state["destruction"], battle.tick
            if "cleanup" in self.done and not self.scheduled and battle.tick - last_change > ticks(10):
                break
        return state

    def apply_rules(self, state):
        battle, p, done = self.battle, self.p, self.done
        attackers = self._attackers(state)
        balloons = [actor for actor in attackers if actor["data_id"] == BALLOON]
        queen = next((actor for actor in attackers if actor["data_id"] == 28_000_001), None)

        # R2: Fähigkeiten, wenn die Königin nah genug am ersten Ziel ist (oder nach 6 s spätestens)
        if "abilities" not in done:
            near = queen and math.dist((queen["x"], queen["y"]), center(self.first_target)) <= p["ability_distance"]
            if near or battle.tick > ticks(6):
                battle.ability("Archer Queen")
                battle.ability("Dragon Duke")
                done.add("abilities")
                reason = "Königin nah am Ziel" if near else "Höchstzeit 6 s"
                self.log.append((battle.tick, f"Riesenpfeil + Raketenrucksack ({reason})"))
                # R3: Erdbeben genau quake_offset Ticks später, im Abstand quake_spacing
                for number, building in enumerate(self.quake_targets):
                    tick = battle.tick + p["quake_offset"] + number * p["quake_spacing"]
                    cell = cell_of(center(building))
                    self._schedule(tick, lambda cell=cell: battle.deploy("spell", self.ids["Earthquake"], *cell),
                                   f"Erdbeben auf {building['name']} {cell}")
                self.quakes_cast_tick = battle.tick + p["quake_offset"] + 2 * p["quake_spacing"]

        # R4: Lavahund allein, wenn die Erdbeben-Ziele weg sind (oder Höchstwartezeit)
        if "hound" not in done and self.quakes_cast_tick is not None and battle.tick > self.quakes_cast_tick:
            cleared = not any(self._alive(item, state) for item in self.quake_targets)
            if cleared or battle.tick > self.quakes_cast_tick + ticks(p["hound_max_wait"]):
                cell = self.base.nearest_cell(center(self.hound_target))
                battle.deploy("troop", self.ids["Lava Hound"], *cell)
                done.add("hound")
                self.log.append((battle.tick, f"Lavahund auf {self.hound_target['name']} bei {cell}"))
                self._schedule(battle.tick + p["main_delay"] + 1, self.deploy_main_line, "Hauptlinie")

        # R6: Seiten-Squads, wenn die Hauptballons auf Höhe ihres Ziels ankommen
        if "main" in done and balloons and self.side_targets and self.squads_left > 0:
            front = max(self._depth((actor["x"], actor["y"])) for actor in balloons)
            target = self.side_targets[0]
            if front >= self._depth(center(target)) - p["side_trigger"]:
                self.side_targets.pop(0)
                if self._alive(target, state):
                    cell = self.base.nearest_cell(center(target))
                    battle.deploy("squad", self.ids["Balloon Squad"], *cell)
                    self.squads_left -= 1
                    self.log.append((battle.tick, f"Seiten-Squad auf {target['name']}"))

        # R7: Wälzer bei starkem Flächenschaden auf die Ballons
        if balloons:
            total = sum(actor["hp"] for actor in balloons)
            maximum = sum(actor["max_hp"] for actor in balloons) or 1
            self.balloon_history.append((battle.tick, total))
            # Lebensverlust in der letzten Sekunde (62 Ticks)
            old = [hp for tick, hp in self.balloon_history if tick <= battle.tick - 62]
            if "tome" not in done and "main" in done and old and (old[-1] - total) / maximum * 100 >= p["tome_threshold"]:
                battle.ability("Grand Warden")
                done.add("tome")
                self.log.append((battle.tick, "Ewiger Wälzer (Flächenschaden)"))

        # R8: Frost auf Inferno/Monolith, wenn genug Ballons in Reichweite (ca. 7 Felder)
        freezes = sum(1 for name in done if name.startswith("freeze"))
        if "main" in done and balloons and freezes < 3:
            for item in self.freeze_targets:
                key = f"freeze-{item['id']}"
                if key in done or not self._alive(item, state):
                    continue
                close = sum(1 for actor in balloons if math.dist((actor["x"], actor["y"]), center(item)) < 7)
                if close >= p["freeze_balloons"]:
                    battle.deploy("spell", self.ids["Freeze"], *cell_of(center(item)))
                    done.add(key)
                    self.log.append((battle.tick, f"Frost auf {item['name']}"))
                    break

        # R9: Wurzelzauber auf die Mitte, wenn die Ballons nah genug dran sind
        if "main" in done and balloons and "overgrowth" not in done:
            closest = min(math.dist((actor["x"], actor["y"]), self.base.center) for actor in balloons)
            if closest <= p["overgrowth_distance"]:
                battle.deploy("spell", self.ids["Overgrowth"], *cell_of(self.base.center))
                done.add("overgrowth")
                self.log.append((battle.tick, "Wurzelzauber auf die Mitte"))

        # R10: Gift auf feindliche Truppen nahe den Ballons
        if "main" in done and balloons and "poison" not in done and state.get("actors") and state["actors"][0]["team"] is not None:
            enemies = [actor for actor in state["actors"] if actor["team"] == 1 and actor["hp"] > 0
                       and actor["data_id"] < 28_000_000]   # keine Helden
            near = [actor for actor in enemies
                    if min(math.dist((actor["x"], actor["y"]), (b["x"], b["y"])) for b in balloons) < 5]
            if len(near) >= 3:
                spot = cell_of((sum(a["x"] for a in near) / len(near), sum(a["y"] for a in near) / len(near)))
                battle.deploy("spell", self.ids["Poison"], *spot)
                done.add("poison")
                self.log.append((battle.tick, "Gift auf Clanburg-Truppen"))

        # R11: Eilzauber auf die Ballongruppe, je 3 Felder tiefer der nächste
        if balloons and "main" in done and self.hastes_cast < 4:
            positions = [(actor["x"], actor["y"]) for actor in balloons]
            middle = (sum(x for x, _ in positions) / len(positions), sum(y for _, y in positions) / len(positions))
            if self._depth(middle) >= p["haste_depth"] + 3 * self.hastes_cast:
                battle.deploy("spell", self.ids["Haste"], *cell_of(middle))
                self.hastes_cast += 1
                self.log.append((battle.tick, f"Eilzauber {self.hastes_cast}"))

        # R13: Totem neben starke Luft-Verteidigung, bevor die Ballons in Reichweite kommen
        if "main" in done and balloons and self.totems_cast < 2:
            for item in self.totem_targets:
                if item["id"] in self.totem_used or not self._alive(item, state):
                    continue
                if f"freeze-{item['id']}" in done:
                    continue        # eingefroren -> Totem unnötig
                nearest = min(balloons, key=lambda actor: math.dist((actor["x"], actor["y"]), center(item)))
                distance = math.dist((nearest["x"], nearest["y"]), center(item))
                if distance <= p["totem_distance"]:
                    # 2 Felder vom Gebäude Richtung Ballons: dort lenkt er das Feuer ab
                    cx, cy = center(item)
                    dx, dy = self._unit(nearest["x"] - cx, nearest["y"] - cy)
                    battle.deploy("spell", self.ids["Totem Spell"], *cell_of((cx + 2 * dx, cy + 2 * dy)))
                    self.totem_used.add(item["id"])
                    self.totems_cast += 1
                    self.log.append((battle.tick, f"Totem neben {item['name']}"))
                    break

        # R12: Aufräumen (erst wenn Ballons überhaupt schon da waren und mindestens 5 s nach der Hauptlinie)
        self.max_balloons_seen = max(self.max_balloons_seen, len(balloons))
        if ("cleanup" not in done and "main" in done and self.max_balloons_seen > 0
                and battle.tick > self.main_tick + ticks(5)):
            few = len(balloons) <= p["cleanup_balloons"]
            if few or (self.squads_left == 0 and battle.tick > ticks(60)):
                cell = self.entry
                # Jeder Befehl setzt EINE Einheit ab, darum pro Truppe so oft wie in der Armee
                for name, count in (("Inferno Dragon", 3), ("Minion", 4), ("Archer", 3)):
                    for _ in range(count):
                        battle.deploy("troop", self.ids[name], *cell)
                # Rest der Squads auch noch rein
                while self.squads_left > 0:
                    battle.deploy("squad", self.ids["Balloon Squad"], *cell)
                    self.squads_left -= 1
                done.add("cleanup")
                self.log.append((battle.tick, "Aufräumen"))

    def deploy_main_line(self):
        """R5: Hauptlinie quer zur Angriffsrichtung verteilt, dazu der Lakaienprinz."""
        count = self.p["main_squads"]
        for index in range(count):
            side = (index / max(1, count - 1) * 2 - 1) * self.p["main_spread"]
            point = (self.entry[0] - self.direction[1] * side, self.entry[1] + self.direction[0] * side)
            self.battle.deploy("squad", self.ids["Balloon Squad"], *self.base.nearest_cell(point))
        self.squads_left -= count
        # Wächter + Lakaienprinz MIT der Hauptlinie (Antons Review)
        self.battle.deploy("hero", "Grand Warden", *self.entry)
        self.battle.deploy("hero", "Minion Prince", *self.entry)
        self.main_tick = self.battle.tick
        self.done.add("main")
        # Truppenwerfer kurz danach, ebenfalls am Einstieg
        self._schedule(self.battle.tick + self.p["launcher_delay"] + 1,
                       lambda: self.battle.deploy("siege", self.ids["Air Troop Launcher"], *self.entry),
                       "Truppenwerfer (Clanburg)")


# ---------------------------------------------------------------------------
# Kampf ausführen + Suche
# ---------------------------------------------------------------------------

def play(engine, setup, base, ids, params):
    """Einen Kampf mit diesen Parametern spielen. Gibt (Ergebnis-Dict, Protokoll) zurück."""
    with engine.battle(setup) as battle:
        controller = LaloController(params, battle, base, ids)
        try:
            state = controller.run()
        except Exception as error:          # ein ungültiger Befehl soll nicht die ganze Suche stoppen
            return {"stars": 0, "destruction": 0, "tick": battle.tick, "error": str(error)}, controller.log
        return {"stars": state["stars"], "destruction": state["destruction"], "tick": battle.tick}, controller.log


def score(result):
    """Sterne > Prozent > Zeit (wie in simulator.py)."""
    time_bonus = round(99 * max(0.0, 1 - result["tick"] / ticks(180)))
    return result["stars"] * 10_000 + result["destruction"] * 100 + time_bonus


def main():
    parser = argparse.ArgumentParser(description="Lalo-Regeln im Schritt-Modus + Parametersuche")
    parser.add_argument("--random", type=int, default=30)
    parser.add_argument("--improve", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("lalo_live_results"))
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(exist_ok=True)

    layout = json.loads(LAYOUT.read_bytes())
    army = json.loads(ARMY.read_bytes())
    with Engine(workers=args.workers) as engine:
        setup = engine.prepare(layout, army, th=19, mode="max")
        names = {row["id"]: row["name"] for group in ("units", "squads", "spells", "sieges")
                 for row in engine.library.catalogue()["groups"][group]}
        ids = {names[row["id"]]: row["id"] for group in ("units", "squads", "spells", "sieges")
               for row in setup["army"][group]}

        base = BaseMap(setup["scene"])     # Geometrie nur einmal pro Basis berechnen
        print(f"Basis: {len(base.buildings)} Gebäude, {len(base.cells)} Absetzfelder")

        def evaluate(params):
            result, log = play(engine, setup, base, ids, params)
            return params, result, log

        history, best = [], None
        started = time.perf_counter()

        def run_batch(batch, phase):
            nonlocal best
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for params, result, log in pool.map(evaluate, batch):
                    history.append((phase, params, result))
                    if "error" in result and len(history) <= 3:
                        print(f"  Fehler im Kampf: {result['error']}")
                    if best is None or score(result) > score(best[1]):
                        best = (params, result, log)
                        print(f"  [{phase} {len(history)}] neuer Bestwert: {result['stars']} Sterne, "
                              f"{result['destruction']} %, Score {score(result)}")

        def random_params():
            return {name: rng.randint(low, high) for name, (low, high) in PARAMETER_RANGES.items()}

        def mutate(params):
            new = dict(params)
            name = rng.choice(list(PARAMETER_RANGES))
            low, high = PARAMETER_RANGES[name]
            step = 20 if name == "angle" else max(1, (high - low) // 5)
            value = new[name] + rng.randint(-step, step)
            new[name] = value % 360 if name == "angle" else min(high, max(low, value))
            return new

        run_batch([random_params() for _ in range(args.random)], "zufall")
        done = 0
        while done < args.improve:
            batch = [mutate(best[0]) for _ in range(min(args.workers, args.improve - done))]
            run_batch(batch, "verbessern")
            done += len(batch)
        elapsed = time.perf_counter() - started

    params, result, log = best
    with open(args.out / "history.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["phase", "stars", "destruction", "tick", "score", *PARAMETER_RANGES])
        for phase, row_params, row_result in history:
            writer.writerow([phase, row_result["stars"], row_result["destruction"], row_result["tick"],
                             score(row_result), *(row_params[name] for name in PARAMETER_RANGES)])
    (args.out / "best.json").write_text(json.dumps({"params": params, "result": result, "log": log}, indent=2,
                                                   ensure_ascii=False), encoding="utf-8")
    print(f"\nFertig: {len(history)} Kämpfe in {elapsed:.0f} s ({elapsed / len(history):.2f} s pro Kampf)")
    print(f"Bester Angriff: {result['stars']} Sterne, {result['destruction']} %")
    print("Ablauf des besten Angriffs:")
    for tick, text in log:
        print(f"  {tick / 62.5:6.2f} s (Tick {tick:5}): {text}")
    print("Stellschrauben:", json.dumps(params))


if __name__ == "__main__":
    main()
