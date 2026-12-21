#!/usr/bin/env python3
# lalo_live.py (Version 4) - Antons Lalo-Strategie als REGELN, die im Kampf reagieren (Schritt-Modus).
#
# Grundsatz (Antons Regel, gilt immer):
#   Taktik reagiert auf den Kampf, auf den Tick genau (16 ms), statt nach festen Sekunden.
#
# Neu in Version 4 (Antons Erklärung an der Basis, 21.12.):
#   1. Helden-Auftakt wird VOR dem Kampf mit Probe-Kämpfen geplant (hero_planner.py):
#      Drachenfürst-Start, Königin-Platz + Pfeil-Richtung und Erdbeben-Punkt nach zerstörtem WERT.
#      Wert = Antons Rangliste (base_map.py): Feuerwerksturm > Multi-Inferno = Super-Magierturm
#      = Clanburg > Luftabwehr.
#   2. "Ecke leer" = keine VERTEIDIGUNG mehr nahe der Landestelle. Erst dann Hund + Ballons.
#   3. Gift zuerst auf gegnerische Helden, die unsere Helden in der Ecke stören.
#   4. Inferno-Drachen 3-8 s nach der Hauptlinie hinter die Ballons, etwas weg von der Ecke
#      (in Laufrichtung), damit sie mit den Ballons mitfliegen.
#   5. Ballons laufen den RING entlang (Richtung = Stellschraube). Seiten-Squads auf ÄUSSERE
#      Gebäude vor der Ballonfront, damit die Ballons nicht nach außen abdriften.
#   6. Beschützer (gegnerische Wächter-Truppe): Frost, wenn er nah an den Ballons ist,
#      Totem HINTER ihn (Logger wirft dann vom Ballonpulk weg).
#
# Die Regeln:
#   Auftakt (hero_planner.HeroOpening): Drachenfürst Tick 0; Raketenrucksack, sobald er da ist;
#      Königin im selben Tick; Riesenpfeil, sobald sie in Plan-Richtung schaut; 3 Erdbeben ~1 s danach.
#   R4  Hund allein zur Luftabwehr, WENN die Ecke keine Verteidigung mehr hat (oder Helden tot,
#       oder Höchstwartezeit). Danach Hauptlinie.
#   R5  Hauptlinie: Squads am Einstieg NEBEN der Ecke (main_offset in Ring-Richtung), Wächter + Lakaienprinz
#       dazu, Truppenwerfer kurz danach.
#
# Version 4.1 (Antons Review von Lauf 4): Ecke wird ab dem ersten Gebäude gemessen (nicht ab dem
#   Kartenrand), mind. 8 s Höchstwartezeit, Hauptlinie + Wächter neben statt in die Helden-Ecke,
#   Lavahund auf die Luftabwehr, auf die die Ballons am Ring zuerst treffen. Neu: --modifier.
#
# Version 4.2 (Antons Review von Lauf 5):
#   - Lavahund vom EINSTIEG aus auf die nächste noch LEBENDE Luftabwehr (nicht auf die andere Seite).
#   - Rest-Verteidigungen der Ecke nach der Höchstwartezeit: je 1 Squad drauf.
#   - Nichts mehr auf einen Punkt: Hauptgruppe 1-2 Squads pro Verteidigung, Rand 1 pro Gebäude,
#     Inferno-Drachen, Lakaien, Bogenschützen und Rest-Squads auf VERSCHIEDENE Gebäude.
#   - Totem/Frost nach der echten Reichweite der Verteidigung (Spieldaten), nicht nach festem Abstand.
#   - Eilzauber auf den Weg zur nächsten Verteidigung.
#   R6  Ring-Squads: einzeln auf äußere Gebäude vor der Front, WENN die Front nah genug dran ist.
#   R7  Ewiger Wälzer: WENN die Ballons in 1 s mehr als X % Leben verlieren.
#   R8  Frost: Multi-Inferno, Feuerwerksturm, Super-Magierturm, WENN genug Ballons in der Nähe.
#   R9  Wurzelzauber auf die Mitte, WENN die Ballons nah dran sind.
#   R10 Gift: a) gegnerische Helden nah an unseren Helden (vor den Ballons),
#             b) sonst mind. 3 Clanburg-Truppen nah an den Ballons.
#   R11 Eilzauber: nacheinander auf die Ballongruppe, je weiter sie den Ring entlang ist.
#   R12 Aufräumen: Lakaien, Bogenschützen, restliche Squads, WENN kaum noch Ballons leben.
#   R13 Totem neben starke Luft-Verteidigung (nicht eingefroren), WENN Ballons gleich in Reichweite.
#   R14 Inferno-Drachen hinter den Ballons.
#   R15 Beschützer: Frost / Totem dahinter.
#
# Aufruf:
#     cd /workspaces/clash-battle-engine
#     .tools/clash-playground-linux-venv/bin/python /workspaces/coc-ai/lalo_live.py --random 40 --improve 80
#     ... --modifier legend_two      (schwerer: Legendenliga "Minus Zwei")

import argparse
import csv
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from base_map import BUILDING_ID_OFFSET, BaseMap, cell_of, center, unit_vector
from engine_live import ENGINE_DIR, Engine, battle_modifiers, guardian_types, ticks
from hero_planner import OBSERVE_EVERY, HeroOpening, HeroPlanner, describe

LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"
ARMY = ENGINE_DIR / "lalo_army.json"
BALLOON = 4_000_005                # einzelner Ballon (Mitglied der Ballon-Squads)
HERO_TYPES = range(28_000_000, 29_000_000)

# Stellschrauben: Name -> (kleinster, größter Wert). Ganze Zahlen.
PARAMETER_RANGES = {
    "plan_rank": (0, 2),           # welcher der 3 besten Helden-Pläne (0 = bester laut Probe)
    "quake_offset": (30, 100),     # Ticks nach der späteren Fähigkeit bis zum 1. Erdbeben (62 = 1 s)
    "quake_spacing": (0, 20),      # Ticks zwischen den Erdbeben
    "corner_radius": (6, 14),      # R4: "Ecke" = Verteidigungen so nah (Felder) am ersten Gebäude bei der Landestelle
    "corner_max_wait": (8, 30),    # R4: höchstens so viele Sekunden nach den Erdbeben auf die Ecke warten
    "hound_target": (0, 1),        # R4: welche LEBENDE Luftabwehr (0 = nächste zum Einstieg, 1 = zweitnächste)
    "corner_squads": (0, 2),       # R4: so viele Squads (je 1 pro Gebäude) auf Rest-Verteidigungen der Ecke
    "main_offset": (0, 12),        # R5: Hauptlinie so viele Felder NEBEN der Ecke, in Laufrichtung des Rings
    "main_squads": (5, 8),         # R5: Squads in der Hauptlinie
    "squads_per_building": (1, 2), # R5: Squads pro Verteidigung in der Hauptgruppe (Anton: 1-2)
    "main_delay": (0, 120),        # R5: Ticks nach dem Hund
    "launcher_delay": (0, 120),    # R5: Ticks nach der Hauptlinie: Truppenwerfer
    "ring_direction": (0, 1),      # R6: 0 = Ring in die eine Richtung, 1 = in die andere
    "ring_spacing": (25, 90),      # R6: Grad zwischen zwei Ring-Squads
    "ring_lead": (5, 45),          # R6: Ring-Squad, wenn die Front so viele Grad vor seinem Gebäude ist
    "infdrag_delay": (3, 8),       # R14: Sekunden nach der Hauptlinie: Inferno-Drachen
    "totem_margin": (0, 4),        # R13/R15: Totem, wenn Ballons so viele Felder VOR der Reichweite sind
    "tome_threshold": (3, 30),     # R7: Wälzer bei so viel % Ballon-Lebensverlust pro Sekunde
    "freeze_balloons": (2, 10),    # R8/R15: Frost, wenn so viele Ballons IN REICHWEITE sind
    "overgrowth_distance": (3, 12),# R9: Wurzel, wenn Ballons so nah an der Mitte sind
    "haste_progress": (10, 90),    # R11: erster Eilzauber nach so viel Grad Ring-Weg, dann alle 30°
    "cleanup_balloons": (0, 6),    # R12: Aufräumen, wenn nur noch so wenige Ballons leben
}

TOTEM_TARGETS = {"Air Defense", "Inferno Tower", "Firecracker Tower", "Super Wizard Tower", "Wizard Tower"}


class LaloController:
    """Spielt einen Kampf nach Antons Regeln. Ein Objekt pro Kampf."""

    def __init__(self, params, battle, base, ids, plans, guardians):
        self.p, self.battle, self.base, self.ids = params, battle, base, ids
        self.plan = dict(plans[params["plan_rank"] % len(plans)], ids=ids,
                         quake_offset=params["quake_offset"], quake_spacing=params["quake_spacing"])
        self.guardians = guardians
        self.log = []                 # was wann passiert ist (zum Nachvollziehen)
        self.scheduled = []           # geplante Aktionen: (Tick, Funktion, Name)
        self.done = set()             # welche einmaligen Regeln schon ausgelöst wurden
        self.balloon_history = []     # (Tick, Ballon-Leben) für den Wälzer
        self.start_ids = {actor["id"] for actor in battle.state.get("actors", [])}
        self.opening = HeroOpening(battle, base, self.plan, self.start_ids, self.log)
        # Die Ecke (das Kuchenstück), die die Helden räumen: um das erste Gebäude bei der Landestelle.
        # (Lauf 4: Die Landestelle lag am Kartenrand, im Umkreis von 4 Feldern stand nichts ->
        #  "Ecke leer" sofort. Darum messen wir jetzt ab dem ersten Gebäude der Basis.)
        self.landing = tuple(self.plan["duke_landing"])
        self.corner_anchor = center(base.nearest_building(self.landing))
        self.corner = [item for item in base.buildings if base.is_defense(item)
                       and math.dist(center(item), self.corner_anchor) <= params["corner_radius"]]
        # Ring: Winkel um die Mitte. sign = +1 oder -1 je nach Laufrichtung
        self.ring_sign = 1 if params["ring_direction"] == 0 else -1
        # Einstieg der Ballons: NEBEN der Ecke, main_offset Felder in Laufrichtung (Antons Erklärung:
        # die Ballons laufen vom Kuchenstück weg den Ring entlang, hinter ihnen ist nichts mehr).
        corner_cell = base.nearest_cell(self.landing)
        angle = base.ring_angle(corner_cell)
        tangent = (-math.sin(angle) * self.ring_sign, math.cos(angle) * self.ring_sign)
        self.entry = base.nearest_cell((corner_cell[0] + params["main_offset"] * tangent[0],
                                        corner_cell[1] + params["main_offset"] * tangent[1]))
        self.entry_angle = base.ring_angle(self.entry)
        # R6: Ring-Gebäude = äußere Gebäude (nicht in der Ecke), nach Ring-Weg sortiert, im Abstand ring_spacing
        outer = sorted((item for item in base.buildings
                        if math.dist(center(item), base.center) >= 0.55 * base.radius
                        and math.dist(center(item), self.corner_anchor) > params["corner_radius"]),
                       key=lambda item: self._progress(center(item)))
        self.ring_targets, last = [], 0.0
        for item in outer:
            progress = self._progress(center(item))
            if progress - last >= params["ring_spacing"] and progress < 330:
                self.ring_targets.append(item)
                last = progress
        self.freeze_targets = [item for item in base.buildings
                               if item["name"] in ("Firecracker Tower", "Super Wizard Tower") or base.is_multi_inferno(item)]
        self.totem_targets = [item for item in base.buildings if item["name"] in TOTEM_TARGETS]
        self.squads_left = 16
        self.hastes_cast = 0
        self.totems_cast = 0
        self.freezes_cast = 0
        self.max_balloons_seen = 0
        self.main_tick = None
        self.front = 0.0              # R6/R11: wie weit die Ballonfront den Ring entlang ist (Grad)
        self.state = battle.state     # letzter beobachteter Zustand (für Helfer wie _alive_buildings)

    # --- Helfer -----------------------------------------------------------------
    def _progress(self, point):
        """Wie weit (in Grad, 0-360) liegt ein Punkt den Ring entlang, ab dem Einstieg, in Laufrichtung?"""
        difference = (self.base.ring_angle(point) - self.entry_angle) * self.ring_sign
        return math.degrees(difference) % 360

    def _alive(self, item, state):
        row = state["buildings"].get(BUILDING_ID_OFFSET + item["id"])
        return row is not None and row[1] > 0

    def _team(self, state, team):
        """Lebende Einheiten eines Teams (0 = wir, 1 = Verteidiger). Ohne Team-Info: nach Start-IDs."""
        result = []
        for actor in state.get("actors", []):
            if actor["hp"] <= 0:
                continue
            side = actor["team"] if actor["team"] is not None else (1 if actor["id"] in self.start_ids else 0)
            if side == team:
                result.append(actor)
        return result

    def _is_guardian(self, actor):
        if self.guardians:
            return actor["data_id"] in self.guardians
        # Ersatzregel: Verteidiger-Truppe mit sehr viel Leben (kein Held)
        return actor["data_id"] not in HERO_TYPES and actor["max_hp"] >= 4000

    def _range(self, item):
        """Reichweite einer Verteidigung in Feldern (aus den Spieldaten, sonst 7)."""
        return self.base.profiles.get(item["id"], {}).get("range") or 7

    def _alive_buildings(self, defenses_only=False):
        state = self.state
        return [item for item in self.base.buildings if self._alive(item, state)
                and (not defenses_only or self.base.is_defense(item))]

    def _spread(self, kind, source, count, targets, per_target=1, anchor=None, radius=8):
        """count Einheiten verteilen: je per_target auf das Absetzfeld vor einem anderen Ziel.
        So bekommt jedes Gebäude seine eigene kleine Gruppe (Anton: nicht alles auf einen Punkt).
        Mit anchor: nur Absetzfelder höchstens radius Felder vom anchor (die Gruppe bleibt auf
        unserer Seite, statt dass ein Squad zu einem fernen Gebäude auf der anderen Seite geht)."""
        allowed = self.base.cells
        if anchor is not None:
            allowed = [cell for cell in self.base.cells if math.dist(cell, anchor) <= radius] or [anchor]
        # Pro Ziel EIN Feld; die Felder verschiedener Ziele mind. 2 Felder auseinander
        # (Anton: 1-3 Felder Abstand, damit sie verschiedene Gebäude angreifen und nicht
        # alle zusammen von Flächenschaden getroffen werden).
        target_cells = {}
        for target in targets:
            goal = center(target)
            free = [cell for cell in allowed if all(math.dist(cell, other) >= 2 for other in target_cells.values())]
            target_cells[target["id"]] = min(free or allowed, key=lambda cell: math.dist(cell, goal))
        cells = []
        for index in range(count):
            if targets:
                cells.append(target_cells[targets[(index // per_target) % len(targets)]["id"]])
            else:
                cells.append(self.entry)
        for cell in cells:
            self.battle.deploy(kind, source, *cell)
        return cells

    def _schedule(self, tick, action, name):
        self.scheduled.append((tick, action, name))

    def _spell(self, name, point, text):
        self.battle.deploy("spell", self.ids[name], *cell_of(point))
        self.log.append((self.battle.tick, text))

    # --- Hauptschleife -------------------------------------------------------------
    def run(self):
        battle = self.battle
        self.opening.start()
        state = battle.state
        last_destruction, last_change = 0, 0
        while not battle.finished():
            # nächster Tick: in 8 Ticks oder früher, falls etwas geplant ist (genau wie im Probe-Kampf)
            target = battle.tick + OBSERVE_EVERY
            planned = [tick for tick, _, _ in self.scheduled]
            if self.opening.next_tick() is not None:
                planned.append(self.opening.next_tick())
            if planned:
                target = min(target, min(planned))
            state = battle.step_to(max(target, battle.tick + 1))
            self.opening.update(state)              # Helden-Auftakt (wie geplant)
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
        self.state = state
        battle, p, done, tick = self.battle, self.p, self.done, self.battle.tick
        ours = self._team(state, 0)
        enemies = self._team(state, 1)
        balloons = [actor for actor in ours if actor["data_id"] == BALLOON]
        our_heroes = [actor for actor in ours if actor["data_id"] in HERO_TYPES]
        main = "main" in done
        quakes_tick = self.opening.ticks.get("quakes")

        # R10a: Gift auf gegnerische Helden, die unsere Helden in der Ecke stören (vor den Ballons)
        if "poison" not in done and not main and our_heroes:
            near = [enemy for enemy in enemies if enemy["data_id"] in HERO_TYPES
                    and min(math.dist((enemy["x"], enemy["y"]), (hero["x"], hero["y"])) for hero in our_heroes) < 6]
            if near:
                spot = (sum(e["x"] for e in near) / len(near), sum(e["y"] for e in near) / len(near))
                self._spell("Poison", spot, "Gift auf gegnerische Helden (Unterstützung in der Ecke)")
                done.add("poison")

        # R4: Ecke ohne Verteidigung? Erst DANN Lavahund (allein zur Luftabwehr), danach die Hauptlinie.
        if "hound" not in done and quakes_tick is not None and tick > quakes_tick:
            corner_left = [item for item in self.corner if self._alive(item, state)]
            heroes_dead = not our_heroes
            waited_out = tick > quakes_tick + ticks(p["corner_max_wait"])
            if not corner_left or heroes_dead or waited_out:
                reason = ("Ecke ohne Verteidigung" if not corner_left else "Helden tot" if heroes_dead
                          else f"Höchstwartezeit, noch {len(corner_left)} Verteidigungen in der Ecke")
                done.add("hound")
                # Rest-Verteidigungen der Ecke: je 1 Squad pro Gebäude, damit der Trichter ganz aufgeht
                leftovers = corner_left[:p["corner_squads"]]
                if leftovers and self.squads_left >= len(leftovers):
                    self._spread("squad", self.ids["Balloon Squad"], len(leftovers), leftovers)
                    self.squads_left -= len(leftovers)
                    self.log.append((tick, f"{len(leftovers)} Squad(s) auf Rest der Ecke: "
                                           f"{', '.join(item['name'] for item in leftovers)}"))
                # Lavahund: lebende Luftabwehren nach Abstand zum Einstieg; absetzen nahe am Einstieg
                # (höchstens 6 Felder weg), auf dem Feld, das der Luftabwehr am nächsten ist.
                air_defenses = sorted((item for item in self._alive_buildings() if item["name"] == "Air Defense"),
                                      key=lambda item: math.dist(center(item), self.entry))
                if air_defenses:
                    target = air_defenses[min(p["hound_target"], len(air_defenses) - 1)]
                    near_entry = [cell for cell in self.base.cells if math.dist(cell, self.entry) <= 6] or [self.entry]
                    cell = min(near_entry, key=lambda cell: math.dist(cell, center(target)))
                    battle.deploy("troop", self.ids["Lava Hound"], *cell)
                    self.log.append((tick, f"Lavahund auf {target['name']} bei {cell} ({reason})"))
                self._schedule(tick + p["main_delay"] + 1, self.deploy_main_line, "Hauptlinie")

        if not main:
            return

        # Ring-Weg der Ballonfront (wie weit sind die vordersten Ballons den Ring entlang?)
        # Nur Ballons außerhalb der Mitte zählen: nahe der Mitte springt der Winkel wild hin und her.
        # Ausreißer in die falsche Richtung (> 300°) ignorieren. Die Front darf pro Schritt höchstens
        # 2° wachsen (ein Ballon schafft in 0,128 s viel weniger), damit ein Sprung nicht alle
        # Ring-Squads und Eilzauber auf einmal auslöst.
        progresses = [self._progress((actor["x"], actor["y"])) for actor in balloons
                      if math.dist((actor["x"], actor["y"]), self.base.center) >= 0.35 * self.base.radius]
        leading = max((value for value in progresses if value < 300), default=self.front)
        self.front = max(self.front, min(leading, self.front + 2))
        front = self.front
        middle = ((sum(a["x"] for a in balloons) / len(balloons), sum(a["y"] for a in balloons) / len(balloons))
                  if balloons else None)

        # R6: Ring-Squads auf äußere Gebäude vor der Front
        while self.ring_targets and self.squads_left > 0 and balloons:
            target = self.ring_targets[0]
            if front < self._progress(center(target)) - p["ring_lead"]:
                break
            self.ring_targets.pop(0)
            if self._alive(target, state):
                cell = self.base.nearest_cell(center(target))
                battle.deploy("squad", self.ids["Balloon Squad"], *cell)
                self.squads_left -= 1
                self.log.append((tick, f"Ring-Squad auf {target['name']} ({self._progress(center(target)):.0f}°)"))

        # R7: Wälzer bei starkem Flächenschaden auf die Ballons
        if balloons:
            total = sum(actor["hp"] for actor in balloons)
            maximum = sum(actor["max_hp"] for actor in balloons) or 1
            self.balloon_history.append((tick, total))
            old = [hp for old_tick, hp in self.balloon_history if old_tick <= tick - 62]
            if "tome" not in done and old and (old[-1] - total) / maximum * 100 >= p["tome_threshold"]:
                battle.ability("Grand Warden")
                done.add("tome")
                self.log.append((tick, "Ewiger Wälzer (Flächenschaden)"))

        # R15: Beschützer nah an den Ballons -> Frost; sonst Totem HINTER ihn
        for guardian in (enemy for enemy in enemies if self._is_guardian(enemy)):
            position = (guardian["x"], guardian["y"])
            close = sum(1 for actor in balloons if math.dist((actor["x"], actor["y"]), position) < 6)
            key = f"guardian-freeze-{guardian['id']}"
            if close >= p["freeze_balloons"] and key not in done and self.freezes_cast < 3:
                self._spell("Freeze", position, "Frost auf den Beschützer")
                done.add(key)
                self.freezes_cast += 1
            elif middle and self.totems_cast < 2 and f"guardian-totem-{guardian['id']}" not in done \
                    and math.dist(position, middle) <= 6 + p["totem_margin"]:
                away = unit_vector(position[0] - middle[0], position[1] - middle[1])
                self._spell("Totem Spell", (position[0] + 3 * away[0], position[1] + 3 * away[1]),
                            "Totem hinter den Beschützer")
                done.add(f"guardian-totem-{guardian['id']}")
                self.totems_cast += 1

        # R8: Frost auf Multi-Inferno / Feuerwerksturm / Super-Magierturm, wenn genug Ballons dort sind
        if balloons and self.freezes_cast < 3:
            for item in self.freeze_targets:
                key = f"freeze-{item['id']}"
                if key in done or not self._alive(item, state):
                    continue
                reach = self._range(item)
                close = sum(1 for actor in balloons if math.dist((actor["x"], actor["y"]), center(item)) <= reach)
                if close >= p["freeze_balloons"]:
                    self._spell("Freeze", center(item), f"Frost auf {item['name']} ({close} Ballons in Reichweite)")
                    done.add(key)
                    self.freezes_cast += 1
                    break

        # R9: Wurzelzauber auf die Mitte, wenn die Ballons nah genug dran sind
        if balloons and "overgrowth" not in done:
            closest = min(math.dist((actor["x"], actor["y"]), self.base.center) for actor in balloons)
            if closest <= p["overgrowth_distance"]:
                self._spell("Overgrowth", self.base.center, "Wurzelzauber auf die Mitte")
                done.add("overgrowth")

        # R10b: Gift auf Clanburg-Truppen nahe den Ballons (falls noch nicht für Helden benutzt)
        if balloons and "poison" not in done:
            troops = [enemy for enemy in enemies if enemy["data_id"] not in HERO_TYPES and not self._is_guardian(enemy)]
            near = [enemy for enemy in troops
                    if min(math.dist((enemy["x"], enemy["y"]), (b["x"], b["y"])) for b in balloons) < 5]
            if len(near) >= 3:
                spot = (sum(e["x"] for e in near) / len(near), sum(e["y"] for e in near) / len(near))
                self._spell("Poison", spot, "Gift auf Clanburg-Truppen")
                done.add("poison")

        # R11: Eilzauber auf die Ballongruppe, je 30° weiter den Ring entlang der nächste
        if middle and self.hastes_cast < 4 and front >= p["haste_progress"] + 30 * self.hastes_cast:
            self.hastes_cast += 1
            # Auf den Weg zur nächsten Verteidigung: 3 Felder von der Ballongruppe in ihre Richtung
            defenses = self._alive_buildings(defenses_only=True)
            spot = middle
            if defenses:
                goal = center(min(defenses, key=lambda item: math.dist(center(item), middle)))
                step = unit_vector(goal[0] - middle[0], goal[1] - middle[1])
                spot = (middle[0] + 3 * step[0], middle[1] + 3 * step[1])
            self._spell("Haste", spot, f"Eilzauber {self.hastes_cast} (Weg zur nächsten Verteidigung)")

        # R13: Totem neben starke Luft-Verteidigung, bevor die Ballons in Reichweite kommen
        if balloons and self.totems_cast < 2:
            for item in self.totem_targets:
                if f"totem-{item['id']}" in done or f"freeze-{item['id']}" in done or not self._alive(item, state):
                    continue
                nearest = min(balloons, key=lambda actor: math.dist((actor["x"], actor["y"]), center(item)))
                if math.dist((nearest["x"], nearest["y"]), center(item)) <= self._range(item) + p["totem_margin"]:
                    cx, cy = center(item)
                    dx, dy = unit_vector(nearest["x"] - cx, nearest["y"] - cy)
                    self._spell("Totem Spell", (cx + 2 * dx, cy + 2 * dy), f"Totem neben {item['name']}")
                    done.add(f"totem-{item['id']}")
                    self.totems_cast += 1
                    break

        # R12: Aufräumen (erst wenn Ballons schon da waren und mind. 5 s nach der Hauptlinie)
        self.max_balloons_seen = max(self.max_balloons_seen, len(balloons))
        if "cleanup" not in done and self.max_balloons_seen > 0 and tick > self.main_tick + ticks(5):
            if len(balloons) <= p["cleanup_balloons"] or (self.squads_left == 0 and tick > ticks(60)):
                # Verteilt auf die übrigen Gebäude: zuerst die, die am nächsten am Rand (an einem
                # Absetzfeld) stehen. Jede Einheit bekommt ein anderes Gebäude.
                def edge_distance(item):
                    return math.dist(self.base.nearest_cell(center(item)), center(item))

                remaining = sorted(self._alive_buildings(), key=edge_distance)
                defenses = sorted(self._alive_buildings(defenses_only=True), key=edge_distance) or remaining
                for name, count in (("Minion", 4), ("Archer", 3)):
                    self._spread("troop", self.ids[name], count, remaining)
                if self.squads_left > 0:
                    self._spread("squad", self.ids["Balloon Squad"], self.squads_left, defenses)
                    self.squads_left = 0
                done.add("cleanup")
                self.log.append((tick, f"Aufräumen verteilt auf {min(len(remaining), 7)} Gebäude"))

    def deploy_main_line(self):
        """R5: Hauptlinie quer zur Richtung Mitte am Einstieg, dazu Wächter + Lakaienprinz."""
        # Anton: 1-2 Squads pro Verteidigung, nicht alle auf einen Punkt. Ziele = die lebenden
        # Verteidigungen, die dem Einstieg am nächsten sind (Ballons greifen nur Verteidigungen an).
        count = min(self.p["main_squads"], self.squads_left)
        per = self.p["squads_per_building"]
        # Die nächsten Verteidigungen zum Einstieg. Die Absetzfelder bleiben trotzdem auf unserer Seite
        # (anchor, 8 Felder) und liegen je Ziel mind. 2 Felder auseinander.
        targets = sorted(self._alive_buildings(defenses_only=True),
                         key=lambda item: math.dist(center(item), self.entry))[:math.ceil(count / per)]
        cells = self._spread("squad", self.ids["Balloon Squad"], count, targets, per_target=per,
                             anchor=self.entry, radius=8)
        self.squads_left -= count
        self.log.append((self.battle.tick, f"Hauptgruppe: {count} Squads auf {len(targets)} Verteidigungen "
                                           f"({', '.join(item['name'] for item in targets)}), Felder {cells}"))
        self.battle.deploy("hero", "Grand Warden", *self.entry)
        self.battle.deploy("hero", "Minion Prince", *self.entry)
        self.main_tick = self.battle.tick
        self.done.add("main")
        self._schedule(self.battle.tick + self.p["launcher_delay"] + 1,
                       lambda: self.battle.deploy("siege", self.ids["Air Troop Launcher"], *self.entry),
                       "Truppenwerfer (Clanburg)")
        # R14: Inferno-Drachen ein paar Sekunden später, etwas weg von der Ecke IN Laufrichtung des Rings
        tangent = (-math.sin(self.entry_angle) * self.ring_sign, math.cos(self.entry_angle) * self.ring_sign)
        spot = self.base.nearest_cell((self.entry[0] + 4 * tangent[0], self.entry[1] + 4 * tangent[1]))

        def dragons():
            # jeder Drache auf ein anderes Gebäude nahe diesem Punkt (verschiedene Ziele)
            targets = sorted(self._alive_buildings(), key=lambda item: math.dist(center(item), spot))[:3]
            cells = self._spread("troop", self.ids["Inferno Dragon"], 3, targets, anchor=spot, radius=6)
            self.log.append((self.battle.tick, f"Inferno-Drachen bei {cells}"))

        self._schedule(self.battle.tick + ticks(self.p["infdrag_delay"]), dragons, "Inferno-Drachen")


# ---------------------------------------------------------------------------
# Kampf ausführen + Suche
# ---------------------------------------------------------------------------

def play(engine, setup, base, ids, plans, guardians, params, record=False):
    """Einen Kampf spielen. Gibt (Ergebnis-Dict, Protokoll) zurück.
    Mit record=True steht im Ergebnis zusätzlich die Aufnahme für den Playground."""
    with engine.battle(setup) as battle:
        controller = LaloController(params, battle, base, ids, plans, guardians)
        try:
            state = controller.run()
        except Exception as error:          # ein ungültiger Befehl soll nicht die ganze Suche stoppen
            return {"stars": 0, "destruction": 0, "tick": battle.tick, "error": str(error)}, controller.log
        result = {"stars": state["stars"], "destruction": state["destruction"], "tick": battle.tick}
        if record:
            result["recording"] = battle.recording()
        return result, controller.log


def score(result):
    """Sterne > Prozent > Zeit (wie in simulator.py)."""
    time_bonus = round(99 * max(0.0, 1 - result["tick"] / ticks(180)))
    return result["stars"] * 10_000 + result["destruction"] * 100 + time_bonus


def main():
    parser = argparse.ArgumentParser(description="Lalo-Regeln im Schritt-Modus + Helden-Planer + Parametersuche")
    parser.add_argument("--random", type=int, default=30)
    parser.add_argument("--improve", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("/workspaces/coc-ai/lalo_live_results"))
    parser.add_argument("--params", help="keine Suche: nur diese Stellschrauben spielen (JSON-Text)")
    parser.add_argument("--replan", action="store_true", help="Helden-Plan neu berechnen statt hero_plans.json zu laden")
    parser.add_argument("--modifier", default="none",
                        choices=["none", "hard_mode", "legend_one", "legend_two", "legend_three"],
                        help="Kampf schwerer machen (Legendenliga-Modifier der Engine), z. B. legend_two")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(exist_ok=True)

    layout = json.loads(LAYOUT.read_bytes())
    army = json.loads(ARMY.read_bytes())
    with Engine(workers=args.workers) as engine:
        modifier = None if args.modifier == "none" else args.modifier
        setup = engine.prepare(layout, army, th=19, mode="max", modifier=modifier)
        if modifier:
            print(f"Modifier {modifier}: {battle_modifiers()[modifier]}")
        names = {row["id"]: row["name"] for group in ("units", "squads", "spells", "sieges")
                 for row in engine.library.catalogue()["groups"][group]}
        ids = {names[row["id"]]: row["id"] for group in ("units", "squads", "spells", "sieges")
               for row in setup["army"][group]}
        base = BaseMap(setup["scene"])     # Geometrie + Werte nur einmal pro Basis berechnen
        guardians = guardian_types()
        print(f"Basis: {len(base.buildings)} Gebäude, {len(base.cells)} Absetzfelder, "
              f"{len(guardians)} Beschützer-Typen bekannt")

        # --- 1. Helden-Auftakt planen (oder gespeicherten Plan laden) ---
        # Pro Modifier ein eigener Plan (mit Modifier richten die Helden weniger/anders Schaden an)
        plan_file = args.out / ("hero_plans.json" if not modifier else f"hero_plans_{modifier}.json")
        if plan_file.exists() and not args.replan:
            plans = json.loads(plan_file.read_text(encoding="utf-8"))
            print(f"Helden-Plan geladen aus {plan_file} (neu rechnen mit --replan)")
        else:
            started = time.perf_counter()
            planner = HeroPlanner(engine, setup, base, ids, workers=args.workers)
            plans = planner.plan()
            plan_file.write_text(json.dumps(plans, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Helden-Plan: {planner.probes} Probe-Kämpfe in {time.perf_counter() - started:.0f} s")
        for rank, plan in enumerate(plans):
            print(f"  Plan {rank}: {describe(plan)}")

        # --- 2. Parametersuche für den Rest des Angriffs ---
        def evaluate(params):
            result, log = play(engine, setup, base, ids, plans, guardians, params)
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
            step = max(1, (high - low) // 5)
            new[name] = min(high, max(low, new[name] + rng.randint(-step, step)))
            return new

        if args.params:
            run_batch([json.loads(args.params)], "vorgegeben")
            args.improve = 0
        else:
            run_batch([random_params() for _ in range(args.random)], "zufall")
        done = 0
        while done < args.improve:
            batch = [mutate(best[0]) for _ in range(min(args.workers, args.improve - done))]
            run_batch(batch, "verbessern")
            done += len(batch)
        elapsed = time.perf_counter() - started
        # Den besten Angriff noch einmal spielen (deterministisch) und als Aufnahme speichern
        replay_result, _ = play(engine, setup, base, ids, plans, guardians, best[0], record=True)
        if "recording" in replay_result:
            (args.out / "best_replay.json").write_text(json.dumps(replay_result["recording"]), encoding="utf-8")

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
    print(f"Bester Angriff: {result['stars']} Sterne, {result['destruction']} % (Plan {params['plan_rank']})")
    print("Ablauf des besten Angriffs:")
    for tick, text in log:
        print(f"  {tick / 62.5:6.2f} s (Tick {tick:5}): {text}")
    print("Stellschrauben:", json.dumps(params))
    print(f"Aufnahme zum Ansehen im Playground: {args.out / 'best_replay.json'}")


if __name__ == "__main__":
    main()
