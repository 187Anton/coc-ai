#!/usr/bin/env python3
# lalo_live.py (Version 5) - Antons Lalo-Strategie als REGELN, die im Kampf reagieren (Schritt-Modus).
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
#
# Version 4.3 (Antons Review von Lauf 6):
#   - Wurzelzauber wirklich nutzen: Er nimmt eine Gruppe starker Luft-Verteidigungen kurz aus dem
#     Spiel, damit der Schaden zeitlich verteilt kommt. Frost geht nicht mehr in denselben Bereich.
#   - Ewiger Wälzer erst, wenn die Ballons im Flächenschaden stecken, nicht direkt nach dem Absetzen.
#   R6  Ring-Squads: einzeln auf äußere Gebäude vor der Front, WENN die Front nah genug dran ist.
#   R7  Ewiger Wälzer: WENN die Ballons in 1 s mehr als X % Leben verlieren UND gerade in Reichweite
#       von starkem Flächenschaden sind (nicht schon direkt nach dem Absetzen).
#   R8  Frost: Multi-Inferno, Feuerwerksturm, Super-Magierturm, WENN genug Ballons in der Nähe.
#   R9  Wurzelzauber (Overgrowth) nimmt Gebäude kurz aus dem Spiel (unsichtbar für Truppen, greifen nicht
#       an). Auf eine GRUPPE starker Luft-Verteidigungen, WENN die Ballons gleich in ihre Reichweite kommen.
#   R10 Gift: a) gegnerische Helden nah an unseren Helden (vor den Ballons),
#             b) sonst mind. 3 Clanburg-Truppen nah an den Ballons.
#   R11 Eilzauber: nacheinander auf die Ballongruppe, je weiter sie den Ring entlang ist.
#   R12 Aufräumen: Lakaien, Bogenschützen, restliche Squads, WENN kaum noch Ballons leben.
#   R13 Totem neben starke Luft-Verteidigung (nicht eingefroren), WENN Ballons gleich in Reichweite.
#   R14 Inferno-Drachen hinter den Ballons.
#   R15 Beschützer: Frost / Totem dahinter.
#
# Version 5 (Antons echter 3-Sterne-Angriff auf seine Basis, Video + Erklärung 21.12.):
#   - Planer zählt getötete GEGNERISCHE HELDEN als Wert und misst 25 s statt 6 s: Die Helden-Ecke
#     (bei Anton: 4 Helden + 2 Super-Magiertürme unten) wird so als wertvoll erkannt.
#   - R4 wartet, bis in der Ecke keine Verteidigung UND kein gegnerischer Held mehr lebt (bis 50 s).
#   - Seite erst NACH der Ecke wählen: Die Ballons fliegen in die Richtung, in der weniger
#     Luft-Verteidigung übrig ist; sie kommen von der ANDEREN Seite der Ecke rein (Anton: "ich gehe
#     von rechts rein, weil links mehr Gebäude weg waren").
#   - Lavahund optional von der anderen Flanke, damit er quer fliegt und Luftfallen auslöst.
#   R16 Wutturm/Zauberturm löst aus (Ballons in seiner Reichweite): Totem beim Feuerwerksturm +
#       Frost auf den nächsten Multi-Inferno.
#   R11 neu: Eilzauber nach Ereignis: Ballon-Pulk in Reichweite eines Luftfegers oder starken
#       Flächenschadens (statt nach Ring-Weg).
#   R9  neu als Wahl: Wurzelzauber als SPERRE hinter/neben den Ballons (sie können nur noch in
#       Laufrichtung) statt auf die Gruppe vor ihnen.
#   R17 Zweite Welle: Wenn die erste Welle fast tot ist, neue Squads vom Einstieg auf die nächsten
#       Verteidigungen.
#   R18 Lakaienprinz-Fähigkeit aufheben bis zum Schluss (nur noch wenige Verteidigungen).
#   Datensammlung: jeder Kampf landet in lalo_live_results/dataset.jsonl (für die spätere Lern-Phase).
#
# Version 6 (Antons Review von Lauf 7: "wir drehen uns im Kreis"):
#   - Der Auftakt wird NICHT mehr nach einer geschätzten Wertzahl gewählt, sondern jede Linie
#     (24 Winkel + Vorgaben wie --duke-clock 12) wird als GANZER Kampf gespielt. Es zählen nur
#     Sterne und Prozent. Die besten Linien (Vorgaben immer dabei) gehen in die Parametersuche.
#   - Linie = Drachenfürst über die Mitte, Königin auf der Landeseite mit Pfeil zurück zur Mitte,
#     3 Erdbeben auf das wertvollste Gebäude nahe der Linie (hero_planner.line_plans).
#   - Ecke größer (8-16 Felder); gegnerische Helden zählen zur Ecke, wenn sie höchstens 10-14 Felder
#     davon weg sind (Anton: nicht auf Helden in der Mitte warten, nur auf die in der Ecke).
#   - Gift auf die Stelle mit den meisten Gegnern (Helden + Clanburg-Truppen) in der Ecke.
#   - Eilzauber nie zweimal auf dieselbe Stelle / für dasselbe Gebäude.
#
# Aufruf:
#     cd /workspaces/clash-battle-engine
#     .tools/clash-playground-linux-venv/bin/python /workspaces/coc-ai/attack/lalo_live.py --random 40 --improve 80
#     ... --modifier legend_two      (schwerer: Legendenliga "Minus Zwei")
#     ... --layout /workspaces/coc-ai/data/bases/meine_basis_max.json --defense /workspaces/coc-ai/data/defenses/defense_anton.json
#     ... --levels /workspaces/coc-ai/data/armies/anton_levels.json   (deine echten Level statt Max-Level)
#     ... --duke-clock 12        (Linie fest dazunehmen: Drachenfürst startet bei 12 Uhr, wie Anton)
#         (eigene Basis; --defense nimmt defense_anton.json (Regeln, siehe defense_spec.py) oder den Playground-Export)

import argparse
import csv
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from base_map import BUILDING_ID_OFFSET, BaseMap, cell_of, center, enemy_heroes, unit_vector
from engine_live import ENGINE_DIR, Engine, battle_modifiers, describe_defenses, guardian_types, ticks
from hero_planner import (OBSERVE_EVERY, HeroOpening, base_corner_cell, clock_direction, describe_line,
                          describe_opening, line_plan, line_plans, measure_opening, queen_cells_around, queen_options)

LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"
REPO = Path(__file__).resolve().parents[1]      # Hauptordner coc-ai (diese Datei liegt in coc-ai/attack)
ARMY = REPO / "data/armies/lalo_army.json"
BALLOON = 4_000_005                # einzelner Ballon (Mitglied der Ballon-Squads)
HERO_TYPES = range(28_000_000, 29_000_000)
SPELL_TOWER_RANGE = 6              # Felder, GESCHÄTZT, falls die Spieldaten keine Reichweite liefern
POISON_RADIUS = 4                  # Felder, GESCHÄTZT (Giftzauber-Radius)
HASTE_MIN_DISTANCE = 5             # R11: neuer Eilzauber mind. so viele Felder weg von jedem früheren

# Stellschrauben: Name -> (kleinster, größter Wert). Ganze Zahlen.
PARAMETER_RANGES = {
    "plan_rank": (0, 2),           # welcher der 3 besten Helden-Pläne (0 = bester laut Probe)
    "queen_choice": (0, 3),        # Pfeil: 0 = wenn sie Richtung Mitte schaut, 1-3 = vorab simulierter Tick Nr. 1-3
    "quake_choice": (0, 2),        # welches Erdbeben-Ziel der Linie (0 = wertvollstes, 1 = zweites, ...)
    "quake_offset": (30, 100),     # Ticks nach der späteren Fähigkeit bis zum 1. Erdbeben (62 = 1 s)
    "quake_spacing": (0, 20),      # Ticks zwischen den Erdbeben
    "corner_radius": (8, 16),      # R4: "Ecke" = Verteidigungen so nah (Felder) am ersten Gebäude bei der Landestelle
    "corner_max_wait": (15, 50),   # R4: höchstens so viele Sekunden nach den Erdbeben auf die Ecke warten
    "extra_wait": (0, 20),         # R4: nach "Ecke frei" noch so viele Sekunden warten (Anton: 10-15 s Puffer)
    "opening_choice": (0, 3),      # Drehbuch: welche gemessene Auftakt-Variante (0 = beste/Drehbuch)
    "enemy_hero_radius": (10, 14), # R4: gegnerische Helden so nah (Felder) an der Ecke müssen erst tot sein.
                                   #     Anton: nur die Helden IN der Ecke zählen, nicht die in der Mitte.
    "poison_min": (2, 4),          # R10a: Gift, wenn so viele Gegner (Helden + Clanburg) im Giftradius stehen
    "hound_target": (0, 1),        # R4: welche LEBENDE Luftabwehr (0 = nächste zum Einstieg, 1 = zweitnächste)
    "corner_squads": (0, 2),       # R4: so viele Squads (je 1 pro Gebäude) auf Rest-Verteidigungen der Ecke
    "main_offset": (0, 12),        # R5: Hauptlinie so viele Felder NEBEN der Ecke, in Laufrichtung des Rings
    "main_squads": (5, 8),         # R5: Squads in der Hauptlinie
    "squads_per_building": (1, 2), # R5: Squads pro Verteidigung in der Hauptgruppe (Anton: 1-2)
    "main_delay": (0, 120),        # R5: Ticks nach dem Hund
    "launcher_delay": (0, 120),    # R5: Ticks nach der Hauptlinie: Truppenwerfer
    "ring_flip": (0, 1),           # 0 = Antons Regel (Richtung mit weniger Luft-Verteidigung), 1 = andersrum
    "entry_side": (0, 1),          # 0 = Einstieg auf der ANDEREN Seite der Ecke (Anton), 1 = in Laufrichtung (v4)
    "hound_cross": (0, 1),         # 1 = Hund von der anderen Flanke, quer über die Basis zur Luftabwehr
    "ring_spacing": (25, 90),      # R6: Grad zwischen zwei Ring-Squads
    "ring_lead": (5, 45),          # R6: Ring-Squad, wenn die Front so viele Grad vor seinem Gebäude ist
    "infdrag_delay": (3, 8),       # R14: Sekunden nach der Hauptlinie: Inferno-Drachen
    "totem_margin": (0, 4),        # R13/R15: Totem, wenn Ballons so viele Felder VOR der Reichweite sind
    "tome_threshold": (5, 30),     # R7: Wälzer bei so viel % Ballon-Lebensverlust pro Sekunde (+ Flächenschaden in Reichweite)
    "tome_splash": (1, 3),         # R7: ... und so viele Flächenschaden-Verteidigungen haben Ballons in Reichweite
    "freeze_balloons": (2, 10),    # R8/R15: Frost, wenn so viele Ballons IN REICHWEITE sind
    "overgrowth_mode": (0, 1),     # R9: 0 = auf Gruppe vor den Ballons, 1 = Sperre hinter/neben ihnen
    "overgrowth_group": (2, 4),    # R9: Wurzel auf eine Gruppe mit mind. so vielen Luft-Verteidigungen
    "overgrowth_margin": (0, 4),   # R9: ... wenn die Ballons so viele Felder vor ihrer Reichweite sind
    "haste_cluster": (3, 10),      # R11: Eile, wenn so viele Ballons zusammen in Gefahr sind
    "haste_gap": (2, 8),           # R11: ... frühestens so viele Sekunden nach dem letzten Eilzauber
    "wave2_balloons": (0, 8),      # R17: zweite Welle, wenn nur noch so wenige Ballons leben (0 = keine Welle)
    "wave2_squads": (2, 5),        # R17: so viele Squads in der zweiten Welle
    "mp_last": (2, 10),            # R18: Lakaienprinz-Fähigkeit, wenn nur noch so viele Verteidigungen leben
    "cleanup_balloons": (0, 6),    # R12: Aufräumen, wenn nur noch so wenige Ballons leben
}

OVERGROWTH_RADIUS = 4           # Felder, GESCHÄTZT (genauen Radius später aus game_database/spells lesen)
TOTEM_TARGETS = {"Air Defense", "Inferno Tower", "Firecracker Tower", "Super Wizard Tower", "Wizard Tower"}


def clock(point, middle):
    """Wo liegt ein Punkt von der Mitte aus, als Uhrzeit auf dem Bildschirm (wie im Spiel)? z. B. "7:30"."""
    dx, dy = point[0] - middle[0], point[1] - middle[1]
    hours = math.degrees(math.atan2(dx - dy, -(dx + dy))) % 360 / 30    # isometrische Ansicht wie viewer.js
    whole = int(hours) or 12
    return f"{whole}:{int((hours - int(hours)) * 60) // 15 * 15:02d}"


class LaloController:
    """Spielt einen Kampf nach Antons Regeln. Ein Objekt pro Kampf."""

    def __init__(self, params, battle, base, ids, plans, guardians):
        self.p, self.battle, self.base, self.ids = params, battle, base, ids
        self.plan = dict(plans[params["plan_rank"] % len(plans)], ids=ids,
                         quake_offset=params["quake_offset"], quake_spacing=params["quake_spacing"])
        openings = self.plan.get("openings") or []
        if openings:
            # Drehbuch: komplett gemessene Auftakt-Variante (Königin-Feld + Pfeil-Tick + Erdbeben-Ziel)
            variant = openings[params.get("opening_choice", 0) % len(openings)]
            self.plan.update(queen_cell=variant["queen_cell"], queen_fire_tick=variant["queen_fire_tick"],
                             queen_hits=variant["queen_hits"], quake_spot=variant["quake_spot"],
                             quake_options=None)
            self.plan.pop("queen_angle", None)
        arrows = [] if openings else (self.plan.get("queen_options") or [])
        if params.get("queen_choice", 0) > 0 and arrows:
            # v6c: Pfeil auf den Tick genau (vorab im Probe-Kampf gemessen, was er trifft)
            arrow = arrows[(params["queen_choice"] - 1) % len(arrows)]
            self.plan["queen_fire_tick"] = arrow["tick"]
            self.plan["queen_hits"] = arrow["hits"]
            self.plan.pop("queen_angle", None)
        options = self.plan.get("quake_options")
        if options:                   # v6: Erdbeben-Ziel auf der Linie wählt die Suche
            choice = options[params.get("quake_choice", 0) % len(options)]
            self.plan["quake_spot"] = choice["spot"]
        self.guardians = guardians
        # Hund: Lavahund oder Eishund, je nachdem, was in der Armee ist
        self.hound = next((name for name in ids if "Hound" in name), None)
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
        # Laufrichtung + Einstieg werden erst gewählt, wenn die Ecke frei ist (choose_side), weil
        # Anton die Seite danach aussucht, was die Helden schon zerstört haben. Bis dahin: Platzhalter.
        self.corner_cell = base.nearest_cell(self.landing)
        self.ring_sign = 1
        self.entry = self.corner_cell
        self.entry_angle = base.ring_angle(self.entry)
        self.ring_targets = []
        self.heroes_seen = set()      # gegnerische Helden, die schon aufgetaucht sind (R4)
        self.corner_free_tick = None  # R4: wann die Ecke zum ersten Mal frei war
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
        self.overgrown = set()        # R9: Gebäude, die der Wurzelzauber stillgelegt hat
        self.last_haste = -10_000     # R11: Tick des letzten Eilzaubers
        self.haste_spots = []         # R11: wo schon Eilzauber liegen (nie zweimal auf dieselbe Stelle)
        self.wave2_balloon_ids = set()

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

    def _is_heavy_splash(self, item):
        """Starker Flächenschaden gegen Ballons: Luft-Verteidigung mit Flächenradius oder Multi-Inferno."""
        profile = self.base.profiles.get(item["id"], {})
        return profile.get("air") and (profile.get("splash", 0) > 0 or self.base.is_multi_inferno(item))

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

    def _arc_threat(self, sign, state, width=120):
        """Wie viel Luft-Gefahr steht noch in einem Bogen von `width` Grad neben der Ecke, in Richtung sign?"""
        corner_angle = self.base.ring_angle(self.corner_cell)
        total = 0.0
        for item in self._alive_buildings(defenses_only=True):
            difference = math.degrees((self.base.ring_angle(center(item)) - corner_angle) * sign) % 360
            if 0 < difference <= width:
                total += self.base.air_threat(item)
        return total

    def choose_side(self, state):
        """Laufrichtung und Einstieg wählen, sobald die Ecke frei ist (Antons Vorgehen im Video):
        - Die Ballons sollen in die Richtung fliegen, in der weniger Luft-Verteidigung übrig ist
          (dort haben die Helden schon mehr weggeräumt, z. B. die Teslas sind auf der anderen Seite).
        - Sie kommen von der ANDEREN Seite der Ecke rein und fliegen durch die freie Ecke weiter
          (entry_side 0). entry_side 1 = alter Weg: Einstieg neben der Ecke in Laufrichtung."""
        p, base = self.p, self.base
        open_sign = 1 if self._arc_threat(1, state) <= self._arc_threat(-1, state) else -1
        self.ring_sign = open_sign if p["ring_flip"] == 0 else -open_sign
        angle = base.ring_angle(self.corner_cell)
        tangent = (-math.sin(angle) * self.ring_sign, math.cos(angle) * self.ring_sign)
        side = -1 if p["entry_side"] == 0 else 1
        self.entry = base.nearest_cell((self.corner_cell[0] + side * p["main_offset"] * tangent[0],
                                        self.corner_cell[1] + side * p["main_offset"] * tangent[1]))
        # die andere Flanke der Ecke (für den Hund, der quer fliegen soll)
        self.far_flank = base.nearest_cell((self.corner_cell[0] - side * p["main_offset"] * tangent[0],
                                            self.corner_cell[1] - side * p["main_offset"] * tangent[1]))
        self.entry_angle = base.ring_angle(self.entry)
        # R6: Ring-Gebäude = äußere Gebäude (nicht in der Ecke), nach Ring-Weg sortiert, im Abstand ring_spacing
        outer = sorted((item for item in base.buildings
                        if math.dist(center(item), base.center) >= 0.55 * base.radius
                        and math.dist(center(item), self.corner_anchor) > p["corner_radius"]
                        and self._alive(item, state)),
                       key=lambda item: self._progress(center(item)))
        self.ring_targets, last = [], 0.0
        for item in outer:
            progress = self._progress(center(item))
            if progress - last >= p["ring_spacing"] and progress < 330:
                self.ring_targets.append(item)
                last = progress
        ahead = (base.center[0] + base.radius * math.cos(self.entry_angle + self.ring_sign * math.radians(60)),
                 base.center[1] + base.radius * math.sin(self.entry_angle + self.ring_sign * math.radians(60)))
        self.log.append((self.battle.tick, f"Seite gewählt: Einstieg bei {clock(self.entry, base.center)} Uhr {self.entry}, "
                                           f"Ballons laufen Richtung {clock(ahead, base.center)} Uhr "
                                           f"({'offene Seite' if p['ring_flip'] == 0 else 'umgedreht'})"))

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

        # R10a (v6): Gift auf gegnerische Helden UND Clanburg-Truppen, die unsere Helden in der Ecke
        # stören (Anton: "ein Gift gegen die Rathaustruppen sowie die Helden"). Punkt = dort, wo die
        # meisten Gegner im Giftradius stehen; erst ab poison_min Gegnern.
        if "poison" not in done and not main and our_heroes:
            near = [enemy for enemy in enemies if not self._is_guardian(enemy)
                    and min(math.dist((enemy["x"], enemy["y"]), (hero["x"], hero["y"])) for hero in our_heroes) < 8]
            best_spot, best_count = None, 0
            for enemy in near:
                group = [other for other in near if math.dist((other["x"], other["y"]), (enemy["x"], enemy["y"])) <= POISON_RADIUS]
                if len(group) > best_count:
                    best_count = len(group)
                    best_spot = (sum(e["x"] for e in group) / len(group), sum(e["y"] for e in group) / len(group))
            if best_spot and best_count >= p["poison_min"]:
                heroes_hit = sum(1 for e in near if e["data_id"] in HERO_TYPES
                                 and math.dist((e["x"], e["y"]), best_spot) <= POISON_RADIUS)
                self._spell("Poison", best_spot, f"Gift auf {best_count} Gegner in der Ecke "
                                                 f"({heroes_hit} Helden, {best_count - heroes_hit} Truppen)")
                done.add("poison")

        # R4: Ecke frei? = keine Verteidigung UND kein gegnerischer Held mehr in der Ecke.
        # Erst DANN Seite wählen, Lavahund (allein zur Luftabwehr), danach die Hauptlinie.
        self.heroes_seen |= enemy_heroes(state, self.start_ids)
        if "hound" not in done and quakes_tick is not None and tick > quakes_tick:
            corner_left = [item for item in self.corner if self._alive(item, state)]
            hero_left = [enemy for enemy in enemies if enemy["data_id"] in HERO_TYPES
                         and math.dist((enemy["x"], enemy["y"]), self.corner_anchor) <= p["enemy_hero_radius"]]
            heroes_dead = not our_heroes
            waited_out = tick > quakes_tick + ticks(p["corner_max_wait"])
            if not corner_left and not hero_left and self.corner_free_tick is None:
                self.corner_free_tick = tick
                self.log.append((tick, f"Ecke frei, warte noch {p.get('extra_wait', 0)} s Puffer"))
            buffer_done = (self.corner_free_tick is not None
                           and tick >= self.corner_free_tick + ticks(p.get("extra_wait", 0)))
            if buffer_done or heroes_dead or waited_out:
                reason = ("Ecke frei" if not corner_left and not hero_left else "unsere Helden tot" if heroes_dead
                          else f"Höchstwartezeit, noch {len(corner_left)} Verteidigungen + "
                               f"{len(hero_left)} gegnerische Helden in der Ecke")
                done.add("hound")
                self.choose_side(state)
                # Rest-Verteidigungen der Ecke: je 1 Squad pro Gebäude, damit der Trichter ganz aufgeht
                leftovers = corner_left[:p["corner_squads"]]
                if leftovers and self.squads_left >= len(leftovers):
                    self._spread("squad", self.ids["Balloon Squad"], len(leftovers), leftovers)
                    self.squads_left -= len(leftovers)
                    self.log.append((tick, f"{len(leftovers)} Squad(s) auf Rest der Ecke: "
                                           f"{', '.join(item['name'] for item in leftovers)}"))
                # Lavahund: lebende Luftabwehren nach Abstand zum Einstieg.
                # hound_cross 0: absetzen nahe am Einstieg (höchstens 6 Felder weg).
                # hound_cross 1: von der anderen Flanke, damit er quer über die Basis fliegt und
                #                unterwegs Luftfallen auslöst (Anton: "einmal querfeldein").
                air_defenses = sorted((item for item in self._alive_buildings() if item["name"] == "Air Defense"),
                                      key=lambda item: math.dist(center(item), self.entry))
                if air_defenses and self.hound:
                    target = air_defenses[min(p["hound_target"], len(air_defenses) - 1)]
                    origin = self.far_flank if p["hound_cross"] else self.entry
                    near = [cell for cell in self.base.cells if math.dist(cell, origin) <= 6] or [origin]
                    cell = min(near, key=lambda cell: math.dist(cell, center(target)))
                    battle.deploy("troop", self.ids[self.hound], *cell)
                    self.log.append((tick, f"{self.hound} auf {target['name']} bei {cell} "
                                           f"({'quer von der anderen Flanke, ' if p['hound_cross'] else ''}{reason})"))
                else:
                    self.log.append((tick, f"Kein Hund/keine Luftabwehr ({reason})"))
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
            loss = (old[-1] - total) / maximum * 100 if old else 0
            # Wie viele Flächenschaden-Verteidigungen haben gerade Ballons in Reichweite?
            splash_on_balloons = [item for item in self._alive_buildings(defenses_only=True)
                                  if self._is_heavy_splash(item) and item["id"] not in self.overgrown
                                  and f"freeze-{item['id']}" not in done
                                  and any(math.dist((a["x"], a["y"]), center(item)) <= self._range(item) for a in balloons)]
            # v5: Der Beschützer (z. B. der Smasher, gerast, nachdem das Rathaus gefallen ist) zählt
            # wie eine Flächenschaden-Verteidigung, wenn er bei den Ballons ist (Anton: "sehr viel Schaden
            # durch den Smasher und den Feuerspucker" -> Wälzer).
            guardian_close = any(self._is_guardian(enemy) and any(
                math.dist((enemy["x"], enemy["y"]), (a["x"], a["y"])) <= 6 for a in balloons) for enemy in enemies)
            splash_count = len(splash_on_balloons) + (1 if guardian_close else 0)
            if "tome" not in done and loss >= p["tome_threshold"] and splash_count >= p["tome_splash"]:
                battle.ability("Grand Warden")
                done.add("tome")
                self.log.append((tick, f"Ewiger Wälzer ({loss:.0f} %/s Verlust, Flächenschaden von "
                                       f"{', '.join(item['name'] for item in splash_on_balloons)})"))

        # R9: Wurzelzauber (Overgrowth). Zwei Arten (Stellschraube overgrowth_mode):
        #   0 = auf eine Gruppe starker Luft-Verteidigungen VOR den Ballons, kurz bevor sie hinkommen:
        #       die Gruppe ist eine Weile aus dem Spiel, der Schaden kommt zeitlich verteilt.
        #   1 = als SPERRE (Antons Video): auf die Verteidigungen HINTER/NEBEN den Ballons (gegen die
        #       Laufrichtung). Unsichtbare Gebäude können sie nicht anvisieren -> sie können nur noch
        #       in Laufrichtung weiter. Nebenbei schießt dort nichts mehr auf sie.
        if middle and "overgrowth" not in done:
            dangerous = [item for item in self._alive_buildings(defenses_only=True)
                         if self.base.air_threat(item) > 0 and f"freeze-{item['id']}" not in done]
            if p["overgrowth_mode"] == 1:
                # "hinter" = Ring-Weg weiter als 270° (also gegen die Laufrichtung) oder nah an der Ecke
                dangerous = [item for item in dangerous if self._progress(center(item)) > 270]
            best = None
            for item in dangerous:
                group = [other for other in dangerous if math.dist(center(other), center(item)) <= OVERGROWTH_RADIUS]
                if len(group) < (p["overgrowth_group"] if p["overgrowth_mode"] == 0 else 1):
                    continue
                spot = (sum(center(g)[0] for g in group) / len(group), sum(center(g)[1] for g in group) / len(group))
                reach = max(self._range(g) for g in group)
                nearest = min(math.dist((a["x"], a["y"]), spot) for a in balloons)
                threat = sum(self.base.air_threat(g) for g in group)
                if nearest <= reach + p["overgrowth_margin"] and (best is None or threat > best[0]):
                    best = (threat, spot, group)
            if best:
                _, spot, group = best
                kind = "Sperre hinter den Ballons" if p["overgrowth_mode"] == 1 else "Gruppe vor den Ballons"
                self._spell("Overgrowth", spot, f"Wurzelzauber ({kind}) auf {', '.join(g['name'] for g in group)}")
                done.add("overgrowth")
                self.overgrown = {g["id"] for g in group}

        # R16: Wutturm (Zauberturm mit Wut) löst aus, sobald Ballons in seiner Reichweite sind. Dann
        # fliegt alles in den Wutturm-Bereich und die Verteidigungen dort machen mehr Schaden.
        # Anton: "dann direkt ein Totem für den Firecracker Tower sowie ein Freeze auf den Multi-Inferno".
        if balloons and "spell-tower" not in done:
            towers = [item for item in self._alive_buildings() if item["name"] == "Spell Tower"
                      and any(math.dist((a["x"], a["y"]), center(item)) <=
                              (self.base.profiles.get(item["id"], {}).get("range") or SPELL_TOWER_RANGE)
                              for a in balloons)]
            if towers:
                done.add("spell-tower")
                tower = center(towers[0])
                self.log.append((tick, "Zauberturm löst aus (Ballons in Reichweite)"))
                crackers = [item for item in self._alive_buildings() if item["name"] == "Firecracker Tower"
                            and math.dist(center(item), tower) <= 14 and f"totem-{item['id']}" not in done]
                if crackers and self.totems_cast < 2:
                    item = min(crackers, key=lambda item: math.dist(center(item), tower))
                    cx, cy = center(item)
                    dx, dy = unit_vector(middle[0] - cx, middle[1] - cy)
                    self._spell("Totem Spell", (cx + 2 * dx, cy + 2 * dy), f"Totem beim {item['name']} (Wutturm)")
                    done.add(f"totem-{item['id']}")
                    self.totems_cast += 1
                infernos = [item for item in self._alive_buildings() if self.base.is_multi_inferno(item)
                            and item["id"] not in self.overgrown and f"freeze-{item['id']}" not in done
                            and math.dist(center(item), tower) <= 14]
                if infernos and self.freezes_cast < 3:
                    item = min(infernos, key=lambda item: math.dist(center(item), middle))
                    self._spell("Freeze", center(item), "Frost auf Multi-Inferno (Wutturm)")
                    done.add(f"freeze-{item['id']}")
                    self.freezes_cast += 1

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
                if key in done or not self._alive(item, state) or item["id"] in self.overgrown:
                    continue                    # schon gefroren, zerstört oder gerade vom Wurzelzauber stillgelegt
                reach = self._range(item)
                close = sum(1 for actor in balloons if math.dist((actor["x"], actor["y"]), center(item)) <= reach)
                if close >= p["freeze_balloons"]:
                    self._spell("Freeze", center(item), f"Frost auf {item['name']} ({close} Ballons in Reichweite)")
                    done.add(key)
                    self.freezes_cast += 1
                    break

        # R10b: Gift auf Clanburg-Truppen nahe den Ballons (falls noch nicht für Helden benutzt)
        if balloons and "poison" not in done:
            troops = [enemy for enemy in enemies if enemy["data_id"] not in HERO_TYPES and not self._is_guardian(enemy)]
            near = [enemy for enemy in troops
                    if min(math.dist((enemy["x"], enemy["y"]), (b["x"], b["y"])) for b in balloons) < 5]
            if len(near) >= 3:
                spot = (sum(e["x"] for e in near) / len(near), sum(e["y"] for e in near) / len(near))
                self._spell("Poison", spot, "Gift auf Clanburg-Truppen")
                done.add("poison")

        # R11 (v5): Eilzauber nach EREIGNIS statt nach Ring-Weg. Anton: "wir fliegen in einen Luftfeger
        # rein, das heißt ein Eilzauber wäre angebracht, damit die Ballons nicht so lange zurückgehalten
        # werden"; später "einfach einen Eilzauber drauf, damit die Ballons schneller durchfliegen".
        # Wenn mind. haste_cluster Ballons nah beieinander in Reichweite eines Luftfegers oder starken
        # Flächenschadens sind -> Eile auf den Pulk, leicht in Richtung der Gefahr.
        if (balloons and self.hastes_cast < 4 and tick - self.last_haste >= ticks(p["haste_gap"])
                and tick > self.main_tick + ticks(1)):           # nicht schon beim Absetzen
            danger = [item for item in self._alive_buildings(defenses_only=True)
                      if item["id"] not in self.overgrown and f"freeze-{item['id']}" not in done
                      and (item["name"] == "Air Sweeper" or self._is_heavy_splash(item))]
            for item in danger:
                if f"haste-{item['id']}" in done:
                    continue                    # Anton: nie mehrmals für dieselbe Stelle
                inside = [a for a in balloons if math.dist((a["x"], a["y"]), center(item)) <= self._range(item)]
                if len(inside) < p["haste_cluster"]:
                    continue
                spot = (sum(a["x"] for a in inside) / len(inside), sum(a["y"] for a in inside) / len(inside))
                # Auf den Weg: 2 Felder von den Ballons in Richtung des Gebäudes, auf das sie zufliegen
                step = unit_vector(center(item)[0] - spot[0], center(item)[1] - spot[1])
                spot = (spot[0] + 2 * step[0], spot[1] + 2 * step[1])
                if any(math.dist(spot, old) < HASTE_MIN_DISTANCE for old in self.haste_spots):
                    continue                    # zu nah an einem früheren Eilzauber -> verschwendet
                self.hastes_cast += 1
                self.last_haste = tick
                self.haste_spots.append(spot)
                done.add(f"haste-{item['id']}")
                self._spell("Haste", spot, f"Eilzauber {self.hastes_cast} ({len(inside)} Ballons bei {item['name']})")
                break

        # R17: Zweite Welle. Anton: Die erste Welle ist gestorben, hat aber ihre Seite freigeräumt ->
        # "von rechts einfach die nächste Ladung" auf die nächsten Gebäude, mit Eile dazu (R11).
        if (p["wave2_balloons"] > 0 and "wave2" not in done and self.main_tick is not None
                and tick > self.main_tick + ticks(8) and len(balloons) <= p["wave2_balloons"]
                and self.squads_left >= 2):
            count = min(p["wave2_squads"], self.squads_left)
            targets = sorted(self._alive_buildings(defenses_only=True),
                             key=lambda item: math.dist(center(item), self.entry))[:count]
            if targets:
                cells = self._spread("squad", self.ids["Balloon Squad"], count, targets, anchor=self.entry, radius=10)
                self.squads_left -= count
                done.add("wave2")
                self.log.append((tick, f"Zweite Welle: {count} Squads auf "
                                       f"{', '.join(item['name'] for item in targets)}, Felder {cells}"))

        # R18: Lakaienprinz-Fähigkeit aufheben bis zum Schluss (Anton: "bis zum letzten Areal").
        if "mp" not in done and balloons and any(a["data_id"] == 28_000_006 for a in ours):
            if len(self._alive_buildings(defenses_only=True)) <= p["mp_last"]:
                battle.ability("Minion Prince")
                done.add("mp")
                self.log.append((tick, "Lakaienprinz-Fähigkeit (Schluss-Phase)"))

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


def _simple(name):
    """Name zum Vergleichen: klein, ohne Leerzeichen/Bindestriche ("Greedy Raven" = "greedyraven")."""
    return "".join(char for char in str(name).lower() if char.isalnum())


def _find(rows, name, group):
    """Zeile im Engine-Katalog per Name finden (genau oder als Teilwort). Sonst Fehler mit allen Namen."""
    exact = [row for row in rows if _simple(row["name"]) == _simple(name)]
    similar = [row for row in rows if _simple(name) in _simple(row["name"])]
    found = exact or similar
    if len(found) != 1:
        raise SystemExit(f"'{name}' in Gruppe {group} nicht eindeutig gefunden. "
                         f"Möglich: {sorted(row['name'] for row in rows)}")
    return found[0]


def _check_level(row, level):
    if row.get("levels") and level not in row["levels"]:
        raise SystemExit(f"{row['name']}: Level {level} gibt es nicht (möglich: {row['levels']})")
    return level


def apply_levels(army, edits, catalogue):
    """Deine Armee-Änderungen eintragen (Datei für --levels). Zwei Formen:
      - einfach: {"Name": Level, ...}, z. B. {"Dragon Duke": 25}
      - ausführlich: {"levels": {...},
                      "replace": {"Lava Hound": "Ice Hound"},          (Truppe austauschen)
                      "pets": {"Dragon Duke": ["Phoenix", 10], ...}}   (Held -> [Pet, Level])
    Namen = englische Namen aus dem Engine-Katalog. Unbekannte Namen -> Fehler mit Liste."""
    army = json.loads(json.dumps(army))
    if "levels" not in edits and "replace" not in edits and "pets" not in edits:
        edits = {"levels": edits}
    levels = edits.get("levels", {})
    groups = catalogue["groups"]
    # 1. Truppen austauschen (z. B. Lavahund -> Eishund). Anzahl bleibt, Level = höchstes, falls nicht angegeben.
    for old, new in edits.get("replace", {}).items():
        for group in ("units", "squads", "spells", "sieges"):
            rows = {row["id"]: row for row in groups.get(group, [])}
            for entry in army.get(group, []):
                if _simple(rows.get(entry["id"], {}).get("name")) == _simple(old):
                    row = _find(groups[group], new, group)
                    entry["id"], entry["level"] = row["id"], max(row.get("levels") or [entry["level"]])
                    print(f"  {old} -> {row['name']}")
    # 2. Level setzen
    used = set()
    for group in ("units", "squads", "spells", "sieges", "heroes"):
        rows = {row["id"]: row for row in groups.get(group, [])}
        for entry in army.get(group, []):
            row = rows.get(entry["id"], {"name": entry["id"]})
            for name, level in levels.items():
                if _simple(name) == _simple(row["name"]):
                    entry["level"] = _check_level(row, level)
                    used.add(name)
    unknown = set(levels) - used
    if unknown:
        raise SystemExit(f"Diese Namen stehen nicht in der Armee: {sorted(unknown)}")
    # 3. Pets an die Helden hängen (die Engine kann Pets: attack_plan.py setzt sie in den Avatar)
    heroes = {row["id"]: row for row in groups.get("heroes", [])}
    for hero_name, (pet_name, pet_level) in edits.get("pets", {}).items():
        hero = next((entry for entry in army.get("heroes", [])
                     if _simple(heroes.get(entry["id"], {"name": entry["id"]})["name"]) == _simple(hero_name)), None)
        if hero is None:
            raise SystemExit(f"Held '{hero_name}' ist nicht in der Armee")
        pet = _find(groups.get("pets", []), pet_name, "pets")
        hero["pet"] = {"id": pet["id"], "level": _check_level(pet, pet_level)}
        print(f"  {hero_name}: Pet {pet['name']} Level {pet_level}")
    return army


def build_playbook(playbook, engine, setup, base, ids, workers):
    """Antons Drehbuch -> Auftakt-Linien mit komplett gemessenen Varianten + Stellschrauben um seine Werte.

    playbook["opening"]: duke_clock (Uhrzeit), duke_clock_neighbors (z. B. [-0.5, 0.5]: Nachbar-Linien),
                         queen ("corner" = ganz in der Ecke, wo er landet), quake_targets (Gebäude-Namen)
    playbook["params"]:  {Name: [Wert, erlaubte Abweichung]} -> Feinsuche nur in diesem Bereich.
    Gibt (plans, center, ranges) zurück. plans[0] ist die Linie aus dem Drehbuch."""
    opening = playbook["opening"]
    clocks = [opening["duke_clock"]] + [opening["duke_clock"] + step for step in opening.get("duke_clock_neighbors", [])]
    plans = []
    for number, hours in enumerate(clocks):
        direction = clock_direction(hours)
        label = "Drehbuch" if number == 0 else "Nachbar-Linie"
        plan = line_plan(base, direction, label=f"{label}: Drachenfürst von {hours:g} Uhr")
        corner = base_corner_cell(base, (-direction[0], -direction[1])) if opening.get("queen") == "corner" else None
        cells = queen_cells_around(base, plan["queen_cell"], extra=[corner] if corner else [])
        started = time.perf_counter()
        best, everything = measure_opening(engine, setup, base, ids, plan, cells,
                                           quake_names=opening.get("quake_targets", []), workers=workers,
                                           must_cells=[corner] if corner else [])
        # Variante 0 = genau das Drehbuch: Königin in der Ecke + Erdbeben auf das Wunsch-Ziel (beste davon)
        wished = [variant for variant in everything
                  if (corner is None or tuple(variant["queen_cell"]) == tuple(corner))
                  and (not opening.get("quake_targets") or variant["quake_name"] in opening["quake_targets"])]
        if number == 0 and not wished:
            print("  ACHTUNG: Die Drehbuch-Variante (Königin in der Ecke + Wunsch-Erdbeben) konnte nicht gemessen werden")
        variants = ([wished[0]] if wished else []) + [variant for variant in best if not wished or variant is not wished[0]]
        plan["openings"] = variants[:4]
        plans.append(plan)
        print(f"  {plan['label']}: Auftakt gemessen in {time.perf_counter() - started:.0f} s "
              f"({len(everything)} Proben mit Erdbeben)")
        for index, variant in enumerate(plan["openings"]):
            tag = "Drehbuch" if index == 0 and wished else f"Variante {index}"
            print(f"      {tag} (opening_choice {index}): {describe_opening(variant)}")
    center = {name: (low + high) // 2 for name, (low, high) in PARAMETER_RANGES.items()}
    # Was das Drehbuch nicht nennt, bleibt fest in der Mitte (keine Zufallswerte im großen Bereich mehr)
    ranges = {name: (value, value) for name, value in center.items()}
    for name, (value, deviation) in playbook.get("params", {}).items():
        if name not in PARAMETER_RANGES:
            raise SystemExit(f"Drehbuch: Stellschraube '{name}' gibt es nicht. Möglich: {sorted(PARAMETER_RANGES)}")
        low, high = PARAMETER_RANGES[name]
        center[name] = min(high, max(low, value))
        ranges[name] = (max(low, value - deviation), min(high, value + deviation))
    center.update(plan_rank=0, opening_choice=0)
    ranges.update(plan_rank=(0, len(plans) - 1), opening_choice=(0, 3))
    return plans, center, ranges


def base_fingerprint(scene):
    """Kurze Kennung einer Basis (gleiche Gebäude + Positionen + Level = gleiche Kennung)."""
    rows = sorted((item["name"], item["x"], item["y"], item.get("level")) for item in scene["objects"])
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def save_base_snapshot(folder, scene, fingerprint):
    """Die Basis einmal speichern, damit der Datensatz später ohne Layout-Datei lesbar ist."""
    folder.mkdir(exist_ok=True)
    path = folder / f"{fingerprint}.json"
    if not path.exists():
        objects = [{key: item.get(key) for key in ("id", "name", "kind", "x", "y", "width", "height", "level")}
                   | {"defense": (item.get("defense") or {}).get("initial")} for item in scene["objects"]]
        path.write_text(json.dumps({"fingerprint": fingerprint, "objects": objects}), encoding="utf-8")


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
    parser.add_argument("--out", type=Path, default=REPO / "results/lalo_live")
    parser.add_argument("--params", help="keine Suche: nur diese Stellschrauben spielen (JSON-Text)")
    parser.add_argument("--replan", action="store_true", help="Auftakt-Linien neu spielen statt line_plans*.json zu laden")
    parser.add_argument("--playbook", type=Path,
                        help="Drehbuch (z. B. drehbuch_anton.json): Antons Plan als Start, Feinsuche drumherum")
    parser.add_argument("--lines", type=int, default=24, help="so viele Linien rundherum (Winkel) ausprobieren")
    parser.add_argument("--duke-clock", type=float, nargs="*", default=[],
                        help="Linie(n) fest dazunehmen: Drachenfürst-Start als Uhrzeit auf dem Bildschirm, z. B. 12")
    parser.add_argument("--layout", type=Path, default=LAYOUT,
                        help="Basis: Beispiel der Engine oder ein Layout aus dem Village-Editor (z. B. *_max.json)")
    parser.add_argument("--modifier", default="none",
                        choices=["none", "hard_mode", "legend_one", "legend_two", "legend_three"],
                        help="Kampf schwerer machen (Legendenliga-Modifier der Engine), z. B. legend_two")
    parser.add_argument("--army", type=Path, default=ARMY, help="Armee-Datei (Standard: lalo_army.json)")
    parser.add_argument("--levels", type=Path,
                        help="eigene Level, z. B. anton_levels.json ({\"Dragon Duke\": 25, ...}); sonst Max-Level")
    parser.add_argument("--defense", type=Path,
                        help="Verteidigungs-Einstellungen aus dem Playground (defense_profiles.json von "
                             "export_defense.js): Inferno Single/Multi, Beschützer, Helden-Banner")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    layout = json.loads(args.layout.read_bytes())
    army = json.loads(args.army.read_bytes())
    with Engine(workers=args.workers) as engine:
        if args.levels:
            army = apply_levels(army, json.loads(args.levels.read_bytes()), engine.library.catalogue())
            print(f"Eigene Level aus {args.levels.name} eingetragen")
        modifier = None if args.modifier == "none" else args.modifier
        profiles = json.loads(args.defense.read_bytes()) if args.defense else None
        setup = engine.prepare(layout, army, th=19, mode="max", modifier=modifier, defense_profiles=profiles)
        # Zum Prüfen: so sieht die Simulation Infernos, Beschützer und Helden-Banner
        print("Verteidigung" + (" (aus " + args.defense.name + "):" if args.defense else
                                " (NICHT eingestellt, von der Engine gewürfelt):"))
        for line in describe_defenses(setup["scene"]):
            print("  " + line)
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

        # Datensammlung für die Lern-Phase: jeder Kampf eine Zeile in dataset.jsonl
        fingerprint = base_fingerprint(setup["scene"])
        save_base_snapshot(args.out / "dataset_bases", setup["scene"], fingerprint)
        dataset = open(args.out / "dataset.jsonl", "a", encoding="utf-8")
        context = {"base": fingerprint, "layout": args.layout.name, "modifier": modifier,
                   "defense": args.defense.name if args.defense else None,
                   "levels": args.levels.name if args.levels else None, "version": 6}

        def record(phase, params, plan, result, log):
            dataset.write(json.dumps({**context, "time": time.time(), "phase": phase, "params": params,
                                      "plan": {key: plan.get(key) for key in
                                               ("label", "duke_cell", "queen_cell", "queen_angle", "quake_options",
                                                "queen_options", "openings")},
                                      "result": result, "score": score(result), "log": log},
                                     ensure_ascii=False) + "\n")

        # --- 1. Auftakt wählen: jede Linie als GANZER Kampf (v6, Antons Vorschlag) ---
        # Pro Winkel eine Linie (Drachenfürst über die Mitte, Königin auf der Landeseite, 3 Erdbeben
        # auf der Linie). Jede wird mit denselben mittleren Stellschrauben komplett gespielt.
        # Gewinner = meiste Sterne/Prozent. Die besten 3 Linien gehen in die Parametersuche.
        # Gespeichert pro Basis/Modifier/Verteidigung/Level (neu rechnen mit --replan).
        base_name = "" if args.layout == LAYOUT else f"_{args.layout.stem}"
        for extra in (args.defense, args.levels):
            if extra:
                base_name += f"_{extra.stem}"
        clocks = "".join(f"_{hours:g}h" for hours in args.duke_clock)
        plan_file = args.out / f"line_plans_v3{base_name}{'_' + modifier if modifier else ''}{clocks}.json"
        default = {name: (low + high) // 2 for name, (low, high) in PARAMETER_RANGES.items()}
        default["quake_choice"] = 0   # im Auftakt-Vergleich: wertvollstes Erdbeben-Ziel jeder Linie
        playbook_center = None
        if args.playbook:
            # Plan A: Antons Drehbuch als Startpunkt, Feinsuche nur in kleinen Schritten drumherum
            print(f"Drehbuch {args.playbook.name}: Auftakt komplett messen ...")
            plans, playbook_center, narrow = build_playbook(json.loads(args.playbook.read_bytes()), engine, setup,
                                                            base, ids, args.workers)
            PARAMETER_RANGES.update(narrow)
        elif plan_file.exists() and not args.replan:
            plans = json.loads(plan_file.read_text(encoding="utf-8"))
            print(f"Auftakt-Linien geladen aus {plan_file} (neu rechnen mit --replan)")
        else:
            candidates = line_plans(base, sectors=args.lines, extra_clocks=args.duke_clock)
            print(f"Auftakt: {len(candidates)} Linien, jede als ganzer Kampf ...")
            started = time.perf_counter()

            def try_line(index):
                params = dict(default, plan_rank=index)
                result, log = play(engine, setup, base, ids, candidates, guardians, params)
                return index, params, result, log

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for index, params, result, log in pool.map(try_line, range(len(candidates))):
                    candidates[index]["opening_result"] = {key: result[key] for key in ("stars", "destruction", "tick")}
                    candidates[index]["opening_score"] = score(result)
                    record("auftakt", params, candidates[index], result, log)
            # Vorgaben (z. B. Antons 12 Uhr) bleiben immer dabei, dazu die besten Linien
            ranked = sorted(candidates, key=lambda plan: plan["opening_score"], reverse=True)
            forced = [plan for plan in candidates if plan["label"].startswith("Vorgabe")]
            plans = (forced + [plan for plan in ranked if plan not in forced])[:max(3, len(forced) + 2)]
            plan_file.write_text(json.dumps(plans, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Auftakt: {len(candidates)} Kämpfe in {time.perf_counter() - started:.0f} s. Alle Linien:")
            for plan in ranked:
                print(f"    {describe_line(plan)}")
            # Pfeil-Zeitpunkte für die ausgewählten Linien vorab ausprobieren (Probe-Kämpfe, nur Helden)
            started = time.perf_counter()
            for plan in plans:
                plan["queen_options"] = queen_options(engine, setup, base, ids, plan, workers=args.workers)
            print(f"Pfeil-Zeitpunkte ausprobiert in {time.perf_counter() - started:.0f} s")
            plan_file.write_text(json.dumps(plans, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Linien für die Suche (plan_rank 0, 1, 2 ...):")
        for rank, plan in enumerate([] if playbook_center else plans):
            print(f"  Plan {rank}: {describe_line(plan)}")
            for number, arrow in enumerate(plan.get("queen_options", []), 1):
                print(f"      Pfeil {number} (queen_choice {number}): Tick {arrow['tick']} = {arrow['tick'] / 62.5:.2f} s"
                      f" -> trifft zusätzlich {', '.join(arrow['hits']) or '-'} (Wert {arrow['value']})")
        if not playbook_center:
            PARAMETER_RANGES["plan_rank"] = (0, len(plans) - 1)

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
                    record(phase, params, plans[params["plan_rank"] % len(plans)], result, log)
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
        elif playbook_center:
            # PRÜFSTEIN: genau das Drehbuch. Zeigt, ob der Simulator Antons echten Angriff nachspielt.
            run_batch([dict(playbook_center)], "drehbuch")
            check = history[-1][2]
            print(f"\n  PRÜFSTEIN (dein Drehbuch, unverändert): {check['stars']} Sterne, {check['destruction']} %\n")
            run_batch([random_params() for _ in range(args.random)], "fein")
        else:
            run_batch([random_params() for _ in range(args.random)], "zufall")
        done = 0
        while done < args.improve:
            batch = [mutate(best[0]) for _ in range(min(args.workers, args.improve - done))]
            run_batch(batch, "verbessern")
            done += len(batch)
        elapsed = time.perf_counter() - started
        dataset.close()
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
    print(f"Trainingsdaten: {len(history)} Kämpfe angehängt an {args.out / 'dataset.jsonl'}")


if __name__ == "__main__":
    main()
