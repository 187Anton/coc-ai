#!/usr/bin/env python3
# lalo_env.py - Die Trainingsumgebung: ein Kampf als "Spiel", das eine KI Zug für Zug spielen kann.
#
# WAS IST EINE UMGEBUNG? Beim Lernen läuft immer derselbe Kreislauf:
#     1. Die KI bekommt eine BEOBACHTUNG (was ist gerade auf dem Feld los?)
#     2. Sie wählt eine AKTION (welche Karte, auf welches Feld, oder warten)
#     3. Die Engine rechnet ein Stück weiter
#     4. Die KI bekommt eine BELOHNUNG (wie viel hat das gebracht?) und die nächste Beobachtung
# Diese Datei baut genau diesen Kreislauf um engine_live.py. Sie enthält KEINE Taktik.
# Die Funktionen heißen wie in der verbreiteten Bibliothek "Gymnasium" (reset, step), damit
# fertige Lernverfahren später ohne Umbau passen.
#
# EREIGNISSE STATT SEKUNDEN: Die KI wählt nie "bei Sekunde 38". Sie sieht alle 0,1 bis 1 s den
# aktuellen Zustand und entscheidet neu. So kann sie lernen: "Wutturm löst aus -> Frost".
#
# FAIR SPIELEN: Fallen und versteckte Teslas sieht man im echten Spiel vor dem Angriff nicht.
# Deshalb zeigt die Umgebung sie der KI auch nicht. Sonst lernt sie etwas, das ihr bei einer
# fremden Basis (nur Screenshot) nichts nützt.

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]           # Hauptordner coc-ai
sys.path.insert(0, str(REPO / "attack"))             # dort liegen engine_live.py und base_map.py

from base_map import BUILDING_ID_OFFSET, BaseMap, center   # noqa: E402
from engine_live import ticks                              # noqa: E402

MAP_SIZE = 50                     # Engine-Felder 0..49
CELLS = MAP_SIZE * MAP_SIZE       # 2500 Felder, durchnummeriert: Feld = y * 50 + x

# --- Zeit pro Aktion (1 Tick = 16 ms) ---
PLACE_TICKS = 6                   # eine Karte setzen dauert rund 0,1 s (so schnell hat Anton im Video getippt)
WAIT_TICKS = (16, 64)             # kurz warten (0,26 s) oder lang warten (1,02 s)

# --- Belohnung ---
STAR_REWARD = 0.5                 # pro Stern. Dazu kommt 0,01 pro Prozent. Ein 3-Sterne-Angriff = 2,5

SPELL_MEMORY = ticks(15)          # so lange bleibt ein gesetzter Zauber in der Beobachtung sichtbar (verblasst)
TESLA_REVEAL_TILES = 7            # GESCHÄTZT: ab diesem Abstand taucht ein versteckter Tesla auf
# STOPPUHR seit der letzten eigenen Aktion (in Sekunden). Damit kann das Netz Abstände wie "Pfeil 0,5 s
# nach der Königin" lernen. Eine einzige Zahl wäre zu grob: 0,5 s sind nur 0,3 % der Kampfzeit, das
# übersieht ein Netz. Deshalb gibt es viele Marken, und jede leuchtet auf, wenn die Uhr dort steht.
# Zwischen zwei Marken leuchten beide anteilig.
CLOCK_MARKS = np.array([*np.arange(0, 3, 0.25), 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 23, 26, 30], dtype=np.float32)
IDLE_TICKS = ticks(5)             # alles verloren und nichts mehr zu setzen: nach 5 s abbrechen (spart Rechenzeit)

# Gruppe im Engine-Katalog je Kartenart (nur für lesbare Namen)
GROUP_OF_KIND = {"troop": "units", "squad": "squads", "spell": "spells", "siege": "sieges"}
TROOP_KINDS = ("troop", "squad", "siege", "hero")    # Karten, die Truppen aufs Feld bringen


def flying_types(library):
    """Datentypen aller fliegenden Einheiten, direkt aus den Spieldaten (Spalte IsFlying).

    Truppen haben ihre Nummer in der Datei stehen. Helden kennt der Engine-Katalog (nativeId).
    Tiere zählt die Engine ab 73000000 in der Reihenfolge der Originaltabelle."""
    from engine_live import DATABASE                       # Ordner game_database der Engine
    flying = set()
    for group in ("troops", "heroes", "pets"):
        tables = [json.loads(path.read_bytes()) for path in (DATABASE / group).glob("*.json")
                  if not path.name.startswith("_")]
        tables.sort(key=lambda table: table["identity"]["record_start_csv_row"])
        for number, table in enumerate(tables):
            if str(table["rows"][0]["raw_fields"].get("IsFlying")).upper() != "TRUE":
                continue
            identity = table["identity"]
            if group == "pets":
                flying.add(73_000_000 + number)
            elif group == "heroes":
                if identity["name"] in library.groups["heroes"]:
                    flying.add(library.groups["heroes"][identity["name"]].get("nativeId"))
            else:
                flying.add(identity["global_id"])
    if 4_000_005 not in flying:                            # der Ballon MUSS dabei sein, sonst stimmt etwas nicht
        raise RuntimeError(f"Fliegende Einheiten nicht gefunden in {DATABASE}")
    return flying


def clock(seconds):
    """Zeit -> Leuchtstärke jeder Marke (0 bis 1). Beispiel: 0,3 s -> Marke 0,25 zu 80 % und Marke 0,5 zu 20 %."""
    seconds = min(seconds, CLOCK_MARKS[-1])
    return [np.interp(seconds, CLOCK_MARKS, row) for row in np.eye(len(CLOCK_MARKS))]


class LaloEnv:
    """Ein Kampf nach dem anderen auf EINER Basis mit EINER Armee.

    Aktion = (Karte, Feld). Karte ist eine Nummer in self.cards, Feld ist y * 50 + x.
    Bei Warten und Heldenfähigkeiten wird das Feld ignoriert.

        env = LaloEnv(engine, setup)
        observation = env.reset()
        while not env.done:
            card_mask = env.card_mask()              # welche Karten gehen gerade?
            cell_mask = env.cell_mask(card)          # welche Felder gehen für diese Karte?
            observation, reward, done, info = env.step((card, cell))
        env.close()
    """

    def __init__(self, engine, setup):
        self.engine, self.setup = engine, setup
        self.battle = None
        self.done = True
        self.flying = flying_types(engine.library)
        self._build_cards()
        self._build_static_maps()

    # ------------------------------------------------------------------
    # Vorbereitung (einmal pro Basis)
    # ------------------------------------------------------------------
    def _build_cards(self):
        """Kartenliste: 2x Warten, dann alles aus der Armee, dann die Heldenfähigkeiten."""
        names = {}
        catalogue = self.engine.library.catalogue()
        for kind, group in GROUP_OF_KIND.items():
            for row in catalogue["groups"][group]:
                names[kind, row["id"]] = row["name"]
        self.cards = [{"kind": "wait", "source": wait, "name": f"warten {wait * 16} ms", "count": 1}
                      for wait in WAIT_TICKS]
        army = self.setup["army"]
        for kind, group in (("hero", "heroes"), ("squad", "squads"), ("troop", "units"),
                            ("siege", "sieges"), ("spell", "spells")):
            for row in army[group]:
                self.cards.append({"kind": kind, "source": row["id"], "name": names.get((kind, row["id"]), str(row["id"])),
                                   "count": 1 if kind in ("hero", "siege") else row["count"]})
        self.heroes = [row["id"] for row in army["heroes"]]
        for hero in self.heroes:
            self.cards.append({"kind": "hero_ability", "source": hero, "name": f"Fähigkeit {hero}", "count": 1})
        self.card_index = {(card["kind"], card["source"]): number for number, card in enumerate(self.cards)}
        self.spell_cards = [card["source"] for card in self.cards if card["kind"] == "spell"]

    def _build_static_maps(self):
        """Alles, was sich im Kampf nicht ändert, einmal als Zahlenfelder (50 x 50) vorbereiten."""
        scene = self.setup["scene"]
        base = BaseMap(scene)
        self.buildings = base.buildings
        self.native_ids = [BUILDING_ID_OFFSET + item["id"] for item in self.buildings]
        self.is_tesla = np.array([item["name"] == "Hidden Tesla" for item in self.buildings])
        self.centers = np.array([center(item) for item in self.buildings], dtype=np.float32)
        count = len(self.buildings)
        self.footprint = np.zeros((count, MAP_SIZE, MAP_SIZE), dtype=np.float32)     # wo steht Gebäude i?
        self.air_cover = np.zeros_like(self.footprint)       # welche Felder trifft es in der Luft (mit welcher Stärke)?
        self.ground_cover = np.zeros_like(self.footprint)    # dasselbe für Bodentruppen
        self.value = np.array([base.value(item) for item in self.buildings], dtype=np.float32) / 10
        rows, columns = np.mgrid[0:MAP_SIZE, 0:MAP_SIZE] + 0.5       # Mittelpunkte aller Felder
        for number, item in enumerate(self.buildings):
            x, y = int(item["x"]), int(item["y"])
            self.footprint[number, y:y + int(item["height"] or 1), x:x + int(item["width"] or 1)] = 1
            profile = base.profiles.get(item["id"], {})
            if profile.get("dps", 0) <= 0:
                continue
            distance = np.hypot(columns - self.centers[number, 0], rows - self.centers[number, 1])
            reach = (distance <= profile.get("range", 0)) & (distance >= profile.get("min", 0))
            if profile.get("air"):
                self.air_cover[number][reach] = base.air_threat(item) / 1000
            if profile.get("ground"):
                self.ground_cover[number][reach] = profile["dps"] * (1 + 2 * profile.get("splash", 0)) / 1000
        self.walls = np.zeros((MAP_SIZE, MAP_SIZE), dtype=np.float32)
        for item in scene["objects"]:
            if item["kind"] == "wall":
                self.walls[int(item["y"]), int(item["x"])] = 1
        # Wo darf man Truppen absetzen? (dieselbe Regel wie in engine_live.Battle.can_deploy)
        from engine_live import deployable
        self.deploy_cells = np.array([deployable(scene, x + 0.5, y + 0.5)
                                      for y in range(MAP_SIZE) for x in range(MAP_SIZE)])
        # Namen der Karten-Ebenen in derselben Reihenfolge wie in _observe
        self.channels = ["Gebäude (Leben)", "Wert für Lalo", "Schaden gegen Luft", "Schaden gegen Boden", "Mauern",
                         "Absetzbar", "eigene Luft", "eigener Boden", "Gegner",
                         *[f"Zauber {self.cards[self.card_index['spell', source]]['name']}" for source in self.spell_cards]]

    # ------------------------------------------------------------------
    # Der Kreislauf: reset -> step -> step -> ... -> done
    # ------------------------------------------------------------------
    def reset(self):
        """Neuen Kampf starten. Gibt die erste Beobachtung zurück."""
        self.close()
        self.battle = self.engine.battle(self.setup)
        self.battle.capture_projectiles = getattr(self, "capture_visible_combat", False)
        try:
            self.battle.__enter__()
            # Beim Start liefert die Engine nur einen Teil der Daten, deshalb Tick 0 noch einmal voll ansehen
            self.battle.step_to(0)
        except BaseException:
            self.battle = None
            raise
        self.done = False
        self.actions = []                 # alle Aktionen: daraus lässt sich der Kampf exakt wiederholen
        self.spell_log = []               # (Tick, Zauber, x, y) für die Zauber-Ebenen
        self.last_deploy = 0
        self.last_action = (0, None)      # (Tick, Karte) der letzten Aktion, die kein Warten war
        self.rejected = []
        self.max_hp = {}                  # höchstes gesehenes Leben je Held
        self.seen_tesla = np.zeros(len(self.buildings), dtype=bool)
        return self._observe()

    def step(self, action, *, skipped_placement=False):
        """Eine Aktion ausführen. Im Offline-Transfer bei ungültiger Platzierung exakt
        PLACE_TICKS warten, ohne die übrigen Befehle zeitlich zu verschieben.
        """
        if self.done:
            raise RuntimeError("Der Kampf ist vorbei, zuerst reset() aufrufen")
        card_number, cell = int(action[0]), int(action[1])
        if not self.card_mask()[card_number] or not self.cell_mask(card_number)[cell]:
            raise ValueError(f"Unerlaubte Aktion: {self.cards[card_number]['name']} auf Feld {cell % 50, cell // 50}")
        card, before = self.cards[card_number], self.battle.state
        if skipped_placement and card_number != 0:
            raise ValueError("skipped_placement requires the short-wait card")
        if card["kind"] == "wait":
            duration = PLACE_TICKS if skipped_placement else card["source"]
        else:
            duration = PLACE_TICKS
            if card["kind"] == "hero_ability":
                self.battle.ability(card["source"])
            else:
                x, y = cell % MAP_SIZE, cell // MAP_SIZE
                self.battle.deploy(card["kind"], card["source"], x, y)
                if card["kind"] == "spell":
                    self.spell_log.append((self.battle.tick, card["source"], x, y))
                else:
                    self.last_deploy = self.battle.tick
        self.actions.append((card_number, cell))
        if card["kind"] != "wait":
            self.last_action = (self.battle.tick, card_number)
        state = self.battle.step_to(self.battle.tick + duration)
        if state["rejected"] and card["kind"] != "hero":
            # Bei Helden prüft die Engine nur, ob er sofort genau auf dem Feld steht. Das gab am 22.12.
            # Fehlalarme beim Großen Wächter, deshalb zählen Helden hier nicht.
            self.rejected.append(card["name"])
        # Privileged full-horizon evaluation can disable the heuristic
        # early stop. Active effects may still change the native score
        # after the final attacker disappears.
        self.done = self.battle.finished() or (not getattr(self, "full_horizon", False)
                                               and self._nothing_left())
        reward = (state["destruction"] - before["destruction"]) / 100 + STAR_REWARD * (state["stars"] - before["stars"])
        info = {"tick": self.battle.tick, "stars": state["stars"], "destruction": state["destruction"]}
        return self._observe(), reward, self.done, info

    def close(self):
        """Kampf beenden und den Engine-Worker freigeben."""
        if self.battle is not None:
            battle, self.battle = self.battle, None
            battle.__exit__(None, None, None)

    def _nothing_left(self):
        """Keine Truppen mehr auf dem Feld und keine Truppen-Karte mehr übrig: Es kann nichts mehr passieren."""
        if self.battle.tick - self.last_deploy < IDLE_TICKS:
            return False
        remaining = self.battle.orders.remaining
        if any(remaining[card["kind"], card["source"]] for card in self.cards if card["kind"] in TROOP_KINDS):
            return False
        return not any(actor["team"] == 0 and actor["hp"] > 0 for actor in self.battle.state["actors"])

    # ------------------------------------------------------------------
    # Masken: Was ist gerade erlaubt? (So muss die KI Regeln nicht erst mühsam lernen.)
    # ------------------------------------------------------------------
    def card_mask(self):
        """Pro Karte True/False: Kann man sie jetzt benutzen?"""
        remaining = self.battle.orders.remaining
        alive = {actor["data_id"] for actor in self.battle.state["actors"] if actor["team"] == 0 and actor["hp"] > 0}
        mask = np.zeros(len(self.cards), dtype=bool)
        for number, card in enumerate(self.cards):
            if card["kind"] == "wait":
                mask[number] = True
            elif card["kind"] == "hero_ability":           # Fähigkeit nur, solange der Held lebt
                mask[number] = (remaining["hero_ability", card["source"]] > 0
                                and self._hero_type(card["source"]) in alive)
            else:
                mask[number] = remaining[card["kind"], card["source"]] > 0
        return mask

    def cell_mask(self, card_number):
        """Pro Feld True/False. Zauber dürfen überall hin, Truppen nur außerhalb der roten Zone."""
        if self.cards[card_number]["kind"] in TROOP_KINDS:
            return self.deploy_cells
        return np.ones(CELLS, dtype=bool)

    def _hero_type(self, hero):
        """Name eines Helden -> Datentyp in der Engine."""
        return self.engine.library.groups["heroes"][hero].get("nativeId", hero)

    # ------------------------------------------------------------------
    # Beobachtung: Was sieht die KI?
    # ------------------------------------------------------------------
    def _observe(self):
        """Zwei Teile:
        "map":     Ebenen von 50 x 50 Feldern, wie ein Bild mit mehreren Farbkanälen (self.channels)
        "numbers": einzelne Zahlen (Zeit, Prozent, Sterne, übrige Karten, Leben der Helden,
                   letzte eigene Karte und die Stoppuhr seitdem)"""
        state = self.battle.state
        actors = [actor for actor in state["actors"] if actor["hp"] > 0]
        own = [actor for actor in actors if actor["team"] == 0]
        health = np.array([self._health(state, native_id) for native_id in self.native_ids], dtype=np.float32)
        # Versteckte Teslas: erst zeigen, wenn sie aufgetaucht sein müssten
        visible = ~self.is_tesla | self.seen_tesla | (health < 1)
        if own:
            positions = np.array([(actor["x"], actor["y"]) for actor in own])
            for number in np.flatnonzero(~visible):
                nearest = np.hypot(*(positions - self.centers[number]).T).min()
                visible[number] = nearest <= TESLA_REVEAL_TILES
        self.seen_tesla |= self.is_tesla & visible
        health = health * visible
        alive = (health > 0).astype(np.float32)

        maps = np.zeros((len(self.channels), MAP_SIZE, MAP_SIZE), dtype=np.float32)
        maps[0] = np.tensordot(health, self.footprint, axes=1)
        maps[1] = np.tensordot(alive * self.value, self.footprint, axes=1)
        maps[2] = np.tensordot(alive, self.air_cover, axes=1)
        maps[3] = np.tensordot(alive, self.ground_cover, axes=1)
        maps[4] = self.walls
        maps[5] = self.deploy_cells.reshape(MAP_SIZE, MAP_SIZE)
        for actor in actors:
            x, y = min(49, max(0, int(actor["x"]))), min(49, max(0, int(actor["y"])))
            channel = 8 if actor["team"] != 0 else 6 if actor["data_id"] in self.flying else 7
            maps[channel, y, x] += actor["hp"] / 5000              # Leben, grob auf Größenordnung 1 gebracht
        for tick, source, x, y in self.spell_log:
            strength = 1 - (state["tick"] - tick) / SPELL_MEMORY   # 1 = gerade gesetzt, 0 = lange her
            if strength > 0:
                channel = 9 + self.spell_cards.index(source)
                maps[channel, max(0, y - 2):y + 3, max(0, x - 2):x + 3] = strength

        remaining = self.battle.orders.remaining
        numbers = [state["tick"] / self.battle.end_tick, state["destruction"] / 100, state["stars"] / 3]
        numbers += [remaining[card["kind"], card["source"]] / card["count"] for card in self.cards if card["kind"] != "wait"]
        for hero in self.heroes:
            hp = max((actor["hp"] for actor in own if actor["data_id"] == self._hero_type(hero)), default=0)
            self.max_hp[hero] = max(self.max_hp.get(hero, 1), hp)
            numbers.append(hp / self.max_hp[hero])
        action_tick, action_card = self.last_action
        numbers += [float(number == action_card) for number in range(len(self.cards))]
        numbers += list(clock((state["tick"] - action_tick) * 0.016))
        return {"map": maps, "numbers": np.array(numbers, dtype=np.float32)}

    def count_numbers(self):
        """Wie viele einzelne Zahlen enthält eine Beobachtung? (Das Netz muss das beim Bauen wissen.)"""
        return 3 + (len(self.cards) - len(WAIT_TICKS)) + len(self.heroes) + len(self.cards) + len(CLOCK_MARKS)

    @staticmethod
    def _health(state, native_id):
        """Leben eines Gebäudes von 0 (zerstört) bis 1 (heil)."""
        _, hp, maximum = state["buildings"].get(native_id, (0, 1, 1))
        return max(0, hp) / max(1, maximum)
