#!/usr/bin/env python3
# engine_live.py - Die Engine im SCHRITT-MODUS direkt aus Python steuern (ohne Playground).
#
# Warum? Bisher haben wir einen kompletten Angriffsplan an /api/inference geschickt
# und am Ende nur das Ergebnis bekommen. Für echte Taktik ("Wälzer zünden, WENN viel
# Flächenschaden kommt") müssen wir während des Kampfes hinschauen und reagieren.
#
# So funktioniert der Schritt-Modus (Engine-Code: tools/clash-replay/clash_sim.py,
# tools/village-viewer/live_battle.py):
#   - Ein Kampf ist eine "Session" auf einem Engine-Worker.
#   - session.live_step(ziel_tick, befehle) rechnet bis ziel_tick und liefert den
#     Zustand zurück: Lebenspunkte jedes Gebäudes, Position + Lebenspunkte jeder Einheit,
#     Sterne, Prozent.
#   - Ein Befehl (Truppe absetzen, Zauber, Fähigkeit) wird auf dem AKTUELLEN Tick
#     eingereiht und beim Schritt zum nächsten Tick ausgeführt.
#   - 1 Tick = 16 ms. Wir können also auf 16 ms genau timen statt auf ganze Sekunden.
#
# Diese Datei ist ein Baustein (Modul). Benutzt wird sie von step_test.py und später
# von der neuen Lalo-Strategie.
#
# WICHTIG: Mit der Python-Umgebung des Playgrounds starten (die hat "jsonschema"):
#     /workspaces/clash-battle-engine/.tools/clash-playground-linux-venv/bin/python ...

import copy
import json
import math
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[2] / "clash-battle-engine"
# Die Engine-Module liegen nicht in unserem Repo. Wir sagen Python, wo es sie findet.
sys.path.insert(0, str(ENGINE_DIR / "tools/village-viewer"))

import serve                                  # noqa: E402  (Playground-Server, nur als Werkzeugkiste)
from attack_plan import TICK_MS, deployable   # noqa: E402
from clash_sim import MAX_TICKS               # noqa: E402  (höchster erlaubter Tick, 11250 = 180 s)
from live_battle import LiveOrders            # noqa: E402
from local_replay import build_replay         # noqa: E402
from recorded_replay import make_recording    # noqa: E402

from defense_profile import ANGLES            # noqa: E402  (Himmelsrichtungen der Engine in Grad)
from armies import DATABASE                   # noqa: E402  (Ordner game_database)
from trial_stats import building_stats        # noqa: E402  (liest Reichweite, Schaden, Luft/Boden ...)
from battle_modifiers import battle_modifiers # noqa: E402  (Legenden-Modifier: Werte zum Anzeigen)

TICKS_PER_SECOND = 1000 / TICK_MS             # 62,5
TILE_UNITS = 512                              # 1 Feld = 512 Engine-Einheiten


def ticks(seconds: float) -> int:
    """Sekunden -> Ticks (gerundet)."""
    return round(seconds * TICKS_PER_SECOND)


def without_docker_log(command: list) -> list:
    """Docker verbieten, die Antworten der Engine mitzuschreiben.

    Ohne Angabe legt Docker alles, was ein Container ausgibt, zusätzlich in einer Protokolldatei ab
    (/var/lib/docker/containers/...). Die Engine schickt bei jedem Schritt den ganzen Zustand, das sind
    beim Lernen mehrere GB pro Stunde. Am 22.12. war dadurch der Codespace voll. Wir lesen die Antworten
    direkt, das Protokoll braucht niemand."""
    command = [str(part) for part in command]
    if len(command) > 1 and Path(command[0]).name == "docker" and command[1] == "run":
        return [*command[:2], "--log-driver", "none", *command[2:]]
    return command                                  # Engine läuft ohne Docker: nichts zu tun


class Engine:
    """Startet die Engine-Worker einmal und baut daraus beliebig viele Kämpfe.

    Benutzung:
        with Engine(workers=2) as engine:
            setup = engine.prepare(layout, army, th=19, mode="max")
            with engine.battle(setup) as battle:
                ...
    """

    def __init__(self, workers: int = 1):
        self.workers = workers
        self.resources = ExitStack()

    def __enter__(self):
        # Dieselben Schritte wie serve.py beim Start (main), nur ohne Webserver:
        self.sprites = serve.Sprites(serve.DERIVED / "village-viewer/assets", None)
        self.library = serve.CompositionLibrary(serve.DERIVED / "village-viewer/compositions", self.sprites)
        # Welche Engine-Laufzeit benutzt wird, entscheidet serve.py genauso:
        bundle = serve.PREPARED_BUNDLE if serve.ready_bundle(serve.PREPARED_BUNDLE) else None
        runtime = serve.DEFAULT_BIONIC if bundle and serve.DEFAULT_BIONIC.is_file() else None
        command = serve.linux_worker_command(archive=runtime, bundle=bundle)
        self.pool = self.resources.enter_context(
            serve.ReplayPool(self.workers, worker_command=without_docker_log(command)))
        return self

    def __exit__(self, *errors):
        self.resources.close()

    def prepare(self, layout: dict, army: dict, th: int = 19, mode: str = "max", modifier: str | None = None,
                defense_profiles: dict | None = None, turn: int = 0, defense_seed: int | None = None) -> dict:
        """Basis + Armee -> alles, was ein Kampf braucht (wie start_live in serve.py).

        modifier = Kampf-Modifier der Engine (battle_modifiers.py), macht den Kampf schwerer:
          "hard_mode", "legend_one", "legend_two", "legend_three" (Legendenliga "Minus Eins/Zwei/Drei")
          oder None = normaler Kampf. Er ändert Schaden der Verteidigung, der Helden und des
          Beschützers und kann Ausrüstungslevel abziehen (Werte aus game_database/battle_modifiers).

        defense_profiles = Verteidigungs-Einstellungen aus dem Playground (Inferno Single/Multi,
          Beschützer, Helden auf den Bannern, ...). Entweder direkt ein Dokument
          {"format_version": 1, "placements": {...}} oder die Datei aus export_defense.js
          (mehrere Basen, Schlüssel "village-defense-v1:<defenseKey>"). None = die Engine würfelt
          alles Fehlende (fest pro Basis, aber NICHT unbedingt wie im echten Spiel).

        turn = 0 bis 7: die Basis gedreht oder gespiegelt aufbauen (siehe turn_point), 0 = unverändert."""
        army = merge_castle_spells(army)
        village = serve.document_village(layout, th, mode, None, None, serve.upgrade_options({}))
        scene = serve.visual_scene(village, self.sprites)
        scene = serve.fill_defenses(scene, self.library.groups, defense_seed)
        if defense_profiles and defense_profiles.get("format") == "defense_spec":
            # Kurze Regeln ("alle Infernos multi", ...) -> Dokument (siehe defense_spec.py)
            from defense_spec import build_document
            document, notes = build_document(defense_profiles, scene, self.library.groups)
            for note in notes:
                print("  " + note)
        else:
            document = pick_defense_document(defense_profiles, scene)
        if turn:                                        # die Platz-IDs bleiben beim Drehen gleich
            village = turn_village(village, scene, turn)
            document = turn_document(document, turn)
            scene = serve.fill_defenses(serve.visual_scene(village, self.sprites), self.library.groups, defense_seed)
        # Engine prüft das Dokument (falsche Werte -> Fehler) und ergänzt alles, was fehlt
        defense = serve.defense_for_replay(document, scene, self.library.groups)
        # Die eigenen Wahlen auch in die Szene schreiben, damit BaseMap (z. B. "ist das ein
        # Multi-Inferno?") dieselbe Basis sieht wie die Engine
        scene = apply_defense_choices(scene, document)
        # LiveOrders prüft und übersetzt unsere Befehle. Wir brauchen pro Kampf eine frische Kopie,
        # deshalb merken wir uns nur die Zutaten.
        orders = LiveOrders(army, self.library)
        document, _, _, placed = build_replay(village, scene, army, defense=defense, library=self.library,
                                              battle_modifier=modifier, live_orders=orders)
        return {"army": army, "scene": scene, "document": document, "placed": placed}

    def battle(self, setup: dict) -> "Battle":
        return Battle(self, setup)


BOARD = 50                                    # Die Engine-Karte hat 50 x 50 Felder (mit 3 Feldern Rand)


def turn_point(x, y, turn: int, size=BOARD, width=0, height=0):
    """Einen Punkt mit der ganzen Karte drehen oder spiegeln. Es gibt 8 Möglichkeiten (turn = 0 bis 7).

    Sie entstehen aus drei Schaltern: 1 = x und y tauschen, 2 = links/rechts spiegeln, 4 = oben/unten
    spiegeln. Mit Breite und Höhe bekommt man die neue obere linke Ecke eines Gebäudes."""
    if turn & 1:
        x, y, width, height = y, x, height, width
    if turn & 2:
        x = size - x - width
    if turn & 4:
        y = size - y - height
    return x, y


def turn_village(village: dict, scene: dict, turn: int) -> dict:
    """Alle Gebäude, Mauern und Fallen einer Basis an ihren gedrehten Platz stellen."""
    sizes = {item["id"]: (item["width"] or 1, item["height"] or 1) for item in scene["objects"]}
    village = copy.deepcopy(village)
    for item in village["village"]["layout"]["objects"]:
        width, height = sizes[item["record_index"]]
        item["x"], item["y"] = turn_point(item["x"], item["y"], turn, width=width, height=height)
    return village


def turn_document(document: dict | None, turn: int) -> dict | None:
    """Luftfeger und Feuerspucker schauen in eine Richtung. Die muss sich mitdrehen."""
    def turned(value):
        if not isinstance(value, str) or value not in ANGLES:
            return value
        angle = math.radians(ANGLES[value])
        x, y = turn_point(math.cos(angle), math.sin(angle), turn, size=0)
        return max(ANGLES, key=lambda name: x * math.cos(math.radians(ANGLES[name])) + y * math.sin(math.radians(ANGLES[name])))
    if not document:
        return document
    return {**document, "placements": {key: turned(value) for key, value in document["placements"].items()}}


def pick_defense_document(profiles: dict | None, scene: dict) -> dict | None:
    """Passendes Verteidigungs-Dokument für diese Basis heraussuchen.

    Der Playground speichert die Wahlen im Browser pro Basis unter "village-defense-v1:<defenseKey>".
    defenseKey hängt vom Inhalt der Layout-Datei ab (Hash + Rathaus). Wir nehmen:
      1. den Eintrag, dessen Schlüssel genau zu dieser Basis passt,
      2. sonst, wenn es nur einen Eintrag gibt, diesen (mit Warnung),
      3. sonst Fehler mit Liste der Schlüssel."""
    if not profiles:
        return None
    if "placements" in profiles:                       # schon ein fertiges Dokument
        return profiles
    key = f"village-defense-v1:{scene.get('defenseKey')}"
    if key in profiles:
        saved = profiles[key]
    elif len(profiles) == 1:
        (other, saved), = profiles.items()
        print(f"WARNUNG: Verteidigungs-Profil {other} passt nicht genau zu dieser Basis ({key}). "
              "Ich nehme es trotzdem (es gibt nur eines). Prüfe die Ausgabe 'Verteidigung:' unten.")
    else:
        raise SystemExit(f"Kein Verteidigungs-Profil für {key}. Vorhanden: {list(profiles)}")
    # Im Browser liegt nur {Platz-ID: Wahl}; die Engine will das in einem Dokument
    return {"format_version": 1, "placements": saved}


def apply_defense_choices(scene: dict, document: dict | None) -> dict:
    """Wahlen aus dem Dokument in defense.initial der Szene übernehmen (wie der Playground es anzeigt).

    Inferno/X-Bogen/Munition: nur die gewählten Felder überschreiben (z. B. nur "mode").
    Beschützer/Held/Rest: die Wahl ersetzt den gewürfelten Wert ganz."""
    if not document:
        return scene
    placements = document["placements"]
    objects = []
    for item in scene["objects"]:
        settings = item.get("defense")
        choice = placements.get(str(item["id"]))
        if settings and str(item["id"]) in placements:      # auch None zählt: Banner ohne Held
            initial = settings.get("initial")
            partial = "ammo" in settings or settings["role"] == "gear_tower"
            if partial and isinstance(choice, str):     # altes Format: nur der Modus als Text
                choice = {"ammo": 0} if choice == "unloaded" else {"mode": choice}
            if partial and isinstance(initial, dict) and isinstance(choice, dict):
                initial = {**initial, **choice}
            else:
                initial = choice
            item = {**item, "defense": {**settings, "initial": initial, "generated": []}}
        objects.append(item)
    return {**scene, "objects": objects}


def describe_defenses(scene: dict) -> list[str]:
    """Kurze Liste der wichtigen Verteidigungs-Einstellungen (zum Prüfen in der Ausgabe)."""
    lines = []
    for item in scene["objects"]:
        settings = item.get("defense") or {}
        role, initial = settings.get("role"), settings.get("initial")
        where = f"Platz {item['id']} {item['name']} ({item['x']},{item['y']})"
        if role in ("inferno", "x_bow", "gear_tower") and isinstance(initial, dict):
            lines.append(f"{where}: {initial.get('mode')}")
        elif role in ("guardian", "hero", "crafting_station") and isinstance(initial, dict):
            lines.append(f"{where}: {initial.get('id')} L{initial.get('level', initial.get('levels'))}")
        elif role in ("firespitter", "air_sweeper", "spell_tower", "skeleton_trap"):
            lines.append(f"{where}: {initial}")
    return lines


def merge_castle_spells(army: dict) -> dict:
    """Clanburg-Zauber in die normale Zauberleiste legen (wie merge_castle_spells der Engine)."""
    army = json.loads(json.dumps(army))      # tiefe Kopie, Original bleibt unverändert
    castle = army.pop("castle", None) or {}
    army["spells"] = army["spells"] + castle.get("spells", [])
    return army


class Battle:
    """Ein laufender Kampf im Schritt-Modus."""

    def __init__(self, engine: Engine, setup: dict):
        self.engine = engine
        self.setup = setup
        self.orders = LiveOrders(setup["army"], engine.library)
        self.document = json.loads(json.dumps(setup["document"]))
        self.queued = []          # Befehle für den aktuellen Tick
        self.state = None         # letzter beobachteter Zustand
        self.capture_spells = False  # optional, zusätzliches Datenvolumen
        self.capture_projectiles = False  # optional: sichtbare Strahlursprünge
        self._spell_rows = ()
        self.tick = 0
        # Letzter Tick des Kampfes: das Ende laut Dokument, aber nie mehr als die Engine erlaubt
        self.end_tick = min(self.document["end_tick"], MAX_TICKS)

    def __enter__(self):
        self.lease = self.engine.pool.session(self.document)
        self.session = self.lease.__enter__()
        self.state = self._observe(self.session.live_step(0))
        return self

    def __exit__(self, *errors):
        self.lease.__exit__(*errors)

    # --- Befehle ---------------------------------------------------------

    def deploy(self, kind: str, source, x: int, y: int):
        """Truppe/Held/Squad/Belagerung/Zauber auf Feld (x, y) für den AKTUELLEN Tick einreihen."""
        self._queue({"kind": kind, "source_id": source, "x": x, "y": y})

    def ability(self, hero: str):
        """Heldenfähigkeit für den aktuellen Tick einreihen."""
        self._queue({"kind": "hero_ability", "source_id": hero})

    def _queue(self, action: dict):
        command, event = self.orders.compile(action, self.tick)
        self.orders.consume(event["kind"], event["sourceId"])
        self.queued.append(command)
        # Jeden Befehl auch ins Dokument schreiben: daraus wird am Ende die Aufnahme
        self.document["cmd"].append(command)

    def can_deploy(self, x: int, y: int) -> bool:
        """Darf man auf Feld (x, y) absetzen? (Regel aus attack_plan.py)"""
        return deployable(self.setup["scene"], x + 0.5, y + 0.5)

    # --- Zeit voranschreiten ----------------------------------------------

    def step_to(self, target_tick: int) -> dict:
        """Bis target_tick rechnen. Eingereihte Befehle werden dabei ausgeführt."""
        target_tick = max(target_tick, self.tick + 1 if self.queued else self.tick)
        target_tick = min(target_tick, self.end_tick)   # nie über das Kampfende hinaus
        # actor_visuals liefert u. a. das TEAM jeder Einheit (0 = Angreifer, 1 = Verteidiger).
        # Nur einschalten, wenn die installierte Engine das kann.
        visuals = getattr(self.engine.pool, "actor_visuals_available", False)
        native = self.session.live_step(target_tick, self.queued, buildings=True, actors=True, actor_health=True,
                                        actor_visuals=visuals,
                                        projectiles=self.capture_projectiles and getattr(self.engine.pool, "projectile_frames_available", False),
                                        spells=self.capture_spells and getattr(self.engine.pool, "spell_frames_available", False))
        applied = native.get("commandApplied", [])
        rejected = [command for command, ok in zip(self.queued, applied) if ok is False]
        self.queued = []
        self.state = self._observe(native)
        self.state["rejected"] = rejected
        return self.state

    def recording(self) -> dict:
        """Aufnahme des Kampfes im Format des Playgrounds ("Open replay file").

        Wie LiveBattle.finish/recording in live_battle.py: Dokument mit allen Befehlen,
        end_tick = aktueller Tick, dazu das erwartete Ergebnis.
        """
        document = json.loads(json.dumps(self.document))
        document["end_tick"] = self.tick
        score = {"stars": self.state["stars"], "destruction": self.state["destruction"], "finalTick": self.tick}
        return make_recording(document, score)

    def finished(self) -> bool:
        return self.state["finished"]

    def _observe(self, native: dict) -> dict:
        """Die Rohantwort der Engine in ein übersichtliches Dict übersetzen."""
        self.tick = native["finalTick"]
        state = {"tick": self.tick, "stars": native["stars"], "destruction": native["destruction"],
                 "finished": bool(native["contextFinished"]) or self.tick >= self.end_tick}
        if "spellFrames" in native:
            # Änderungsframes, letzter Stand gilt bis zur nächsten Änderung (auch leere Zone).
            if native["spellFrames"]:
                self._spell_rows = tuple(tuple(row) for row in native["spellFrames"][-1][1])
            state["spell_zones"] = self._spell_rows
        else:
            self._spell_rows = ()
        if "frame" in native:
            # Gebäude: id -> (Datentyp, Lebenspunkte, max. Lebenspunkte)
            state["buildings"] = {row["id"]: (row["dataId"], row["hp"], row["maxHp"])
                                  for row in native["frame"]["buildings"]}
        if "actorFrame" in native:
            # Einheiten: [id, Datentyp, x, y, Lebenspunkte, max. Lebenspunkte]; x/y in Engine-Einheiten
            _, rows = native["actorFrame"]
            state["actors"] = [{"id": row[0], "data_id": row[1], "x": row[2] / TILE_UNITS,
                                "y": row[3] / TILE_UNITS, "hp": row[4], "max_hp": row[5], "team": None}
                               for row in rows]
            if "actorVisualFrame" in native:
                # Gleiche Reihenfolge wie actorFrame: [id, Team, Level, Höhe, Winkel, Ziel-id, Flags]
                visual_tick, visual_rows = native["actorVisualFrame"]
                if visual_tick != self.tick or len(visual_rows) != len(rows):
                    raise ValueError("Actor visuals do not match actor frame")
                for actor, visual in zip(state["actors"], visual_rows):
                    if visual[0] != actor["id"]:
                        raise ValueError("Actor visual ID does not match actor frame")
                    actor["team"] = visual[1] if visual[1] in (0, 1) else None
                    # Ziel der Einheit (Gebäude = 500000000 + Platz in der Szene, sonst eine Einheit),
                    # -1 = keins. Wer steht und angreift, SCHAUT auf sein Ziel (so dreht auch der
                    # Playground die Figuren). Daraus bestimmen wir die Blickrichtung der Königin.
                    actor["target"] = visual[5]
                # The existing viewer draws live, positioned actors from this frame.
                # This is viewer-renderable evidence, NOT a native invisibility flag.
                state["viewer_actor_ids"] = tuple(a["id"] for a in state["actors"]
                    if a["team"] in (0, 1) and a["hp"] > 0 and
                    0 <= a["x"] < 50 and 0 <= a["y"] < 50)
        # A Tesla's rendered firing pulse locates its source; no proximity or
        # undamaged hidden-building metadata is treated as reveal evidence.
        if "beamFrames" in native:
            state["viewer_tesla_beams"] = tuple((row[0], row[4] / TILE_UNITS + 1,
                                                row[5] / TILE_UNITS + 1)
                for tick, rows in native["beamFrames"] if tick <= self.tick
                for row in rows if len(row) == 7 and row[6] == 1_000_019)
        return state


# ---------------------------------------------------------------------------
# Verteidigungs-Profil: Werte jedes Gebäudes direkt aus den Spieldaten
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _building_tables() -> dict:
    """Alle Gebäude-Tabellen aus game_database/buildings, nach Namen (einmal laden, dann merken)."""
    tables = {}
    for path in sorted((DATABASE / "buildings").glob("*.json")):
        if not path.name.startswith("_"):
            data = json.loads(path.read_bytes())
            tables.setdefault(data["identity"]["name"], data)
    return tables


def building_profiles(scene: dict) -> dict:
    """Pro Gebäude der Szene (Schlüssel = Platz-Nummer "id"): Kampfwerte auf seinem Level.

    Werte aus trial_stats.building_stats der Engine, in Feldern und Millisekunden:
      range (Reichweite), min, air/ground (trifft Luft/Boden), dps, splash (Flächenradius), ...
    Dazu "mode" für Gebäude mit Modus, z. B. Inferno "single"/"multi".
    """
    tables = _building_tables()
    profiles = {}
    for item in scene["objects"]:
        data = tables.get(item["name"])
        if data is None or item["kind"] in ("wall", "trap"):
            continue
        try:
            levels = building_stats([row["raw_fields"] for row in data["rows"]], False)
        except (ValueError, KeyError):
            continue          # Gebäude mit ungewöhnlichen Werten überspringen
        if not levels:
            continue
        profile = dict(levels[min(max(item["level"], 1), len(levels)) - 1])
        initial = (item.get("defense") or {}).get("initial")
        if isinstance(initial, dict) and "mode" in initial:
            profile["mode"] = initial["mode"]
        profiles[item["id"]] = profile
    return profiles


# ---------------------------------------------------------------------------
# Beschützer (Guardians): welche Einheiten-Typen sind das?
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def guardian_types() -> frozenset:
    """Datentypen aller Beschützer (z. B. Logger, Longshot, Smasher) aus den Spieldaten.

    Der Beschützer ist eine Verteidiger-TRUPPE: viel Leben, viel Schaden, Flächenschaden,
    große Reichweite, und Ballons greifen ihn nicht an (Antons Erklärung). Die Engine
    markiert ihn im Kampf-Katalog mit "guardian". Klappt das Laden nicht, ist die Menge leer
    und lalo_live.py erkennt ihn ersatzweise an seinem hohen Leben.
    """
    try:
        from battle_catalogue import build_battle_catalogue   # Engine-Modul
        actors = build_battle_catalogue()["actors"]
        return frozenset(type_id for type_id, info in actors.items() if info.get("guardian"))
    except Exception as error:                                 # noqa: BLE001  (nur ein Komfort-Extra)
        print(f"Hinweis: Beschützer-Typen nicht geladen ({error}), nehme Ersatzregel")
        return frozenset()
