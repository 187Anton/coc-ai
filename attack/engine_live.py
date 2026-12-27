#!/usr/bin/env python3
"""Drive engine battles step by step from Python, without the playground server.

A battle is a session on an engine worker (tools/clash-replay/clash_sim.py and
tools/village-viewer/live_battle.py). Each step advances the simulation to a target
tick and returns building and unit states. Commands are queued on the current tick
and take effect with the next step. One tick is 16 ms.

Run scripts that use this module with an environment that provides jsonschema.
"""

import copy
import json
import math
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[2] / "clash-battle-engine"
# The engine modules are not part of this repository.
sys.path.insert(0, str(ENGINE_DIR / "tools/village-viewer"))

import serve                                  # noqa: E402
from attack_plan import TICK_MS, deployable   # noqa: E402
from clash_sim import MAX_TICKS               # noqa: E402  (11250 ticks, 180 s)
from live_battle import LiveOrders            # noqa: E402
from local_replay import build_replay         # noqa: E402
from recorded_replay import make_recording    # noqa: E402

from defense_profile import ANGLES            # noqa: E402  (engine directions in degrees)
from armies import DATABASE                   # noqa: E402  (game_database folder)
from trial_stats import building_stats        # noqa: E402

TICKS_PER_SECOND = 1000 / TICK_MS             # 62.5
TILE_UNITS = 512                              # engine units per tile


def ticks(seconds: float) -> int:
    """Convert seconds to ticks, rounded."""
    return round(seconds * TICKS_PER_SECOND)


def without_docker_log(command: list) -> list:
    """Keep Docker from storing the engine output in container logs.

    The engine returns the full state on every step, which adds several GB of logs
    per hour of training and once filled the Codespace disk."""
    command = [str(part) for part in command]
    if len(command) > 1 and Path(command[0]).name == "docker" and command[1] == "run":
        return [*command[:2], "--log-driver", "none", *command[2:]]
    return command


class Engine:
    """Start the engine workers once and create any number of battles from them.

        with Engine(workers=2) as engine:
            setup = engine.prepare(layout, army, th=19, mode="max")
            with engine.battle(setup) as battle:
                ...
    """

    def __init__(self, workers: int = 1):
        self.workers = workers
        self.resources = ExitStack()

    def __enter__(self):
        # Same steps as serve.py at startup, without the web server.
        self.sprites = serve.Sprites(serve.DERIVED / "village-viewer/assets", None)
        self.library = serve.CompositionLibrary(serve.DERIVED / "village-viewer/compositions", self.sprites)
        # serve.py selects the engine runtime by the same rule.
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
        """Turn a layout and an army into the inputs of a battle (like start_live in serve.py).

        modifier: engine battle modifier ("hard_mode", "legend_one", "legend_two", "legend_three")
          or None. It changes defense, hero and guardian damage and can lower equipment levels.
        defense_profiles: defense settings such as Inferno mode, guardian and banner heroes. Either a
          {"format_version": 1, "placements": {...}} document, a "defense_spec", or a playground export
          with "village-defense-v1:<defenseKey>" keys. The engine draws missing values from a fixed
          seed per base, so they can differ from the real village.
        turn: 0 to 7, rotates or mirrors the base (see turn_point)."""
        army = merge_castle_spells(army)
        village = serve.document_village(layout, th, mode, None, None, serve.upgrade_options({}))
        scene = serve.visual_scene(village, self.sprites)
        scene = serve.fill_defenses(scene, self.library.groups, defense_seed)
        if defense_profiles and defense_profiles.get("format") == "defense_spec":
            from defense_spec import build_document
            document, notes = build_document(defense_profiles, scene, self.library.groups)
            for note in notes:
                print("  " + note)
        else:
            document = pick_defense_document(defense_profiles, scene)
        if turn:                                        # placement IDs do not change
            village = turn_village(village, scene, turn)
            document = turn_document(document, turn)
            scene = serve.fill_defenses(serve.visual_scene(village, self.sprites), self.library.groups, defense_seed)
        # The engine validates the document and fills in missing values.
        defense = serve.defense_for_replay(document, scene, self.library.groups)
        # Mirror the choices in the scene so that BaseMap sees the same base as the engine.
        scene = apply_defense_choices(scene, document)
        # LiveOrders tracks used troops, so each battle creates its own copy.
        orders = LiveOrders(army, self.library)
        document, _, _, placed = build_replay(village, scene, army, defense=defense, library=self.library,
                                              battle_modifier=modifier, live_orders=orders)
        return {"army": army, "scene": scene, "document": document, "placed": placed}

    def battle(self, setup: dict) -> "Battle":
        return Battle(self, setup)


BOARD = 50                                    # the engine map has 50 x 50 cells including a 3-cell border


def turn_point(x, y, turn: int, size=BOARD, width=0, height=0):
    """Rotate or mirror a point with the whole map.

    The eight variants (turn 0 to 7) combine three switches: 1 swaps x and y, 2 mirrors
    horizontally, 4 mirrors vertically. With width and height the result is the new top
    left corner of a building."""
    if turn & 1:
        x, y, width, height = y, x, height, width
    if turn & 2:
        x = size - x - width
    if turn & 4:
        y = size - y - height
    return x, y


def turn_village(village: dict, scene: dict, turn: int) -> dict:
    """Move all buildings, walls and traps to their rotated position."""
    sizes = {item["id"]: (item["width"] or 1, item["height"] or 1) for item in scene["objects"]}
    village = copy.deepcopy(village)
    for item in village["village"]["layout"]["objects"]:
        width, height = sizes[item["record_index"]]
        item["x"], item["y"] = turn_point(item["x"], item["y"], turn, width=width, height=height)
    return village


def turn_document(document: dict | None, turn: int) -> dict | None:
    """Rotate the direction of air sweepers and firespitters with the base."""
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
    """Select the defense document for this base.

    The playground stores choices per base under "village-defense-v1:<defenseKey>", where the
    key depends on the layout content. A single entry with another key is used with a warning."""
    if not profiles:
        return None
    if "placements" in profiles:
        return profiles
    key = f"village-defense-v1:{scene.get('defenseKey')}"
    if key in profiles:
        saved = profiles[key]
    elif len(profiles) == 1:
        (other, saved), = profiles.items()
        print(f"WARNING: Defense profile {other} does not match this base exactly ({key}). "
              "It is used because it is the only one. Check the defense settings printed below.")
    else:
        raise SystemExit(f"No defense profile for {key}. Available: {list(profiles)}")
    return {"format_version": 1, "placements": saved}


def apply_defense_choices(scene: dict, document: dict | None) -> dict:
    """Copy the choices of the document into defense.initial of the scene, as the playground does.

    Inferno, X-Bow and ammunition settings override single fields. Other choices replace the
    drawn value completely."""
    if not document:
        return scene
    placements = document["placements"]
    objects = []
    for item in scene["objects"]:
        settings = item.get("defense")
        choice = placements.get(str(item["id"]))
        if settings and str(item["id"]) in placements:      # None is a choice: banner without a hero
            initial = settings.get("initial")
            partial = "ammo" in settings or settings["role"] == "gear_tower"
            if partial and isinstance(choice, str):     # older format: the mode as plain text
                choice = {"ammo": 0} if choice == "unloaded" else {"mode": choice}
            if partial and isinstance(initial, dict) and isinstance(choice, dict):
                initial = {**initial, **choice}
            else:
                initial = choice
            item = {**item, "defense": {**settings, "initial": initial, "generated": []}}
        objects.append(item)
    return {**scene, "objects": objects}


def describe_defenses(scene: dict) -> list[str]:
    """Short list of the relevant defense settings, for a visual check."""
    lines = []
    for item in scene["objects"]:
        settings = item.get("defense") or {}
        role, initial = settings.get("role"), settings.get("initial")
        where = f"placement {item['id']} {item['name']} ({item['x']},{item['y']})"
        if role in ("inferno", "x_bow", "gear_tower") and isinstance(initial, dict):
            lines.append(f"{where}: {initial.get('mode')}")
        elif role in ("guardian", "hero", "crafting_station") and isinstance(initial, dict):
            lines.append(f"{where}: {initial.get('id')} L{initial.get('level', initial.get('levels'))}")
        elif role in ("firespitter", "air_sweeper", "spell_tower", "skeleton_trap"):
            lines.append(f"{where}: {initial}")
    return lines


def merge_castle_spells(army: dict) -> dict:
    """Move clan castle spells into the regular spell list, like the engine does."""
    army = json.loads(json.dumps(army))
    castle = army.pop("castle", None) or {}
    army["spells"] = army["spells"] + castle.get("spells", [])
    return army


class Battle:
    """A running battle in step mode."""

    def __init__(self, engine: Engine, setup: dict):
        self.engine = engine
        self.setup = setup
        self.orders = LiveOrders(setup["army"], engine.library)
        self.document = json.loads(json.dumps(setup["document"]))
        self.queued = []          # commands for the current tick
        self.state = None         # last observed state
        self.capture_spells = False       # optional, increases the data volume
        self.capture_projectiles = False  # optional, visible beam origins
        self._spell_rows = ()
        self.tick = 0
        self.end_tick = min(self.document["end_tick"], MAX_TICKS)

    def __enter__(self):
        self.lease = self.engine.pool.session(self.document)
        self.session = self.lease.__enter__()
        self.state = self._observe(self.session.live_step(0))
        return self

    def __exit__(self, *errors):
        self.lease.__exit__(*errors)

    # --- Commands --------------------------------------------------------

    def deploy(self, kind: str, source, x: int, y: int):
        """Queue a troop, hero, squad, siege machine or spell at cell (x, y) for the current tick."""
        self._queue({"kind": kind, "source_id": source, "x": x, "y": y})

    def ability(self, hero: str):
        """Queue a hero ability for the current tick."""
        self._queue({"kind": "hero_ability", "source_id": hero})

    def _queue(self, action: dict):
        command, event = self.orders.compile(action, self.tick)
        self.orders.consume(event["kind"], event["sourceId"])
        self.queued.append(command)
        # The document becomes the recording at the end.
        self.document["cmd"].append(command)

    def can_deploy(self, x: int, y: int) -> bool:
        """Whether troops can be deployed on cell (x, y)."""
        return deployable(self.setup["scene"], x + 0.5, y + 0.5)

    # --- Time -------------------------------------------------------------

    def step_to(self, target_tick: int) -> dict:
        """Simulate up to target_tick and execute the queued commands."""
        target_tick = max(target_tick, self.tick + 1 if self.queued else self.tick)
        target_tick = min(target_tick, self.end_tick)
        # Actor visuals include the team of each unit. Not every engine build provides them.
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
        """Recording in the playground format ("Open replay file"), including the expected result."""
        document = json.loads(json.dumps(self.document))
        document["end_tick"] = self.tick
        score = {"stars": self.state["stars"], "destruction": self.state["destruction"], "finalTick": self.tick}
        return make_recording(document, score)

    def finished(self) -> bool:
        return self.state["finished"]

    def _observe(self, native: dict) -> dict:
        """Translate the raw engine response."""
        self.tick = native["finalTick"]
        state = {"tick": self.tick, "stars": native["stars"], "destruction": native["destruction"],
                 "finished": bool(native["contextFinished"]) or self.tick >= self.end_tick}
        if "spellFrames" in native:
            # Change frames: the last state stays valid until the next change, including no zones.
            if native["spellFrames"]:
                self._spell_rows = tuple(tuple(row) for row in native["spellFrames"][-1][1])
            state["spell_zones"] = self._spell_rows
        else:
            self._spell_rows = ()
        if "frame" in native:
            # id -> (data type, hit points, maximum hit points)
            state["buildings"] = {row["id"]: (row["dataId"], row["hp"], row["maxHp"])
                                  for row in native["frame"]["buildings"]}
        if "actorFrame" in native:
            # Row: [id, data type, x, y, hit points, maximum hit points], x and y in engine units
            _, rows = native["actorFrame"]
            state["actors"] = [{"id": row[0], "data_id": row[1], "x": row[2] / TILE_UNITS,
                                "y": row[3] / TILE_UNITS, "hp": row[4], "max_hp": row[5], "team": None}
                               for row in rows]
            if "actorVisualFrame" in native:
                # Same order as actorFrame: [id, team, level, height, angle, target id, flags]
                visual_tick, visual_rows = native["actorVisualFrame"]
                if visual_tick != self.tick or len(visual_rows) != len(rows):
                    raise ValueError("Actor visuals do not match actor frame")
                for actor, visual in zip(state["actors"], visual_rows):
                    if visual[0] != actor["id"]:
                        raise ValueError("Actor visual ID does not match actor frame")
                    actor["team"] = visual[1] if visual[1] in (0, 1) else None
                    # Buildings are 500000000 + scene placement, -1 means no target. A unit that
                    # stands and attacks faces its target, which determines the queen's direction.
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
# Combat values of each building from the game data
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _building_tables() -> dict:
    """All tables from game_database/buildings by name."""
    tables = {}
    for path in sorted((DATABASE / "buildings").glob("*.json")):
        if not path.name.startswith("_"):
            data = json.loads(path.read_bytes())
            tables.setdefault(data["identity"]["name"], data)
    return tables


def building_profiles(scene: dict) -> dict:
    """Combat values at the actual level for each building of the scene, keyed by placement ID.

    Values come from the engine's trial_stats.building_stats in tiles and milliseconds: range,
    min, air/ground, dps, splash. Buildings with modes also get "mode", for example "multi".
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
            continue
        if not levels:
            continue
        profile = dict(levels[min(max(item["level"], 1), len(levels)) - 1])
        initial = (item.get("defense") or {}).get("initial")
        if isinstance(initial, dict) and "mode" in initial:
            profile["mode"] = initial["mode"]
        profiles[item["id"]] = profile
    return profiles


# ---------------------------------------------------------------------------
# Guardians
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def guardian_types() -> frozenset:
    """Data types of all guardians. Empty when the engine catalogue is unavailable.

    A guardian is a defending troop with high hit points and splash damage that balloons do not
    target. The engine catalogue marks it with "guardian".
    """
    try:
        from battle_catalogue import build_battle_catalogue
        actors = build_battle_catalogue()["actors"]
        return frozenset(type_id for type_id, info in actors.items() if info.get("guardian"))
    except Exception as error:                                 # noqa: BLE001
        print(f"Note: guardian types not loaded ({error})")
        return frozenset()
