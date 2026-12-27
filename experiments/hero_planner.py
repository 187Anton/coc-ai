#!/usr/bin/env python3
# Plans the hero opening (Dragon Duke, Archer Queen, earthquakes) with probe battles.
#
# A probe battle plays only the opening in the engine and measures which buildings fall, so no damage values
# have to be modelled here. lalo_live.py uses the same rules (HeroOpening) in the full battle. The engine is
# deterministic, so the full battle reproduces what the probe measured.

import math
from concurrent.futures import ThreadPoolExecutor

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
from base_map import angle_between, cell_of, center
from engine_live import ticks
from opening_lines import facing

OBSERVE_EVERY = 8                 # observe every 8 ticks (0.128 s)
DUKE, QUEEN = 28_000_007, 28_000_001
QUEEN_AIM_TOLERANCE = 10          # degrees between the queen's facing and the planned direction
QUEEN_TIMEOUT = ticks(6)          # fallback: fire at the latest this long after deployment
DEFAULT_QUAKE_OFFSET = 62         # ticks from the later ability to the first earthquake (~1 s)
DEFAULT_QUAKE_SPACING = 8         # ticks between the earthquakes


def own_unit(state, data_id, start_ids):
    """Return our unit of this data type. Defending heroes share the same types, so units are separated by
    team 0 or, without team data, by not being present at tick 0."""
    for actor in state.get("actors", []):
        if actor["data_id"] != data_id or actor["hp"] <= 0:
            continue
        if actor["team"] == 0 or (actor["team"] is None and actor["id"] not in start_ids):
            return actor
    return None


class HeroOpening:
    """Rules of the hero opening, used in probe battles and in full battles.

    plan: duke_cell (required), queen_cell, queen_angle (degrees, None = only observe),
          quake_spot, quake_offset, quake_spacing
    Rules:
      - Tick 0: Dragon Duke on duke_cell.
      - Once he is on the field: Rocket Backpack, and in the same tick the Archer Queen on queen_cell, so
        that arrow and backpack arrive at about the same time.
      - Giant Arrow at queen_fire_tick or once the queen faces queen_angle (± QUEEN_AIM_TOLERANCE).
      - Earthquakes quake_offset ticks after the later ability, quake_spacing ticks apart.
    """

    def __init__(self, battle, base, plan, start_ids, log=None):
        self.battle, self.base, self.plan, self.start_ids = battle, base, plan, start_ids
        self.log = log if log is not None else []
        self.ticks = {}                # "duke", "queen", "queen_deploy", "quakes" -> tick
        self.duke_path = []            # (tick, x, y) of the Dragon Duke after his ability
        self.queen_facings = []        # (tick, angle in degrees) while observing
        self.queen_previous = None
        self.scheduled = []            # planned earthquakes: (tick, cell)

    def start(self):
        self.battle.deploy("hero", "Dragon Duke", *self.plan["duke_cell"])
        self.log.append((self.battle.tick, f"Dragon Duke at {self.plan['duke_cell']}"))

    def next_tick(self):
        """Return the next tick with a planned action, or None."""
        ticks_due = [tick for tick, _ in self.scheduled]
        fire = self.plan.get("queen_fire_tick")
        if fire is not None and "queen" not in self.ticks:
            ticks_due.append(fire)
        return min(ticks_due, default=None)

    def update(self, state):
        battle, plan, tick = self.battle, self.plan, self.battle.tick

        for command in state.get("rejected", []):
            self.log.append((tick, f"WARNING: The engine rejected a command: {command}"))
        for due_tick, cell in [entry for entry in self.scheduled if entry[0] <= tick]:
            battle.deploy("spell", plan["ids"]["Earthquake"], *cell)
            self.log.append((tick, f"Earthquake on {cell}"))
        self.scheduled = [entry for entry in self.scheduled if entry[0] > tick]

        duke = own_unit(state, DUKE, self.start_ids)
        if duke and "duke" not in self.ticks:
            battle.ability("Dragon Duke")
            self.ticks["duke"] = tick
            self.log.append((tick, "Rocket Backpack"))
            if plan.get("queen_cell"):
                battle.deploy("hero", "Archer Queen", *plan["queen_cell"])
                self.ticks["queen_deploy"] = tick
                self.log.append((tick, f"Archer Queen at {plan['queen_cell']}"))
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
                # The tick was tested in a probe battle, so the arrow hits the same buildings here.
                if tick >= fire_tick:
                    battle.ability("Archer Queen")
                    self.ticks["queen"] = tick
                    hits = ", ".join(plan.get("queen_hits", [])) or "only minor buildings"
                    self.log.append((tick, f"Giant Arrow at the planned tick (probe: hits {hits})"))
            elif wanted is None:
                if angle is not None:
                    self.queen_facings.append((tick, angle))
            else:
                error = angle_between(direction, (math.cos(math.radians(wanted)), math.sin(math.radians(wanted)))) \
                    if direction else None
                timeout = tick > self.ticks["queen_deploy"] + QUEEN_TIMEOUT
                if (error is not None and error <= QUEEN_AIM_TOLERANCE) or timeout:
                    battle.ability("Archer Queen")
                    self.ticks["queen"] = tick
                    text = f"{error:.0f}° off the planned direction" if not timeout else "fallback after 6 s"
                    self.log.append((tick, f"Giant Arrow towards {wanted:.0f}° ({text})"))

        # Plan the earthquakes once both abilities were used (or only the Dragon Duke is planned)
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
        """Return where the Dragon Duke landed: the point of his path that is furthest from the start within
        4 s after the ability."""
        if not self.duke_path:
            return self.plan["duke_cell"]
        limit = self.ticks["duke"] + ticks(4)
        points = [(x, y) for tick, x, y in self.duke_path if tick <= limit] or [self.duke_path[-1][1:]]
        return max(points, key=lambda point: math.dist(point, self.plan["duke_cell"]))


def describe_line(plan):
    text = (f"{plan['label']}: Dragon Duke {tuple(plan['duke_cell'])}, Archer Queen {tuple(plan['queen_cell'])} "
            f"(arrow {plan['queen_angle']:.0f}°), earthquake targets: {' / '.join(o['name'] for o in plan['quake_options'])}")
    if "opening_result" in plan:
        result = plan["opening_result"]
        text += f" -> {result['stars']} stars, {result['destruction']} %"
    return text


def _short_probe(engine, setup, base, ids, plan, until, quakes=False):
    """Play only the hero opening up to tick `until` and return the ids of the destroyed buildings.
    Earthquakes are used only with quakes=True and plan["quake_spot"]."""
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
    """Test arrow ticks for a line in probe battles and return the best ones.

    1. A probe without an arrow gives the baseline destroyed by the Dragon Duke.
    2. For every `step`-th tick up to `window` after the queen's deployment, the arrow is fired at that tick
       and the ADDITIONALLY destroyed buildings are measured.
    3. The `keep` best ticks by the value of these buildings are returned."""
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
        # The arrow hits nothing additional from this cell. Return the latest tick, so the cell stays usable.
        options.append({"tick": results[-1][0], "value": 0, "hits": []})
    return options


def base_corner_cell(base, direction):
    """Return the deployment cell at the outermost corner of the base in grid direction `direction`."""
    extreme = max((center(item) for item in base.buildings),
                  key=lambda point: (point[0] - base.center[0]) * direction[0] + (point[1] - base.center[1]) * direction[1])
    return base.nearest_cell(extreme)


def queen_cells_around(base, around, extra=(), radius=5, spacing=2, limit=6):
    """Return deployment cells around `around`, at least `spacing` apart, plus fixed extra cells."""
    chosen = [tuple(cell) for cell in extra]
    for cell in sorted((cell for cell in base.cells if math.dist(cell, around) <= radius),
                       key=lambda cell: math.dist(cell, around)):
        if len(chosen) >= limit + len(extra):
            break
        if all(math.dist(cell, other) >= spacing for other in chosen):
            chosen.append(cell)
    return chosen


def measure_opening(engine, setup, base, ids, plan, queen_cells, quake_names=(), workers=2, keep=4, must_cells=()):
    """Measure the complete opening of a line.
      1. The best arrow ticks for each queen cell (queen_options).
      2. For the best 3 (cell, tick) pairs: earthquakes on each valuable building near the line and on the
         targets named in the playbook.
    Returns the `keep` best variants and all variants: {queen_cell, queen_fire_tick, queen_hits, quake_spot,
    quake_name, value, destroyed}."""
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
    for cell in must_cells:             # always measure the playbook cell, even outside the best 3
        best_here = next((combo for combo in combos if tuple(combo["queen_cell"]) == tuple(cell)), None)
        if best_here is not None and best_here not in chosen:
            chosen.append(best_here)
    jobs = [(combo, target) for combo in chosen for target in targets]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        variants = list(pool.map(trial, jobs))
    variants.sort(key=lambda variant: variant["value"], reverse=True)
    return variants[:keep], variants


def describe_opening(variant):
    return (f"Archer Queen {tuple(variant['queen_cell'])}, arrow at {variant['queen_fire_tick'] / 62.5:.2f} s "
            f"(hits {', '.join(variant['queen_hits']) or '-'}), earthquakes on {variant['quake_name']} "
            f"-> value {variant['value']} ({', '.join(variant['destroyed'])})")

