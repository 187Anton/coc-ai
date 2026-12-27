#!/usr/bin/env python3
# Rule-based Lalo attack (version 6) that reacts to the running battle in step mode.
#
# Rules fire on observed events with tick accuracy (16 ms), never on fixed seconds.
#
#   Opening (hero_planner.HeroOpening): Dragon Duke at tick 0, Rocket Backpack once he is on the field,
#       Archer Queen in the same tick, Giant Arrow at the planned tick or direction, then 3 earthquakes.
#   R4  The hound goes to an air defense once the corner has no defense and no enemy hero left (or our
#       heroes are dead, or the maximum wait has passed). The attack side is chosen at that moment: the
#       balloons fly towards the side with less remaining air defense and enter from the other side.
#   R5  Main line: squads next to the corner, 1-2 per defense, with Grand Warden and Minion Prince; the
#       troop launcher follows shortly after.
#   R6  Ring squads: single squads on outer buildings ahead of the balloon front.
#   R7  Eternal Tome when the balloons lose more than X % health per second inside heavy splash range.
#   R8  Freeze on a multi Inferno, Firecracker Tower or Super Wizard Tower with enough balloons in range.
#   R9  Overgrowth hides buildings for a while. Mode 0: on a group of air defenses ahead of the balloons.
#       Mode 1: as a barrier behind the balloons, so that they can only continue in their direction.
#   R10 Poison: a) enemy heroes and clan castle troops near our heroes in the corner,
#               b) otherwise at least 3 clan castle troops near the balloons.
#   R11 Haste for a balloon cluster in range of an air sweeper or heavy splash, never twice on one spot.
#   R12 Cleanup with minions, archers and the remaining squads when few balloons are left.
#   R13 Totem next to a strong air defense just before the balloons come into range.
#   R14 Inferno Dragons behind the balloons.
#   R15 Guardian: freeze it near the balloons, otherwise place a totem behind it.
#   R16 A Spell Tower with balloons in range: totem at the Firecracker Tower, freeze on a multi Inferno.
#   R17 Second wave when the first one is almost dead.
#   R18 The Minion Prince ability is kept until few defenses are left.
#
# Each opening line is judged by a complete battle. The best lines enter a parameter search. Every battle
# is appended to <out>/dataset.jsonl.
#
# Usage (inside the engine environment, see docs/SETUP.md):
#     python experiments/lalo_live.py --random 40 --improve 80
#     ... --modifier legend_two
#     ... --layout data/bases/meine_basis_max.json --defense data/defenses/defense_anton.json
#     ... --levels data/armies/anton_levels.json   (own levels instead of maximum levels)
#     ... --duke-clock 12                          (always include the line with the Dragon Duke at 12 o'clock)

import argparse
import csv
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
from base_map import BUILDING_ID_OFFSET, BaseMap, cell_of, center, unit_vector
from engine_live import ENGINE_DIR, Engine, describe_defenses, guardian_types, ticks
from army_levels import apply_levels
from battle_modifiers import battle_modifiers
from hero_planner import (OBSERVE_EVERY, HeroOpening, base_corner_cell, describe_line, describe_opening,
                          measure_opening, queen_cells_around, queen_options)
from opening_lines import clock_direction, line_plan, line_plans

LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"
REPO = Path(__file__).resolve().parents[1]
ARMY = REPO / "data/armies/lalo_army.json"
BALLOON = 4_000_005                # single balloon (member of a balloon squad)
HERO_TYPES = range(28_000_000, 29_000_000)
SPELL_TOWER_RANGE = 6              # tiles, ESTIMATED, used when the game data has no range
POISON_RADIUS = 4                  # tiles, ESTIMATED
HASTE_MIN_DISTANCE = 5             # R11: minimum distance in tiles between two haste spells

# Search parameters: name -> (smallest, largest value). Integers.
PARAMETER_RANGES = {
    "plan_rank": (0, 2),           # which of the best opening lines (0 = best)
    "queen_choice": (0, 3),        # arrow: 0 = when she faces the center, 1-3 = tick measured in a probe battle
    "quake_choice": (0, 2),        # earthquake target of the line (0 = most valuable, 1 = second, ...)
    "quake_offset": (30, 100),     # ticks from the later ability to the first earthquake (62 = 1 s)
    "quake_spacing": (0, 20),      # ticks between the earthquakes
    "corner_radius": (8, 16),      # R4: corner = defenses this close (tiles) to the first building at the landing
    "corner_max_wait": (15, 50),   # R4: maximum seconds to wait for the corner after the earthquakes
    "extra_wait": (0, 20),         # R4: additional seconds after the corner is clear
    "opening_choice": (0, 3),      # playbook: which measured opening variant (0 = best or the playbook itself)
    "enemy_hero_radius": (10, 14), # R4: enemy heroes this close (tiles) to the corner must be dead first

    "poison_min": (2, 4),          # R10a: poison when this many enemies stand inside its radius
    "hound_target": (0, 1),        # R4: which LIVING air defense (0 = closest to the entry, 1 = second closest)
    "corner_squads": (0, 2),       # R4: squads on defenses left in the corner (1 per building)
    "main_offset": (0, 12),        # R5: distance in tiles between the main line and the corner along the ring
    "main_squads": (5, 8),         # R5: squads in the main line
    "squads_per_building": (1, 2), # R5: squads per defense in the main group
    "main_delay": (0, 120),        # R5: ticks after the hound
    "launcher_delay": (0, 120),    # R5: ticks from the main line to the troop launcher
    "ring_flip": (0, 1),           # 0 = towards the side with less air defense, 1 = the opposite direction
    "entry_side": (0, 1),          # 0 = enter on the OTHER side of the corner, 1 = in ring direction
    "hound_cross": (0, 1),         # 1 = hound from the other flank, across the base to the air defense
    "ring_spacing": (25, 90),      # R6: degrees between two ring squads
    "ring_lead": (5, 45),          # R6: ring squad when the front is this many degrees before its building
    "infdrag_delay": (3, 8),       # R14: seconds from the main line to the Inferno Dragons
    "totem_margin": (0, 4),        # R13/R15: totem when balloons are this many tiles OUTSIDE the range
    "tome_threshold": (5, 30),     # R7: tome at this % of balloon health lost per second
    "tome_splash": (1, 3),         # R7: ... with this many splash defenses having balloons in range
    "freeze_balloons": (2, 10),    # R8/R15: freeze when this many balloons are IN RANGE
    "overgrowth_mode": (0, 1),     # R9: 0 = group ahead of the balloons, 1 = barrier behind them
    "overgrowth_group": (2, 4),    # R9: minimum number of air defenses in the group
    "overgrowth_margin": (0, 4),   # R9: ... when the balloons are this many tiles outside their range
    "haste_cluster": (3, 10),      # R11: haste when this many balloons are in danger together
    "haste_gap": (2, 8),           # R11: ... at least this many seconds after the previous haste
    "wave2_balloons": (0, 8),      # R17: second wave when only this many balloons are alive (0 = no wave)
    "wave2_squads": (2, 5),        # R17: squads in the second wave
    "mp_last": (2, 10),            # R18: Minion Prince ability when only this many defenses are alive
    "cleanup_balloons": (0, 6),    # R12: cleanup when only this many balloons are alive
}

OVERGROWTH_RADIUS = 4           # tiles, ESTIMATED
TOTEM_TARGETS = {"Air Defense", "Inferno Tower", "Firecracker Tower", "Super Wizard Tower", "Wizard Tower"}


def clock(point, middle):
    """Return the direction of a point from the center as a clock time on the screen, for example "7:30"."""
    dx, dy = point[0] - middle[0], point[1] - middle[1]
    hours = math.degrees(math.atan2(dx - dy, -(dx + dy))) % 360 / 30    # isometric view as in viewer.js
    whole = int(hours) or 12
    return f"{whole}:{int((hours - int(hours)) * 60) // 15 * 15:02d}"


class LaloController:
    """Plays one battle by the rules listed above."""

    def __init__(self, params, battle, base, ids, plans, guardians):
        self.p, self.battle, self.base, self.ids = params, battle, base, ids
        self.plan = dict(plans[params["plan_rank"] % len(plans)], ids=ids,
                         quake_offset=params["quake_offset"], quake_spacing=params["quake_spacing"])
        openings = self.plan.get("openings") or []
        if openings:
            # Playbook: a completely measured opening variant (queen cell, arrow tick and earthquake target)
            variant = openings[params.get("opening_choice", 0) % len(openings)]
            self.plan.update(queen_cell=variant["queen_cell"], queen_fire_tick=variant["queen_fire_tick"],
                             queen_hits=variant["queen_hits"], quake_spot=variant["quake_spot"],
                             quake_options=None)
            self.plan.pop("queen_angle", None)
        arrows = [] if openings else (self.plan.get("queen_options") or [])
        if params.get("queen_choice", 0) > 0 and arrows:
            # Arrow at the exact tick whose hits were measured in a probe battle
            arrow = arrows[(params["queen_choice"] - 1) % len(arrows)]
            self.plan["queen_fire_tick"] = arrow["tick"]
            self.plan["queen_hits"] = arrow["hits"]
            self.plan.pop("queen_angle", None)
        options = self.plan.get("quake_options")
        if options:                   # the search chooses the earthquake target on the line
            choice = options[params.get("quake_choice", 0) % len(options)]
            self.plan["quake_spot"] = choice["spot"]
        self.guardians = guardians
        # Lava Hound or Ice Hound, whichever the army contains
        self.hound = next((name for name in ids if "Hound" in name), None)
        self.log = []                 # what happened when
        self.scheduled = []           # planned actions: (tick, function, name)
        self.done = set()             # one-time rules that already fired
        self.balloon_history = []     # (tick, balloon health) for the tome
        self.start_ids = {actor["id"] for actor in battle.state.get("actors", [])}
        self.opening = HeroOpening(battle, base, self.plan, self.start_ids, self.log)
        # The corner cleared by the heroes is measured from the first building at the landing point. The
        # landing point itself lies at the map edge, where a small radius contains no buildings.
        self.landing = tuple(self.plan["duke_landing"])
        self.corner_anchor = center(base.nearest_building(self.landing))
        self.corner = [item for item in base.buildings if base.is_defense(item)
                       and math.dist(center(item), self.corner_anchor) <= params["corner_radius"]]
        # Direction and entry depend on what the heroes destroyed, so choose_side replaces these placeholders
        # once the corner is clear.
        self.corner_cell = base.nearest_cell(self.landing)
        self.ring_sign = 1
        self.entry = self.corner_cell
        self.entry_angle = base.ring_angle(self.entry)
        self.ring_targets = []
        self.corner_free_tick = None  # R4: first tick with a clear corner
        self.freeze_targets = [item for item in base.buildings
                               if item["name"] in ("Firecracker Tower", "Super Wizard Tower") or base.is_multi_inferno(item)]
        self.totem_targets = [item for item in base.buildings if item["name"] in TOTEM_TARGETS]
        self.squads_left = 16
        self.hastes_cast = 0
        self.totems_cast = 0
        self.freezes_cast = 0
        self.max_balloons_seen = 0
        self.main_tick = None
        self.front = 0.0              # R6/R11: progress of the balloon front along the ring (degrees)
        self.state = battle.state     # last observed state (for helpers such as _alive_buildings)
        self.overgrown = set()        # R9: buildings disabled by Overgrowth
        self.last_haste = -10_000     # R11: tick of the last haste spell
        self.haste_spots = []         # R11: positions of earlier haste spells

    # --- Helpers ----------------------------------------------------------------
    def _progress(self, point):
        """Return the progress (degrees, 0-360) of a point along the ring from the entry in ring direction."""
        difference = (self.base.ring_angle(point) - self.entry_angle) * self.ring_sign
        return math.degrees(difference) % 360

    def _alive(self, item, state):
        row = state["buildings"].get(BUILDING_ID_OFFSET + item["id"])
        return row is not None and row[1] > 0

    def _team(self, state, team):
        """Return the living units of a team (0 = attacker, 1 = defender), by start ids without team data."""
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
        # Fallback: a defending troop with very high health that is not a hero
        return actor["data_id"] not in HERO_TYPES and actor["max_hp"] >= 4000

    def _range(self, item):
        """Return the range of a defense in tiles (7 when the game data has none)."""
        return self.base.profiles.get(item["id"], {}).get("range") or 7

    def _is_heavy_splash(self, item):
        """Tell whether an air defense deals splash damage or is a multi Inferno."""
        profile = self.base.profiles.get(item["id"], {})
        return profile.get("air") and (profile.get("splash", 0) > 0 or self.base.is_multi_inferno(item))

    def _alive_buildings(self, defenses_only=False):
        state = self.state
        return [item for item in self.base.buildings if self._alive(item, state)
                and (not defenses_only or self.base.is_defense(item))]

    def _spread(self, kind, source, count, targets, per_target=1, anchor=None, radius=8):
        """Distribute count units, per_target each, over the deployment cells closest to different targets.
        With an anchor, only cells within radius tiles of it are used, so the group stays on its side."""
        allowed = self.base.cells
        if anchor is not None:
            allowed = [cell for cell in self.base.cells if math.dist(cell, anchor) <= radius] or [anchor]
        # One cell per target, at least 2 tiles apart, so that the groups attack different buildings and
        # are not hit together by splash damage.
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
        """Sum the remaining air threat within an arc of `width` degrees next to the corner in direction sign."""
        corner_angle = self.base.ring_angle(self.corner_cell)
        total = 0.0
        for item in self._alive_buildings(defenses_only=True):
            difference = math.degrees((self.base.ring_angle(center(item)) - corner_angle) * sign) % 360
            if 0 < difference <= width:
                total += self.base.air_threat(item)
        return total

    def choose_side(self, state):
        """Choose direction and entry once the corner is clear.
        - The balloons fly towards the side with less remaining air defense.
        - With entry_side 0 they enter on the OTHER side and pass through the cleared corner. With
          entry_side 1 they enter next to the corner in ring direction."""
        p, base = self.p, self.base
        open_sign = 1 if self._arc_threat(1, state) <= self._arc_threat(-1, state) else -1
        self.ring_sign = open_sign if p["ring_flip"] == 0 else -open_sign
        angle = base.ring_angle(self.corner_cell)
        tangent = (-math.sin(angle) * self.ring_sign, math.cos(angle) * self.ring_sign)
        side = -1 if p["entry_side"] == 0 else 1
        self.entry = base.nearest_cell((self.corner_cell[0] + side * p["main_offset"] * tangent[0],
                                        self.corner_cell[1] + side * p["main_offset"] * tangent[1]))
        # The other flank of the corner, for a hound that crosses the base
        self.far_flank = base.nearest_cell((self.corner_cell[0] - side * p["main_offset"] * tangent[0],
                                            self.corner_cell[1] - side * p["main_offset"] * tangent[1]))
        self.entry_angle = base.ring_angle(self.entry)
        # R6: outer buildings outside the corner, sorted along the ring and at least ring_spacing apart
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
        self.log.append((self.battle.tick, f"Side chosen: entry at {clock(self.entry, base.center)} o'clock {self.entry}, "
                                           f"balloons move towards {clock(ahead, base.center)} o'clock "
                                           f"({'open side' if p['ring_flip'] == 0 else 'reversed'})"))

    # --- Main loop ----------------------------------------------------------------
    def run(self):
        battle = self.battle
        self.opening.start()
        state = battle.state
        last_destruction, last_change = 0, 0
        while not battle.finished():
            # Next tick: 8 ticks ahead or at the next scheduled action (the same grid as in the probe battle)
            target = battle.tick + OBSERVE_EVERY
            planned = [tick for tick, _, _ in self.scheduled]
            if self.opening.next_tick() is not None:
                planned.append(self.opening.next_tick())
            if planned:
                target = min(target, min(planned))
            state = battle.step_to(max(target, battle.tick + 1))
            self.opening.update(state)
            due = [entry for entry in self.scheduled if entry[0] <= battle.tick]
            self.scheduled = [entry for entry in self.scheduled if entry[0] > battle.tick]
            for _, action, name in due:
                action()
                self.log.append((battle.tick, name))
            self.apply_rules(state)
            # Stop when everything has been used and nothing changed for 10 s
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

        # R10a: poison where most enemies (heroes and clan castle troops) stand near our heroes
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
                self._spell("Poison", best_spot, f"Poison on {best_count} enemies in the corner "
                                                 f"({heroes_hit} heroes, {best_count - heroes_hit} troops)")
                done.add("poison")

        # R4: the corner is clear when no defense and no enemy hero is left. Then the side is chosen, the
        # hound goes to an air defense and the main line follows.
        if "hound" not in done and quakes_tick is not None and tick > quakes_tick:
            corner_left = [item for item in self.corner if self._alive(item, state)]
            hero_left = [enemy for enemy in enemies if enemy["data_id"] in HERO_TYPES
                         and math.dist((enemy["x"], enemy["y"]), self.corner_anchor) <= p["enemy_hero_radius"]]
            heroes_dead = not our_heroes
            waited_out = tick > quakes_tick + ticks(p["corner_max_wait"])
            if not corner_left and not hero_left and self.corner_free_tick is None:
                self.corner_free_tick = tick
                self.log.append((tick, f"Corner clear, waiting another {p.get('extra_wait', 0)} s"))
            buffer_done = (self.corner_free_tick is not None
                           and tick >= self.corner_free_tick + ticks(p.get("extra_wait", 0)))
            if buffer_done or heroes_dead or waited_out:
                reason = ("corner clear" if not corner_left and not hero_left else "our heroes are dead" if heroes_dead
                          else f"maximum wait, {len(corner_left)} defenses and "
                               f"{len(hero_left)} enemy heroes left in the corner")
                done.add("hound")
                self.choose_side(state)
                # One squad per defense left in the corner opens the funnel completely
                leftovers = corner_left[:p["corner_squads"]]
                if leftovers and self.squads_left >= len(leftovers):
                    self._spread("squad", self.ids["Balloon Squad"], len(leftovers), leftovers)
                    self.squads_left -= len(leftovers)
                    self.log.append((tick, f"{len(leftovers)} squad(s) on the rest of the corner: "
                                           f"{', '.join(item['name'] for item in leftovers)}"))
                # hound_cross 0: deploy within 6 tiles of the entry.
                # hound_cross 1: deploy on the other flank, so that the hound crosses the base and triggers
                #                air traps on its way.
                air_defenses = sorted((item for item in self._alive_buildings() if item["name"] == "Air Defense"),
                                      key=lambda item: math.dist(center(item), self.entry))
                if air_defenses and self.hound:
                    target = air_defenses[min(p["hound_target"], len(air_defenses) - 1)]
                    origin = self.far_flank if p["hound_cross"] else self.entry
                    near = [cell for cell in self.base.cells if math.dist(cell, origin) <= 6] or [origin]
                    cell = min(near, key=lambda cell: math.dist(cell, center(target)))
                    battle.deploy("troop", self.ids[self.hound], *cell)
                    self.log.append((tick, f"{self.hound} on {target['name']} at {cell} "
                                           f"({'across from the other flank, ' if p['hound_cross'] else ''}{reason})"))
                else:
                    self.log.append((tick, f"No hound or no air defense ({reason})"))
                self._schedule(tick + p["main_delay"] + 1, self.deploy_main_line, "Main line")

        if not main:
            return

        # Progress of the leading balloons along the ring. Balloons near the center are ignored because
        # their angle jumps, and so are outliers in the wrong direction (> 300 degrees). The front grows by
        # at most 2 degrees per step, so one jump cannot release all ring squads and haste spells at once.
        progresses = [self._progress((actor["x"], actor["y"])) for actor in balloons
                      if math.dist((actor["x"], actor["y"]), self.base.center) >= 0.35 * self.base.radius]
        leading = max((value for value in progresses if value < 300), default=self.front)
        self.front = max(self.front, min(leading, self.front + 2))
        front = self.front
        middle = ((sum(a["x"] for a in balloons) / len(balloons), sum(a["y"] for a in balloons) / len(balloons))
                  if balloons else None)

        # R6: ring squads on outer buildings ahead of the front
        while self.ring_targets and self.squads_left > 0 and balloons:
            target = self.ring_targets[0]
            if front < self._progress(center(target)) - p["ring_lead"]:
                break
            self.ring_targets.pop(0)
            if self._alive(target, state):
                cell = self.base.nearest_cell(center(target))
                battle.deploy("squad", self.ids["Balloon Squad"], *cell)
                self.squads_left -= 1
                self.log.append((tick, f"Ring squad on {target['name']} ({self._progress(center(target)):.0f}°)"))

        # R7: tome under heavy splash damage
        if balloons:
            total = sum(actor["hp"] for actor in balloons)
            maximum = sum(actor["max_hp"] for actor in balloons) or 1
            self.balloon_history.append((tick, total))
            old = [hp for old_tick, hp in self.balloon_history if old_tick <= tick - 62]
            loss = (old[-1] - total) / maximum * 100 if old else 0
            # Splash defenses that currently have balloons in range
            splash_on_balloons = [item for item in self._alive_buildings(defenses_only=True)
                                  if self._is_heavy_splash(item) and item["id"] not in self.overgrown
                                  and f"freeze-{item['id']}" not in done
                                  and any(math.dist((a["x"], a["y"]), center(item)) <= self._range(item) for a in balloons)]
            # A guardian near the balloons counts as one more splash defense
            guardian_close = any(self._is_guardian(enemy) and any(
                math.dist((enemy["x"], enemy["y"]), (a["x"], a["y"])) <= 6 for a in balloons) for enemy in enemies)
            splash_count = len(splash_on_balloons) + (1 if guardian_close else 0)
            if "tome" not in done and loss >= p["tome_threshold"] and splash_count >= p["tome_splash"]:
                battle.ability("Grand Warden")
                done.add("tome")
                self.log.append((tick, f"Eternal Tome ({loss:.0f} %/s lost, splash damage from "
                                       f"{', '.join(item['name'] for item in splash_on_balloons)})"))

        # R9: Overgrowth, see the modes in the header
        if middle and "overgrowth" not in done:
            dangerous = [item for item in self._alive_buildings(defenses_only=True)
                         if self.base.air_threat(item) > 0 and f"freeze-{item['id']}" not in done]
            if p["overgrowth_mode"] == 1:
                # Behind the balloons: more than 270 degrees along the ring, against their direction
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
                kind = "barrier behind the balloons" if p["overgrowth_mode"] == 1 else "group ahead of the balloons"
                self._spell("Overgrowth", spot, f"Overgrowth ({kind}) on {', '.join(g['name'] for g in group)}")
                done.add("overgrowth")
                self.overgrown = {g["id"] for g in group}

        # R16: a Spell Tower with rage activates when balloons enter its range and strengthens the defenses
        # around it. The Firecracker Tower gets a totem and the multi Inferno a freeze.
        if balloons and "spell-tower" not in done:
            towers = [item for item in self._alive_buildings() if item["name"] == "Spell Tower"
                      and any(math.dist((a["x"], a["y"]), center(item)) <=
                              (self.base.profiles.get(item["id"], {}).get("range") or SPELL_TOWER_RANGE)
                              for a in balloons)]
            if towers:
                done.add("spell-tower")
                tower = center(towers[0])
                self.log.append((tick, "Spell Tower activates (balloons in range)"))
                crackers = [item for item in self._alive_buildings() if item["name"] == "Firecracker Tower"
                            and math.dist(center(item), tower) <= 14 and f"totem-{item['id']}" not in done]
                if crackers and self.totems_cast < 2:
                    item = min(crackers, key=lambda item: math.dist(center(item), tower))
                    cx, cy = center(item)
                    dx, dy = unit_vector(middle[0] - cx, middle[1] - cy)
                    self._spell("Totem Spell", (cx + 2 * dx, cy + 2 * dy), f"Totem at {item['name']} (Spell Tower)")
                    done.add(f"totem-{item['id']}")
                    self.totems_cast += 1
                infernos = [item for item in self._alive_buildings() if self.base.is_multi_inferno(item)
                            and item["id"] not in self.overgrown and f"freeze-{item['id']}" not in done
                            and math.dist(center(item), tower) <= 14]
                if infernos and self.freezes_cast < 3:
                    item = min(infernos, key=lambda item: math.dist(center(item), middle))
                    self._spell("Freeze", center(item), "Freeze on multi Inferno (Spell Tower)")
                    done.add(f"freeze-{item['id']}")
                    self.freezes_cast += 1

        # R15: freeze a guardian near the balloons, otherwise place a totem BEHIND it
        for guardian in (enemy for enemy in enemies if self._is_guardian(enemy)):
            position = (guardian["x"], guardian["y"])
            close = sum(1 for actor in balloons if math.dist((actor["x"], actor["y"]), position) < 6)
            key = f"guardian-freeze-{guardian['id']}"
            if close >= p["freeze_balloons"] and key not in done and self.freezes_cast < 3:
                self._spell("Freeze", position, "Freeze on the guardian")
                done.add(key)
                self.freezes_cast += 1
            elif middle and self.totems_cast < 2 and f"guardian-totem-{guardian['id']}" not in done \
                    and math.dist(position, middle) <= 6 + p["totem_margin"]:
                away = unit_vector(position[0] - middle[0], position[1] - middle[1])
                self._spell("Totem Spell", (position[0] + 3 * away[0], position[1] + 3 * away[1]),
                            "Totem behind the guardian")
                done.add(f"guardian-totem-{guardian['id']}")
                self.totems_cast += 1

        # R8: freeze a multi Inferno, Firecracker Tower or Super Wizard Tower with enough balloons in range
        if balloons and self.freezes_cast < 3:
            for item in self.freeze_targets:
                key = f"freeze-{item['id']}"
                if key in done or not self._alive(item, state) or item["id"] in self.overgrown:
                    continue
                reach = self._range(item)
                close = sum(1 for actor in balloons if math.dist((actor["x"], actor["y"]), center(item)) <= reach)
                if close >= p["freeze_balloons"]:
                    self._spell("Freeze", center(item), f"Freeze on {item['name']} ({close} balloons in range)")
                    done.add(key)
                    self.freezes_cast += 1
                    break

        # R10b: poison on clan castle troops near the balloons, unless it was used for heroes
        if balloons and "poison" not in done:
            troops = [enemy for enemy in enemies if enemy["data_id"] not in HERO_TYPES and not self._is_guardian(enemy)]
            near = [enemy for enemy in troops
                    if min(math.dist((enemy["x"], enemy["y"]), (b["x"], b["y"])) for b in balloons) < 5]
            if len(near) >= 3:
                spot = (sum(e["x"] for e in near) / len(near), sum(e["y"] for e in near) / len(near))
                self._spell("Poison", spot, "Poison on clan castle troops")
                done.add("poison")

        # R11: haste for at least haste_cluster balloons in range of an air sweeper or heavy splash damage
        if (balloons and self.hastes_cast < 4 and tick - self.last_haste >= ticks(p["haste_gap"])
                and tick > self.main_tick + ticks(1)):           # not directly at deployment
            danger = [item for item in self._alive_buildings(defenses_only=True)
                      if item["id"] not in self.overgrown and f"freeze-{item['id']}" not in done
                      and (item["name"] == "Air Sweeper" or self._is_heavy_splash(item))]
            for item in danger:
                if f"haste-{item['id']}" in done:
                    continue
                inside = [a for a in balloons if math.dist((a["x"], a["y"]), center(item)) <= self._range(item)]
                if len(inside) < p["haste_cluster"]:
                    continue
                spot = (sum(a["x"] for a in inside) / len(inside), sum(a["y"] for a in inside) / len(inside))
                # 2 tiles ahead of the balloons, towards the building
                step = unit_vector(center(item)[0] - spot[0], center(item)[1] - spot[1])
                spot = (spot[0] + 2 * step[0], spot[1] + 2 * step[1])
                if any(math.dist(spot, old) < HASTE_MIN_DISTANCE for old in self.haste_spots):
                    continue
                self.hastes_cast += 1
                self.last_haste = tick
                self.haste_spots.append(spot)
                done.add(f"haste-{item['id']}")
                self._spell("Haste", spot, f"Haste {self.hastes_cast} ({len(inside)} balloons at {item['name']})")
                break

        # R17: second wave through the side cleared by the first one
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
                self.log.append((tick, f"Second wave: {count} squads on "
                                       f"{', '.join(item['name'] for item in targets)}, cells {cells}"))

        # R18: keep the Minion Prince ability for the last defenses
        if "mp" not in done and balloons and any(a["data_id"] == 28_000_006 for a in ours):
            if len(self._alive_buildings(defenses_only=True)) <= p["mp_last"]:
                battle.ability("Minion Prince")
                done.add("mp")
                self.log.append((tick, "Minion Prince ability (final phase)"))

        # R13: totem next to a strong air defense before the balloons come into range
        if balloons and self.totems_cast < 2:
            for item in self.totem_targets:
                if f"totem-{item['id']}" in done or f"freeze-{item['id']}" in done or not self._alive(item, state):
                    continue
                nearest = min(balloons, key=lambda actor: math.dist((actor["x"], actor["y"]), center(item)))
                if math.dist((nearest["x"], nearest["y"]), center(item)) <= self._range(item) + p["totem_margin"]:
                    cx, cy = center(item)
                    dx, dy = unit_vector(nearest["x"] - cx, nearest["y"] - cy)
                    self._spell("Totem Spell", (cx + 2 * dx, cy + 2 * dy), f"Totem next to {item['name']}")
                    done.add(f"totem-{item['id']}")
                    self.totems_cast += 1
                    break

        # R12: cleanup, at the earliest 5 s after the main line and only after balloons were on the field
        self.max_balloons_seen = max(self.max_balloons_seen, len(balloons))
        if "cleanup" not in done and self.max_balloons_seen > 0 and tick > self.main_tick + ticks(5):
            if len(balloons) <= p["cleanup_balloons"] or (self.squads_left == 0 and tick > ticks(60)):
                # Distributed over the remaining buildings, starting with those closest to a deployment cell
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
                self.log.append((tick, f"Cleanup spread over {min(len(remaining), 7)} buildings"))

    def deploy_main_line(self):
        """R5: deploy the main line at the entry, together with Grand Warden and Minion Prince.
        The targets are the living defenses closest to the entry, because balloons only attack defenses."""
        count = min(self.p["main_squads"], self.squads_left)
        per = self.p["squads_per_building"]

        targets = sorted(self._alive_buildings(defenses_only=True),
                         key=lambda item: math.dist(center(item), self.entry))[:math.ceil(count / per)]
        cells = self._spread("squad", self.ids["Balloon Squad"], count, targets, per_target=per,
                             anchor=self.entry, radius=8)
        self.squads_left -= count
        self.log.append((self.battle.tick, f"Main group: {count} squads on {len(targets)} defenses "
                                           f"({', '.join(item['name'] for item in targets)}), cells {cells}"))
        self.battle.deploy("hero", "Grand Warden", *self.entry)
        self.battle.deploy("hero", "Minion Prince", *self.entry)
        self.main_tick = self.battle.tick
        self.done.add("main")
        self._schedule(self.battle.tick + self.p["launcher_delay"] + 1,
                       lambda: self.battle.deploy("siege", self.ids["Air Troop Launcher"], *self.entry),
                       "Troop launcher (clan castle)")
        # R14: Inferno Dragons a few seconds later, slightly further along the ring
        tangent = (-math.sin(self.entry_angle) * self.ring_sign, math.cos(self.entry_angle) * self.ring_sign)
        spot = self.base.nearest_cell((self.entry[0] + 4 * tangent[0], self.entry[1] + 4 * tangent[1]))

        def dragons():
            # Each dragon gets a different building near this point
            targets = sorted(self._alive_buildings(), key=lambda item: math.dist(center(item), spot))[:3]
            cells = self._spread("troop", self.ids["Inferno Dragon"], 3, targets, anchor=spot, radius=6)
            self.log.append((self.battle.tick, f"Inferno Dragons at {cells}"))

        self._schedule(self.battle.tick + ticks(self.p["infdrag_delay"]), dragons, "Inferno Dragons")


# ---------------------------------------------------------------------------
# Battle and search
# ---------------------------------------------------------------------------

def play(engine, setup, base, ids, plans, guardians, params, record=False):
    """Play one battle and return (result, log). With record=True the result includes the Playground recording."""
    with engine.battle(setup) as battle:
        controller = LaloController(params, battle, base, ids, plans, guardians)
        try:
            state = controller.run()
        except Exception as error:          # one invalid command must not stop the whole search
            return {"stars": 0, "destruction": 0, "tick": battle.tick, "error": str(error)}, controller.log
        result = {"stars": state["stars"], "destruction": state["destruction"], "tick": battle.tick}
        if record:
            result["recording"] = battle.recording()
        return result, controller.log


def build_playbook(playbook, engine, setup, base, ids, workers):
    """Turn a playbook into measured opening lines and narrow parameter ranges around its values.

    playbook["opening"]: duke_clock (clock time), duke_clock_neighbors (for example [-0.5, 0.5]),
                         queen ("corner" = outermost corner at the landing side), quake_targets (building names)
    playbook["params"]:  {name: [value, allowed deviation]}
    Returns (plans, center, ranges). plans[0] is the line from the playbook."""
    opening = playbook["opening"]
    clocks = [opening["duke_clock"]] + [opening["duke_clock"] + step for step in opening.get("duke_clock_neighbors", [])]
    plans = []
    for number, hours in enumerate(clocks):
        direction = clock_direction(hours)
        label = "Playbook" if number == 0 else "Neighboring line"
        plan = line_plan(base, direction, label=f"{label}: Dragon Duke from {hours:g} o'clock")
        corner = base_corner_cell(base, (-direction[0], -direction[1])) if opening.get("queen") == "corner" else None
        cells = queen_cells_around(base, plan["queen_cell"], extra=[corner] if corner else [])
        started = time.perf_counter()
        best, everything = measure_opening(engine, setup, base, ids, plan, cells,
                                           quake_names=opening.get("quake_targets", []), workers=workers,
                                           must_cells=[corner] if corner else [])
        # Variant 0 is the playbook itself: queen in the corner and the best requested earthquake target
        wished = [variant for variant in everything
                  if (corner is None or tuple(variant["queen_cell"]) == tuple(corner))
                  and (not opening.get("quake_targets") or variant["quake_name"] in opening["quake_targets"])]
        if number == 0 and not wished:
            print("  WARNING: The playbook variant (queen in the corner, requested earthquakes) could not be measured")
        variants = ([wished[0]] if wished else []) + [variant for variant in best if not wished or variant is not wished[0]]
        plan["openings"] = variants[:4]
        plans.append(plan)
        print(f"  {plan['label']}: opening measured in {time.perf_counter() - started:.0f} s "
              f"({len(everything)} probes with earthquakes)")
        for index, variant in enumerate(plan["openings"]):
            tag = "Playbook" if index == 0 and wished else f"Variant {index}"
            print(f"      {tag} (opening_choice {index}): {describe_opening(variant)}")
    center = {name: (low + high) // 2 for name, (low, high) in PARAMETER_RANGES.items()}
    # Parameters that the playbook does not name stay fixed at the center of their range
    ranges = {name: (value, value) for name, value in center.items()}
    for name, (value, deviation) in playbook.get("params", {}).items():
        if name not in PARAMETER_RANGES:
            raise SystemExit(f"Playbook: unknown parameter '{name}'. Available: {sorted(PARAMETER_RANGES)}")
        low, high = PARAMETER_RANGES[name]
        center[name] = min(high, max(low, value))
        ranges[name] = (max(low, value - deviation), min(high, value + deviation))
    center.update(plan_rank=0, opening_choice=0)
    ranges.update(plan_rank=(0, len(plans) - 1), opening_choice=(0, 3))
    return plans, center, ranges


def base_fingerprint(scene):
    """Return a short identifier derived from building names, positions and levels."""
    rows = sorted((item["name"], item["x"], item["y"], item.get("level")) for item in scene["objects"])
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]


def save_base_snapshot(folder, scene, fingerprint):
    """Store the base once, so that the dataset stays readable without its layout file."""
    folder.mkdir(exist_ok=True)
    path = folder / f"{fingerprint}.json"
    if not path.exists():
        objects = [{key: item.get(key) for key in ("id", "name", "kind", "x", "y", "width", "height", "level")}
                   | {"defense": (item.get("defense") or {}).get("initial")} for item in scene["objects"]]
        path.write_text(json.dumps({"fingerprint": fingerprint, "objects": objects}), encoding="utf-8")


def score(result):
    """Rank by stars, then destruction, then time (as in archive/simulator.py)."""
    time_bonus = round(99 * max(0.0, 1 - result["tick"] / ticks(180)))
    return result["stars"] * 10_000 + result["destruction"] * 100 + time_bonus


def main():
    parser = argparse.ArgumentParser(description="Rule-based Lalo attack with hero planner and parameter search")
    parser.add_argument("--random", type=int, default=30)
    parser.add_argument("--improve", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=REPO / "results/lalo_live")
    parser.add_argument("--params", help="no search: play only these parameters (JSON text)")
    parser.add_argument("--replan", action="store_true", help="replay the opening lines instead of loading line_plans*.json")
    parser.add_argument("--playbook", type=Path,
                        help="playbook JSON with a given plan as the start of a narrow search")
    parser.add_argument("--lines", type=int, default=24, help="number of opening lines (angles) around the base")
    parser.add_argument("--duke-clock", type=float, nargs="*", default=[],
                        help="always include these lines: Dragon Duke start as a clock time on the screen, for example 12")
    parser.add_argument("--layout", type=Path, default=LAYOUT,
                        help="base: an engine example or a layout from the editor (for example *_max.json)")
    parser.add_argument("--modifier", default="none",
                        choices=["none", "hard_mode", "legend_one", "legend_two", "legend_three"],
                        help="legend league modifier of the engine, for example legend_two")
    parser.add_argument("--army", type=Path, default=ARMY, help="army file (default: lalo_army.json)")
    parser.add_argument("--levels", type=Path,
                        help="own levels, for example anton_levels.json ({\"Dragon Duke\": 25, ...}), default: maximum")
    parser.add_argument("--defense", type=Path,
                        help="defense settings (defense_spec.py) or an export of the Playground: Inferno modes, "
                             "guardian, hero banners")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    layout = json.loads(args.layout.read_bytes())
    army = json.loads(args.army.read_bytes())
    with Engine(workers=args.workers) as engine:
        if args.levels:
            army = apply_levels(army, json.loads(args.levels.read_bytes()), engine.library.catalogue())
            print(f"Applied own levels from {args.levels.name}")
        modifier = None if args.modifier == "none" else args.modifier
        profiles = json.loads(args.defense.read_bytes()) if args.defense else None
        setup = engine.prepare(layout, army, th=19, mode="max", modifier=modifier, defense_profiles=profiles)
        # Shows how the simulation configures Infernos, guardian and hero banners
        print("Defense" + (" (from " + args.defense.name + "):" if args.defense else
                                " (NOT configured, chosen randomly by the engine):"))
        for line in describe_defenses(setup["scene"]):
            print("  " + line)
        if modifier:
            print(f"Modifier {modifier}: {battle_modifiers()[modifier]}")
        names = {row["id"]: row["name"] for group in ("units", "squads", "spells", "sieges")
                 for row in engine.library.catalogue()["groups"][group]}
        ids = {names[row["id"]]: row["id"] for group in ("units", "squads", "spells", "sieges")
               for row in setup["army"][group]}
        base = BaseMap(setup["scene"])
        guardians = guardian_types()
        print(f"Base: {len(base.buildings)} buildings, {len(base.cells)} deployment cells, "
              f"{len(guardians)} known guardian types")

        # Every battle becomes one line in dataset.jsonl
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

        # --- 1. Choose the opening: each line is played as a COMPLETE battle ---
        # One line per angle, all with the same central parameters. The best lines enter the search.
        # Results are cached per base, modifier, defense and levels (recompute with --replan).
        base_name = "" if args.layout == LAYOUT else f"_{args.layout.stem}"
        for extra in (args.defense, args.levels):
            if extra:
                base_name += f"_{extra.stem}"
        clocks = "".join(f"_{hours:g}h" for hours in args.duke_clock)
        plan_file = args.out / f"line_plans_v3{base_name}{'_' + modifier if modifier else ''}{clocks}.json"
        default = {name: (low + high) // 2 for name, (low, high) in PARAMETER_RANGES.items()}
        default["quake_choice"] = 0   # compare the lines with their most valuable earthquake target
        playbook_center = None
        if args.playbook:
            # The playbook is the starting point of a search in small steps around it
            print(f"Playbook {args.playbook.name}: measuring the complete opening ...")
            plans, playbook_center, narrow = build_playbook(json.loads(args.playbook.read_bytes()), engine, setup,
                                                            base, ids, args.workers)
            PARAMETER_RANGES.update(narrow)
        elif plan_file.exists() and not args.replan:
            plans = json.loads(plan_file.read_text(encoding="utf-8"))
            print(f"Opening lines loaded from {plan_file} (recompute with --replan)")
        else:
            candidates = line_plans(base, sectors=args.lines, extra_clocks=args.duke_clock)
            print(f"Opening: {len(candidates)} lines, each as a complete battle ...")
            started = time.perf_counter()

            def try_line(index):
                params = dict(default, plan_rank=index)
                result, log = play(engine, setup, base, ids, candidates, guardians, params)
                return index, params, result, log

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for index, params, result, log in pool.map(try_line, range(len(candidates))):
                    candidates[index]["opening_result"] = {key: result[key] for key in ("stars", "destruction", "tick")}
                    candidates[index]["opening_score"] = score(result)
                    # The German phase names in this file are serialized values of existing datasets.
                    record("auftakt", params, candidates[index], result, log)
            # Requested lines always stay, followed by the best ones
            ranked = sorted(candidates, key=lambda plan: plan["opening_score"], reverse=True)
            forced = [plan for plan in candidates if plan["label"].startswith("Requested")]
            plans = (forced + [plan for plan in ranked if plan not in forced])[:max(3, len(forced) + 2)]
            plan_file.write_text(json.dumps(plans, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Opening: {len(candidates)} battles in {time.perf_counter() - started:.0f} s. All lines:")
            for plan in ranked:
                print(f"    {describe_line(plan)}")
            # Measure arrow ticks for the selected lines in probe battles with heroes only
            started = time.perf_counter()
            for plan in plans:
                plan["queen_options"] = queen_options(engine, setup, base, ids, plan, workers=args.workers)
            print(f"Arrow ticks measured in {time.perf_counter() - started:.0f} s")
            plan_file.write_text(json.dumps(plans, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Lines for the search (plan_rank 0, 1, 2 ...):")
        for rank, plan in enumerate([] if playbook_center else plans):
            print(f"  Plan {rank}: {describe_line(plan)}")
            for number, arrow in enumerate(plan.get("queen_options", []), 1):
                print(f"      Arrow {number} (queen_choice {number}): tick {arrow['tick']} = {arrow['tick'] / 62.5:.2f} s"
                      f" -> additional hits: {', '.join(arrow['hits']) or '-'} (value {arrow['value']})")
        if not playbook_center:
            PARAMETER_RANGES["plan_rank"] = (0, len(plans) - 1)

        # --- 2. Parameter search for the rest of the attack ---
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
                        print(f"  Battle error: {result['error']}")
                    if best is None or score(result) > score(best[1]):
                        best = (params, result, log)
                        print(f"  [{phase} {len(history)}] new best: {result['stars']} stars, "
                              f"{result['destruction']} %, score {score(result)}")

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
            # Reference: the unchanged playbook shows whether the simulator reproduces the original attack
            run_batch([dict(playbook_center)], "drehbuch")
            check = history[-1][2]
            print(f"\n  REFERENCE (unchanged playbook): {check['stars']} stars, {check['destruction']} %\n")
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
        # Replay the best attack (deterministic) and save its recording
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
    print(f"\nDone: {len(history)} battles in {elapsed:.0f} s ({elapsed / len(history):.2f} s per battle)")
    print(f"Best attack: {result['stars']} stars, {result['destruction']} % (plan {params['plan_rank']})")
    print("Timeline of the best attack:")
    for tick, text in log:
        print(f"  {tick / 62.5:6.2f} s (tick {tick:5}): {text}")
    print("Parameters:", json.dumps(params))
    print(f"Recording for the Playground: {args.out / 'best_replay.json'}")
    print(f"Training data: {len(history)} battles appended to {args.out / 'dataset.jsonl'}")


if __name__ == "__main__":
    main()
