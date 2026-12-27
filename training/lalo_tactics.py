"""Multi3: zwei heuristische Lalo-Controller für Antons Armee, ohne Netzänderung."""
import math
from statistics import median

from lalo_env import MAP_SIZE, TROOP_KINDS
from base_map import BaseMap, HERO_TYPES, angle_between, center, line_distance
from engine_live import ANGLES
from opening_lines import facing, line_plans

DUKE, QUEEN, PRINCE, WARDEN = "Dragon Duke", "Archer Queen", "Minion Prince", "Grand Warden"
SQUAD = "Balloon Squad"
EXTRA = {"Air Sweeper", "Crafting Station", "Revenge Tower", "Spiky Tower",
         "Multi Archer Tower", "Spell Tower", "Town Hall"}


def delta(a, b):
    return a[0]-b[0], a[1]-b[1]


def point(a):
    return a["x"], a["y"]


def cone(item, pos, profiles):
    if item["name"] not in ("Firespitter", "Air Sweeper"):
        return False
    direction = (item.get("defense") or {}).get("initial")
    if direction not in ANGLES:
        return False
    angle = math.radians(ANGLES[direction])
    reach = profiles.get(item["id"], {}).get("range", 15)
    return (math.dist(center(item), pos) <= reach and
            angle_between((math.cos(angle), math.sin(angle)), delta(pos, center(item))) < 55)


def path_cost(entry, targets, middle, profiles):
    """Nächste fünf Ziele näherungsweise. Umwege, Abzweigungen und Gegenwind bestrafen."""
    here, remaining, cost = entry, list(targets), 0.
    for _ in range(min(5, len(remaining))):
        remaining.sort(key=lambda i: math.dist(center(i), here))
        goal = center(remaining[0])
        distance = math.dist(goal, here)
        if len(remaining) > 1:
            other = center(remaining[1])
            if math.dist(here, other) < distance + 2 and math.dist(goal, other) > 6:
                cost += 3
        cost += distance + 3 * sum(cone(i, goal, profiles) for i in remaining)
        remaining.pop(0)
        here = goal
    return cost + 2 * math.dist(here, middle)


def route_cost(entry, targets, base):
    """Approximate nearest-target route, with exposure and Town Hall progress.

    This is a geometric heuristic, not native target selection or a damage model.
    Only currently live, caller-supplied targets are considered.
    """
    remaining = list(targets)
    if not remaining:
        return 0.
    here = entry
    hall = next((center(i) for i in remaining if i["name"] == "Town Hall"), None)
    hall_distance = math.dist(here, hall) if hall else 0.
    strengths = {i["id"]: base.air_threat(i) for i in remaining}
    normalizer = median([v for v in strengths.values() if v > 0] or [1.])
    cost = 0.
    for _ in range(min(8, len(remaining))):
        remaining.sort(key=lambda i: (math.dist(center(i), here), i["id"]))
        target = remaining[0]
        goal = center(target)
        distance = math.dist(here, goal)
        # Sample the path, including the target, where the group must spend time.
        points = [tuple(a+(b-a)*f for a,b in zip(here, goal)) for f in (.25, .5, .75, 1.)]
        exposure = 0.
        for pos in points:
            for i in remaining:
                profile = base.profiles.get(i["id"], {})
                d = math.dist(center(i), pos)
                if strengths[i["id"]] and profile.get("min", 0) <= d <= profile.get("range", 0):
                    # Keep extreme profile values from overwhelming every other term.
                    exposure += min(5., strengths[i["id"]]/normalizer)
                if cone(i, pos, base.profiles):
                    exposure += 1.
        cost += distance + .35 * (distance + 3.) * exposure / len(points)
        if len(remaining) > 1:
            other = center(remaining[1])
            if math.dist(here, other) < distance + 2 and math.dist(goal, other) > 6:
                cost += 3.
        remaining.pop(0)
        here = goal
        if hall:
            hall_distance = min(hall_distance, math.dist(here, hall))
    # Prefer routes approaching the still-standing Hall; do not assume it falls.
    return cost + 1.5 * hall_distance


class Layout:
    def __init__(self, env, *, diagnostic_full=False):
        base = self.base = BaseMap(env.setup["scene"])
        # Keine versteckten Teslas für die Vorplanung benutzen.
        if not diagnostic_full:
            base.buildings = [i for i in base.buildings if i["name"] != "Hidden Tesla"]
        base.center = tuple(sum(center(i)[k] for i in base.buildings)/len(base.buildings) for k in (0, 1))
        base.radius = max(math.dist(center(i), base.center) for i in base.buildings)
        self.edge_for = {i["id"]: base.nearest_cell(center(i)) for i in env.buildings}
        self.edges = [p for p in base.edge_cells_by_sector(24) if math.dist(p, base.center) >= 14]
        self.openings = []
        targets = [i for i in base.buildings if self.defense(i)]
        for plan in line_plans(base):
            start, end = plan["duke_cell"], plan["queen_cell"]
            # Nur eine Prognose. Der tatsächliche Einstieg wird nach dem Pfeil neu geplant.
            hits = [i for i in targets if line_distance(center(i), start, end) <= 1.8]
            if not hits:
                continue
            def value(spot):
                cluster = [i for i in hits if math.dist(center(i), spot) <= 4]
                return sum(base.value(i) for i in cluster) + 2 * len(cluster)
            spot = max(map(center, hits), key=value)
            rest = [i for i in targets if i not in hits or math.dist(center(i), spot) > 4]
            route = min(path_cost(p, rest, base.center, base.profiles) for p in self.edges)
            self.openings.append(dict(duke=start, queen=end, quake=spot, merit=value(spot)-route))
        self.openings.sort(key=lambda p: -p["merit"])
        if not self.openings:
            raise ValueError("Keine zulässige Eröffnung gefunden")

    def defense(self, i):
        return self.base.is_defense(i) or i["name"] in EXTRA


def staged_count(enemies, age, initial):
    return min(2, initial) if enemies and age < 11 else initial


def wave_floor(age):
    """Experimental deadline for committed squad cards, not individual balloons."""
    if age < 1.5:
        return 0
    if age < 6:
        return min(6, 2+math.floor((age-1.5)*4/4.5))
    if age < 12:
        return min(12, 6+math.floor(age-6))
    return min(16, 12+math.floor((age-12)/3))


def cohesive_reinforcement(warden, loons, fallback):
    """Use the actually covered cluster, rather than a detached global front."""
    if not warden:
        return fallback
    ward=point(warden)
    covered=[pos for pos in loons if math.dist(pos,ward)<=9]
    if not covered:
        return ward
    return tuple(median(v) for v in zip(*covered))


def protection_need(warden, balloons, threats):
    """Approximate danger signal; no prediction of native ability effects."""
    if not warden or not balloons or not threats:
        return None
    covered = [a for a in balloons if math.dist(point(a), point(warden)) < 9]
    low = lambda a: a["hp"] <= .55 * max(1, a["max_hp"])
    if covered and (low(warden) or sum(map(low, covered)) >= max(2, math.ceil(len(covered)/2))):
        return "tome"
    if low(warden):
        return "freeze"
    return None


class Controller:
    def __init__(self, env, layout, params):
        self.env, self.layout, self.p = env, layout, params
        self.base = layout.base
        self.plan = layout.openings[params["opening"]]
        self.cards = {v["name"]: k for k,v in enumerate(env.cards)}
        self.used, self.flanks = {}, set()
        self.last = {}
        self.cleanup = set()
        self.start = self.previous = None
        self.entry = self.plan["duke"]
        self.stage = params["style"] == "selinho"
        self.protection_events = []

    def live(self):
        env = self.env
        return [i for j,i in enumerate(env.buildings)
                if (not env.is_tesla[j] or env.seen_tesla[j])
                and env._health(env.battle.state, env.native_ids[j]) > 0]

    def choose(self):
        env, p = self.env, self.p
        state = env.battle.state
        t = env.battle.tick * .016
        allowed = env.card_mask()
        actors = [a for a in state["actors"] if a["hp"] > 0]
        own = [a for a in actors if a["team"] == 0]
        foes = [a for a in actors if a["team"] == 1]
        heroes = {h: next((a for a in own if a["data_id"] == env._hero_type(h)), None)
                  for h in env.heroes}

        def can(name):
            return allowed[self.cards[name]]

        def put(name, pos=(0, 0)):
            card = self.cards[name]
            if env.cards[card]["kind"] in TROOP_KINDS:
                pos = self.base.nearest_cell(pos)
            x, y = [min(MAP_SIZE-1, max(0, int(v))) for v in pos]
            self.used[name] = self.used.get(name, 0)+1
            self.last[name] = t
            return card, y*MAP_SIZE+x

        def ready(name, gap):
            return can(name) and t-self.last.get(name, -1000) >= gap

        def ability(hero):
            return "Fähigkeit " + hero

        if can(DUKE):
            return put(DUKE, self.plan["duke"])
        if t < 3 and can(ability(DUKE)):
            return put(ability(DUKE))
        if can("Earthquake") and t >= p.get("quake_time", 1.3):
            return put("Earthquake", self.plan["quake"])
        if can(QUEEN) and t >= p["queen_time"]:
            return put(QUEEN, self.plan["queen"])
        if can(ability(QUEEN)):
            q = heroes[QUEEN]
            if p.get("queen_fire_delay") is not None:
                # Explicit offline candidate: the simulator measures the effect
                # of the scheduled pulse, not a guessed facing direction.
                if t-self.last[QUEEN] >= p["queen_fire_delay"]:
                    return put(ability(QUEEN))
            else:
                vector = facing(q, state, self.base, self.previous)
                self.previous = point(q)
                if (vector and angle_between(vector, delta(self.plan.get("queen_aim", self.plan["quake"]), point(q))) <= 12
                        or t-self.last[QUEEN] >= p["aim"]):
                    return put(ability(QUEEN))
        if t >= 5 and can("Poison"):
            engaged = [a for a in foes if a["data_id"] in HERO_TYPES and
                       any(h and math.dist(point(h), point(a)) <= 5 for h in heroes.values())]
            if len(engaged) >= 2:
                return put("Poison", point(engaged[0]))
        if t < 8:
            return 0, 0
        live = self.live()
        targets = [i for i in live if self.layout.defense(i)]
        middle = self.base.center
        if self.start is None:
            if p.get("queen_fire_delay") is not None and can(ability(QUEEN)):
                return 0, 0  # keep the scheduled arrow in the opening
            duke = heroes[DUKE]
            danger = not duke or duke["hp"] < .62 * max(1, duke["max_hp"])
            if t < p["delay"] and not (self.stage and danger):
                return 1, 0
            def cost(edge):
                support = .45 * math.dist(edge, point(duke)) if self.stage and duke else 0
                route = (route_cost(edge, targets, self.base) if p.get("route", False)
                         else path_cost(edge, targets, middle, self.base.profiles))
                return route + support
            # Explicit sector candidates are used by the offline full-plan search.
            if "entry_slot" in p:
                self.entry = self.layout.edges[p["entry_slot"]]
            else:
                self.entry = sorted(self.layout.edges, key=cost)[p["entry"] % len(self.layout.edges)]
            self.start = t
            return put("Ice Hound", self.entry)

        age = t-self.start
        balloon_actors = [a for a in own if a["data_id"] == 4_000_005]
        loons = [point(a) for a in balloon_actors]
        front = tuple(median(v) for v in zip(*loons)) if loons else self.entry
        moving = [point(a) for a in own if a["data_id"] == 4_000_063]
        if heroes[PRINCE]:
            moving.append(point(heroes[PRINCE]))
        blockers = [a for a in foes if a["data_id"] in HERO_TYPES and
                    any(math.dist(point(a), x) <= 10 for x in [front, *moving])]
        sent = self.used.get(SQUAD, 0)
        size = staged_count(blockers, age, p["burst"]) if self.stage else p["burst"]
        concentrated = p.get("formation") == "concentrated"
        wave_gap = p.get("wave_gap", 0)
        floor = wave_floor(age) if p.get("mass_floor") else 0
        # The blocker rule may still delay a few troops, but cannot suppress
        # the initial wave for the entire danger window.
        size = max(size,min(p["burst"],floor))
        behind = sent < floor
        effective_gap = min(wave_gap,.55) if behind and wave_gap else wave_gap
        # Experimental cadence: the first two squads establish the actual
        # balloon wave. Warden follows them, never the opening heroes.
        if wave_gap and sent >= 2 and loons and can(WARDEN):
            return put(WARDEN, front)

        def initial_squad():
            theta = self.base.ring_angle(self.entry)
            offset = (sent - (size-1)/2) * p["spacing"]
            if concentrated or wave_gap:
                offset = ((sent+1)//2) * (1 if sent % 2 else -1) * p["spacing"]
            if p.get("cohesive_wave"):
                offset=max(-3.,min(3.,offset))
            return put(SQUAD, (self.entry[0]-math.sin(theta)*offset, self.entry[1]+math.cos(theta)*offset))

        if wave_gap and age >= 1.5 and sent < min(2, size) and can(SQUAD):
            return initial_squad()
        # Opt-in experimental policy: support the initial wave before continuing
        # the burst, and interrupt scheduled actions for urgent protection.
        if p.get("protection", False):
            warden = heroes[WARDEN]
            if age >= 2.4 and sent >= 2 and can(WARDEN) and (not (concentrated or wave_gap) or loons):
                self.protection_events.append([env.battle.tick, "early_warden"])
                return put(WARDEN, self.entry)
            if warden and balloon_actors:
                ward_pos = point(warden)
                threats = [i for i in targets if self.base.air_threat(i) > 0
                           and math.dist(center(i), ward_pos) <= self.base.profiles.get(i["id"], {}).get("range", 10)]
                need = protection_need(warden, balloon_actors, threats)
                if need == "tome" and can(ability(WARDEN)):
                    self.protection_events.append([env.battle.tick, "urgent_tome"])
                    return put(ability(WARDEN))
                if (need and ready("Freeze", p["freeze_gap"])
                        and t-self.last.get(ability(WARDEN), -100) >= 7):
                    # Respect the existing Overgrowth exclusion.
                    if t-self.last.get("Overgrowth", -100) < 15:
                        threats = [i for i in threats if math.dist(center(i), self.root) > 5]
                    if threats:
                        target = max(threats, key=lambda i: self.base.air_threat(i)/(2+math.dist(center(i), ward_pos)))
                        self.protection_events.append([env.battle.tick, "urgent_freeze"])
                        return put("Freeze", center(target))
        # Concentrated formation: bring support together with the actual
        # balloon wave, then build outwards from the entry instead of one side.
        if concentrated and age >= 1.5 and sent >= 2 and loons and can(WARDEN):
            return put(WARDEN, self.entry)
        if not wave_gap and age >= 1.5 and sent < size and can(SQUAD):
            return initial_squad()
        for when, name in [(2.4, WARDEN), (3, "Inferno Dragon"), (4, PRINCE), (5, "Air Troop Launcher")]:
            if age >= when and can(name):
                if (concentrated or wave_gap) and name == WARDEN and not loons:
                    continue
                return put(name, self.entry)
        close = [a for a in foes if math.dist(front, point(a)) <= 9]
        if can("Poison") and (blockers or len(close) >= 4):
            return put("Poison", point(min(blockers or close, key=lambda a: math.dist(front, point(a)))))

        near = [i for i in targets if math.dist(center(i), front) <= 10 and self.base.air_threat(i)]
        near.sort(key=lambda i: self.base.air_threat(i)/(2+math.dist(center(i), front)), reverse=True)
        warden = heroes[WARDEN]
        together = warden and math.dist(point(warden), front) < 9
        if together and loons and can(ability(WARDEN)) and age >= p["tome"] and (len(near) >= 3 or age >= 22):
            return put(ability(WARDEN))
        if can(ability(PRINCE)) and age > 15:
            return put(ability(PRINCE))
        if age >= 7 and near and loons:
            if can("Overgrowth") and age >= p["roots"]:
                side = [i for i in near if line_distance(center(i), front, middle) > 4]
                if side:
                    self.root = center(side[0])
                    return put("Overgrowth", self.root)
            if t-self.last.get("Overgrowth", -100) < 15:
                near = [i for i in near if math.dist(center(i), self.root) > 5]
            if near and t-self.last.get(ability(WARDEN), -100) >= 7:
                if ready("Freeze", p["freeze_gap"]) and (len(near) >= 2 or blockers or age > 26):
                    return put("Freeze", center(near[0]))
                if ready("Totem Spell", 8):
                    return put("Totem Spell", center(near[0]))
            support_close = not moving or min(math.dist(front, x) for x in moving) <= 10
            if near and ready("Haste", 7) and ((together and support_close) or age > 43 or not warden):
                return put("Haste", tuple((x+y)/2 for x,y in zip(front, center(near[0]))))

        # Do not let the remaining initial squads monopolize the action slot:
        # due support, poison and protective casts above can interrupt the wave.
        if wave_gap and age >= 1.5 and sent < size and ready(SQUAD, effective_gap):
            return initial_squad()
        if sent >= p["burst"] and ready(SQUAD, min(p["interval"],.55) if behind else p["interval"]) and age >= 6:
            if p.get("cohesive_wave") and warden and loons:
                return put(SQUAD, cohesive_reinforcement(warden,loons,front))
            if p.get("reinforce") and loons:
                # Reinforce the live group from the nearest legal deployment cell.
                return put(SQUAD, front)
            # Abseits der Hauptachse gelegene Ziele zuerst, dann übrige Verteidigungen.
            outside = [i for i in targets if i["id"] not in self.flanks]
            def priority(i):
                pos = center(i)
                lateral = min(9, line_distance(pos, self.entry, middle))
                return math.dist(front, pos) + math.dist(pos, self.layout.edge_for[i["id"]]) - lateral
            if outside or targets:
                target = min(outside or targets, key=priority)
                self.flanks.add(target["id"])
                return put(SQUAD, center(target))
            return put(SQUAD, self.entry)
        if age >= 26 and live:
            for name in ("Minion", "Archer"):
                if ready(name, 2):
                    free = [i for i in live if i["id"] not in self.cleanup and not self.layout.defense(i)]
                    edge = min(free or live, key=lambda i: math.dist(center(i), self.layout.edge_for[i["id"]]))
                    self.cleanup.add(edge["id"])
                    return put(name, center(edge))
        return (0 if age < 6 else 1), 0
