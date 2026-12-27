"""Immutable observations, never resumable simulation snapshots.

Coordinates are tile centres, velocity in tiles/second, HP in game points.
None means unknown. A filtered engine observation is an idealised proxy for
screen measurements, not proof that a detector could resolve every object.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot


@dataclass(frozen=True)
class DefenseState:
    dps: float = 0
    air: bool = False
    range: float = 0
    splash: float = 0
    mode: str | None = None
    min_range: float = 0


@dataclass(frozen=True)
class BuildingState:
    id: int
    name: str
    x: float
    y: float
    hp: float | None = None
    max_hp: float | None = None
    defense: DefenseState | None = None
    hp_fraction: float | None = None
    visible: bool | None = None
    level: int | None = None
    kind: str = "building"
    team: int = 1
    confidence: float | None = None


@dataclass(frozen=True)
class UnitState:
    id: int
    data_id: int
    team: int | None
    x: float
    y: float
    hp: float | None = None
    max_hp: float | None = None
    target_id: int | None = None
    vx: float | None = None
    vy: float | None = None
    hp_fraction: float | None = None
    visible: bool | None = None
    confidence: float | None = None

    @property
    def speed(self):
        return None if self.vx is None or self.vy is None else hypot(self.vx, self.vy)


@dataclass(frozen=True)
class HeroState(UnitState):
    """Hero abilities are tracked by source name in ArmyState, not by actor ID."""


@dataclass(frozen=True)
class SpellState:
    id: int
    data_id: int
    x: float
    y: float
    radius: float
    applied: bool | None = None


@dataclass(frozen=True)
class ArmyState:
    # LiveOrders inventory after local consumption, not confirmation by the worker.
    remaining: tuple[tuple[str, int | str, int], ...] | None = None

    def count(self, kind, source):
        if self.remaining is None:
            return None
        return next((n for k, s, n in self.remaining if (k, s) == (kind, source)), 0)


@dataclass(frozen=True)
class BattleEvent:
    tick: int
    kind: str
    object_id: int
    target_id: int | None = None


@dataclass(frozen=True)
class GameState:
    tick: int
    units: tuple[UnitState, ...] = ()
    buildings: tuple[BuildingState, ...] = ()
    stars: int | None = None
    destruction: float | None = None
    finished: bool | None = None
    army: ArmyState = ArmyState()
    spells: tuple[SpellState, ...] | None = None
    events: tuple[BattleEvent, ...] = ()
    source: str = "unknown"
    privileged: bool = False
    confidence: float | None = None

    @property
    def seconds(self):
        return self.tick * 0.016


def _health(hp, maximum, privileged):
    fraction = None
    if hp is not None and maximum and maximum > 0:
        fraction = min(1., max(0., hp / maximum))
        if not privileged:
            fraction = round(fraction * 20) / 20
    return dict(hp=hp if privileged or hp == 0 else None,
                max_hp=maximum if privileged else None, hp_fraction=fraction)


def _defense(item, stats, privileged):
    if not (stats.get("dps") or item.get("buildingClass") == "Defense"
            or item["name"] == "Air Sweeper"):
        return None
    return DefenseState(stats.get("dps", 0), stats.get("air", False),
                        stats.get("range", 0), stats.get("splash", 0),
                        stats.get("mode") if privileged else None, stats.get("min", 0))


def _public(item):
    # serve.visual_scene sets blocksDeployment=False for Hidden=TRUE.
    return (item["kind"] in ("building", "wall") and item.get("blocksDeployment") is True
            and not item.get("hidden") and "tesla" not in item["name"].casefold())


class EngineStateProvider:
    """One provider per battle and view. Supply BaseMap.profiles to avoid a DB lookup.

    Public mode filters before building output. No traps, hidden buildings,
    enemy/ambiguous actors, generated modes, native IDs or exact target/HP.
    Optional visible_combat accepts viewer-rendered actor evidence and Tesla
    firing pulses; without evidence it fails closed. Native visibility in the
    real game is not provided by the worker.
    Private mode is for labels and diagnostics only. IDs are local to a battle.
    """
    def __init__(self, battle, profiles=None, *, privileged=False, visible_combat=False):
        self._battle = battle
        self._private = privileged
        self._visible_combat = visible_combat
        self._revealed = {}
        scene = battle.setup["scene"]
        if profiles is None:
            if __package__:
                from .engine_live import building_profiles
            else:
                from engine_live import building_profiles
            profiles = building_profiles(scene)
        self._items = []
        for obj in scene["objects"]:
            visible = _public(obj)
            if not privileged and not visible:
                continue
            native = (503_000_000 if obj["kind"] == "trap" else 500_000_000) + obj["id"]
            self._items.append((native, dict(
                id=native if privileged else len(self._items) + 1,
                name=obj["name"], kind=obj["kind"], level=obj.get("level"),
                x=obj["x"] + (obj.get("width") or 1) / 2,
                y=obj["y"] + (obj.get("height") or 1) / 2,
                visible=True if visible else None,
                defense=_defense(obj, profiles.get(obj["id"], {}), privileged))))
        self._ids = {}
        self._last = self._previous = None
        # Last raw health and resulting state per item. BuildingState is
        # immutable, so an unchanged health row reuses the earlier object.
        self._building_cache = [None] * len(self._items)

    def observe(self) -> GameState:
        raw = self._battle.state
        tick = raw["tick"]
        if self._last is not None and tick < self._last.tick:
            raise ValueError("Use a fresh provider after restarting a battle")
        if self._last is not None and tick > self._last.tick:
            self._previous = self._last
        prev = self._previous
        old_units = {u.id: u for u in prev.units} if prev else {}
        events, units, buildings = [], [], []
        rows = raw.get("buildings", {})
        cache = self._building_cache
        # The first len(self._items) entries of every observation are the
        # items in a fixed order, so the previous state of an item is at the
        # same index. Revealed buildings follow and are looked up by ID.
        old_items = prev.buildings if prev else None
        for index, (native, fields) in enumerate(self._items):
            _, hp, maximum = rows.get(native, (None, None, None))
            key = (type(hp), hp, type(maximum), maximum)
            cached = cache[index]
            if cached is not None and cached[0] == key:
                b = cached[1]
            else:
                b = BuildingState(**fields, **_health(hp, maximum, self._private))
                cache[index] = (key, b)
            buildings.append(b)
            if hp == 0 and old_items is not None:
                old = old_items[index]
                if old.hp != 0 and old.hp_fraction is not None:
                    events.append(BattleEvent(tick, "destroyed", b.id))
        old_buildings = {b.id: b for b in old_items[len(self._items):]} if prev else {}
        if self._visible_combat and not self._private:
            for native, x, y in raw.get("viewer_tesla_beams", ()):
                if not (0 <= x < 50 and 0 <= y < 50):
                    continue
                if native not in self._revealed:
                    # Use ONLY the rendered beam origin; IDs are allocated at reveal.
                    self._revealed[native] = BuildingState(id=len(self._items)+len(self._revealed)+1,
                        name="Hidden Tesla", x=x, y=y, visible=True)
            for native, item in self._revealed.items():
                if item.id not in old_buildings:
                    events.append(BattleEvent(tick, "revealed", item.id))
                _, hp, maximum = raw.get("buildings", {}).get(native, (None, None, None))
                b = BuildingState(id=item.id, name=item.name, x=item.x, y=item.y,
                                  visible=True, **_health(hp, maximum, False))
                # After reveal, retain an observed destruction even if row disappears.
                if hp is None and b.id in old_buildings and old_buildings[b.id].hp == 0:
                    b = old_buildings[b.id]
                buildings.append(b)
        visible_actors = set(raw.get("viewer_actor_ids", ())) if self._visible_combat else set()
        for actor in raw.get("actors", ()):
            team = actor.get("team")
            display_visible = team == 0 or (team == 1 and actor["id"] in visible_actors
                                              and actor.get("visible") is not False)
            if not self._private and not display_visible:
                continue
            identity = actor["id"]
            x, y = actor["x"], actor["y"]
            if not self._private:
                identity = self._ids.setdefault(identity, -1 - len(self._ids))
                x, y = round(x * 8) / 8, round(y * 8) / 8
            old = old_units.get(identity)
            vx = vy = None
            target = actor.get("target") if self._private else None
            if target == -1:
                target = None
            if old and actor["data_id"] == old.data_id:
                dt = (tick - prev.tick) * .016
                vx, vy = (x - old.x) / dt, (y - old.y) / dt
                if old.target_id is not None and target is not None and old.target_id != target:
                    events.append(BattleEvent(tick, "retarget", identity, target))
            cls = HeroState if 28_000_000 <= actor["data_id"] < 29_000_000 else UnitState
            hp, maximum = actor.get("hp"), actor.get("max_hp")
            # replay_worker.c prints buildings in HP, actors in hundredths of HP.
            units.append(cls(identity, actor["data_id"], team, x, y,
                             target_id=target, vx=vx, vy=vy, visible=True if display_visible else None,
                             **_health(hp / 100 if hp is not None and hp >= 0 else None,
                                       maximum / 100 if maximum and maximum > 0 else None,
                                       self._private)))
        spells = None
        if self._private and "spell_zones" in raw:
            spells = tuple(SpellState(i, data, x / 512, y / 512, radius / 512, bool(applied))
                           for i, data, x, y, radius, applied in raw["spell_zones"])
        remaining = getattr(getattr(self._battle, "orders", None), "remaining", None)
        army = ArmyState(tuple((k, s, n) for (k, s), n in remaining.items()) if remaining is not None else None)
        self._last = GameState(tick, tuple(units), tuple(buildings), raw.get("stars"),
                               raw.get("destruction"), raw.get("finished"), army, spells,
                               tuple(events), "engine", self._private)
        return self._last
