"""Lalo-Analyse ausschließlich aus einer Beobachtung, ohne Zugriff auf das Szenen-JSON.

Direkt beobachtet sind Positionen und ggf. target_id. Gruppen, Routen, Aufteilung und
Zaubervergleiche sind geometrische Hypothesen, keine Vorhersagen der nativen Runtime.
Alle Entfernungen in Feldern, Geschwindigkeiten in Feldern/s, Zeiten in Sekunden.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite

if __package__:
    from .game_state import BuildingState, GameState
else:  # Training startet auch mit attack/ auf sys.path
    from game_state import BuildingState, GameState

Point = tuple[float, float]
BALLOON, DRAGON = 4_000_005, 4_000_063
WARDEN, PRINCE = 28_000_002, 28_000_006
# game_database 19.32.4, Radius / 100: GrandWardenRangeRing, Freeze 8,
# Haste 8 und Overgrowth 3. Keine automatische Änderung an der Armee.
WARDEN_RADIUS, FREEZE_RADIUS, HASTE_RADIUS, ROOT_RADIUS = 9., 3.5, 5., 6.


@dataclass(frozen=True)
class Track:
    id: int
    position: Point
    target_id: int | None        # aus Beobachtung, nie mit Schätzung aufgefüllt
    predicted_target_id: int | None
    path: tuple[Point, ...]      # ab Position, bis zu zwei Gebäudezentren
    projected: Point             # bis zum ersten Ziel, ohne Kampfzeit
    lateral_speed: float | None  # quer zur Achse Hauptgruppe -> Hauptziel, vorzeichenbehaftet
    defense_distances: dict[int, float]
    covering_ids: tuple[int, ...]
    splash_neighbors: int        # weitere Ballons im größten relevanten Explosionsradius
    damage_estimate: float       # statische, gleichmäßig geteilte Luft-DPS * Horizont
    warden_distance: float | None
    prince_distance: float | None
    dragon_distance: float | None  # nächster Infernodrache


@dataclass(frozen=True)
class Report:
    balloons: tuple[Track, ...]
    groups: tuple[tuple[int, ...], ...]
    front: Point | None
    threats: tuple[BuildingState, ...]
    warden: Point | None
    warden_radius: float
    warden_coverage: float | None
    split_risk: float            # projizierter Anteil außerhalb der größten Gruppe
    freeze_damage_saved: float | None
    haste_coverage_delta: float | None
    roots_redirects: dict[int, int | None] | None  # Ballon -> neues Ziel, nur Änderungen


def _point(obj):
    return obj.x, obj.y


def _groups(points, radius):
    """Zusammenhangskomponenten. Auch Ballonketten bilden eine Gruppe."""
    remaining = set(points)
    result = []
    while remaining:
        group = [min(remaining)]
        remaining.remove(group[0])
        for member in group:
            nearby = [i for i in remaining if dist(points[member], points[i]) <= radius]
            remaining.difference_update(nearby)
            group.extend(nearby)
        result.append(tuple(sorted(group)))
    return tuple(sorted(result, key=lambda g: (-len(g), g)))


def _advance(start, goal, distance):
    span = dist(start, goal)
    if span <= distance:
        return goal
    return tuple(a + (b-a)*distance/span for a, b in zip(start, goal))


def analyze(state: GameState, *, group_radius=4., horizon=2., freeze_at=None,
            haste_at=None, roots_at=None, haste_factor=1.6) -> Report:
    """Vergleiche unabhängige Zauber ab Wirkungseintritt mit einer Referenz ohne Zauber.

    Nur Gebäudezentren und Kreise, keine Schusszyklen, Winkel, Spezialfähigkeiten,
    laufenden Effekte oder unbekannten Fallen. Schaden teilt jede Luftabwehr auf alle
    Ballons in Reichweite auf, ohne andere Truppen, Mehrfachtreffer oder Bewegung.
    Frost unterdrückt diese DPS höchstens 6 s. Wurzeln sperren Ziele bei der nächsten
    Zielwahl. Eile ab Start im Kreis mit experimentellem Faktor für den Horizont,
    Wächter dabei ortsfest. Kein SpeedBoost-Konvertierungsfaktor der Engine bekannt.
    None beim Zaubervergleich bedeutet kein Testpunkt oder fehlende Beobachtung.
    """
    if any(not isfinite(v) or v <= 0 for v in (group_radius, horizon, haste_factor)):
        raise ValueError("Radius, Horizont und Eilfaktor müssen endlich und positiv sein")
    own = [u for u in state.units if u.team == 0 and u.hp != 0 and u.visible is not False]
    loons = sorted((u for u in own if u.data_id == BALLOON), key=lambda u: u.id)
    pos = {u.id: _point(u) for u in loons}
    groups = _groups(pos, group_radius)
    main = groups[0] if groups else ()
    front = tuple(sum(pos[i][k] for i in main)/len(main) for k in (0, 1)) if main else None
    warden = next((_point(u) for u in own if u.data_id == WARDEN), None)
    supports = {kind: [_point(u) for u in own if u.data_id == kind] for kind in (PRINCE, DRAGON)}
    buildings = {b.id: b for b in state.buildings
                 if b.kind == "building" and b.team == 1 and b.hp != 0 and b.visible is not False
                 and (not state.privileged or b.visible is True)}
    defenses = {i: b for i, b in buildings.items() if b.defense is not None}
    blocked = {i for i, b in buildings.items()
               if roots_at is not None and dist(_point(b), roots_at) <= ROOT_RADIUS}

    def nearest(p, excluded=()):
        for candidates in (defenses, buildings):
            options = (i for i in candidates if i not in excluded)
            choice = min(options, key=lambda i: (dist(p, _point(buildings[i])), i), default=None)
            if choice is not None:
                return choice
        return None

    routes, predicted, projected, boosted = {}, {}, {}, {}
    redirects = {} if roots_at is not None else None
    for u in loons:
        p = pos[u.id]
        first = u.target_id if u.target_id in buildings else nearest(p)
        predicted[u.id] = first
        goal = _point(buildings[first]) if first is not None else p
        path = [p]
        if first is not None:
            path.append(goal)
            second = nearest(goal, (first,))
            if second is not None:
                path.append(_point(buildings[second]))
            if first in blocked:
                redirects[u.id] = nearest(p, blocked)
        routes[u.id] = tuple(path)
        # 1.3 ist eine Näherung aus Balloon.Speed=130, keine gemessene Bewegung.
        speed = 1.3 if u.speed is None else u.speed
        projected[u.id] = _advance(p, goal, speed*horizon)
        if haste_at is not None:
            factor = haste_factor if dist(p, haste_at) <= HASTE_RADIUS else 1.
            boosted[u.id] = _advance(p, goal, speed*horizon*factor)

    def coverage(points):
        if not points or warden is None:
            return None
        return sum(dist(p, warden) <= WARDEN_RADIUS for p in points.values()) / len(points)

    after_haste = coverage(boosted)
    delta = after_haste - coverage(projected) if after_haste is not None else None
    future = _groups(projected, group_radius)
    split = 1-len(future[0])/len(pos) if future else 0.
    axis = None
    votes = [predicted[i] for i in main if predicted[i] is not None]
    if votes:
        end = _point(buildings[min(set(votes), key=lambda i: (-votes.count(i), i))])
        if dist(front, end) > 0:
            axis = tuple((b-a)/dist(front, end) for a, b in zip(front, end))

    distances = {i: {j: dist(p, _point(b)) for j, b in defenses.items()} for i, p in pos.items()}
    exposed = {}
    for j, b in defenses.items():
        d = b.defense
        if d.air and d.dps > 0:
            count = sum(d.min_range <= row[j] <= d.range for row in distances.values())
            if count:
                exposed[j] = count
    threats = tuple(sorted((defenses[j] for j in exposed), key=lambda b: (-b.defense.dps, b.id)))
    saved = None
    if freeze_at is not None:
        saved = min(horizon, 6.) * sum(b.defense.dps for b in threats
                                      if dist(_point(b), freeze_at) <= FREEZE_RADIUS)

    tracks = []
    for u in loons:
        i = u.id
        p = pos[i]
        lateral = None
        if axis is not None and u.vx is not None and u.vy is not None:
            lateral = axis[0]*u.vy - axis[1]*u.vx
        covering = tuple(b.id for b in threats
                         if b.defense.min_range <= distances[i][b.id] <= b.defense.range)
        radius = max((defenses[j].defense.splash for j in covering), default=0.)
        neighbors = sum(k != i and dist(p, q) <= radius for k, q in pos.items()) if radius > 0 else 0
        damage = horizon * sum(defenses[j].defense.dps/exposed[j] for j in covering)
        tracks.append(Track(i, p, u.target_id, predicted[i], routes[i], projected[i], lateral,
                            distances[i], covering, neighbors, damage,
                            dist(p, warden) if warden is not None else None,
                            min((dist(p, q) for q in supports[PRINCE]), default=None),
                            min((dist(p, q) for q in supports[DRAGON]), default=None)))
    return Report(tuple(tracks), groups, front, threats, warden, WARDEN_RADIUS, coverage(pos),
                  split, saved, delta, redirects)
