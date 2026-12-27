"""Private measured-route replay proposals; paired with unguided local edits.

Actor paths and targets are native sampled observations. Threat coverage and
future parent frames are proposal heuristics, not counterfactual predictions.
Only live-verified candidates with matching batch scores enter the archive.
"""

import argparse
from collections import Counter
import gzip
import json
from math import dist
from pathlib import Path
import random
from statistics import mean
from time import perf_counter as clock

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import multi3
import phase_search
import replay_search
import strategic_search
from base_map import BaseMap, center
from tactical import _groups, WARDEN_RADIUS, HASTE_RADIUS, FREEZE_RADIUS, ROOT_RADIUS
from lalo_tactics import EXTRA, cone
from engine_probe import digest, revision
from lalo_env import ABILITY_NAME
from candidate_benchmark import apparent_success
from replay_benchmark import score

CATEGORIES = ('spell_position', 'warden_timing', 'reserve_position', 'opening_position', 'coordinated')
SPELLS = ('Haste', 'Freeze', 'Overgrowth')


def point(actor):
    return actor['x'], actor['y']


def balloon_rows(frame):
    return [a for a in frame['actors'] if a['team'] == 0 and a['data_id'] == 4_000_005 and a['hp'] > 0]


class FlightTrace:
    def __init__(self, env, interval=32):
        self.interval = interval
        self.frames = []
        self.by_tick = {}
        self.last = -interval
        self.base = BaseMap(env.setup["scene"])
        self.buildings = {i: b for i, b in zip(env.native_ids, env.buildings)}

    def __call__(self, env, action):
        tick = env.battle.tick
        command = action is not None and env.cards[action[0]]['kind'] != 'wait'
        if not command and action is not None and tick - self.last < self.interval:
            return
        state = env.battle.state
        actors = [dict(a) for a in state['actors'] if a['hp'] > 0 and (a['team'] == 0 or a['team'] == 1)]
        if actors and any('target' not in a for a in actors):
            raise RuntimeError('Native actor targeting telemetry unavailable')
        alive = [i for i in self.buildings if env._health(state, i) > 0]
        frame = dict(
            tick=tick,
            action=list(action) if command else None,
            stars=state['stars'],
            destruction=state['destruction'],
            actors=actors,
            alive=alive,
        )
        self.frames.append(frame)
        self.by_tick[tick] = frame
        self.last = tick

    def summary(self):
        return telemetry(self.frames, self.buildings)


def group_rows(frame):
    balloons = balloon_rows(frame)
    by_id = {a['id']: a for a in balloons}
    return [
        dict(
            ids=list(g),
            center=[mean(by_id[i][k] for i in g) for k in ('x', 'y')],
            targets=dict(Counter(str(by_id[i].get('target')) for i in g)),
            hp=sum(by_id[i]['hp'] for i in g),
        )
        for g in _groups({i: point(a) for i, a in by_id.items()}, 4.0)
    ]


def telemetry(frames, buildings):
    """Report observed transitions; missing actor != proven death."""
    changes, paths, splits, merges = [], {}, [], []
    previous, prev_groups = {}, []
    coverage = []
    loss_windows = []
    destroyed = []
    prev_alive = None
    prev_tick = None
    last_balloon_tick = None
    peak = 0
    for f in frames:
        loons = {a['id']: a for a in balloon_rows(f)}
        groups = group_rows(f)
        ids = [set(g['ids']) for g in groups]
        peak = max(peak, len(loons))
        if loons:
            last_balloon_tick = f['tick']
        if prev_tick is not None:
            hp_drop = sum(
                max(0, a['hp'] - loons[i]['hp']) / max(1, a['max_hp']) for i, a in previous.items() if i in loons
            )
            missing = sorted(set(previous) - set(loons))
            if hp_drop or missing:
                loss_windows.append(
                    dict(
                        from_tick=prev_tick,
                        to_tick=f['tick'],
                        surviving_hp_drop=hp_drop,
                        disappeared=missing,
                        destruction=f['destruction'],
                    )
                )
        alive = set(f['alive']) if 'alive' in f else None
        if prev_alive is not None and alive is not None:
            destroyed.extend(
                dict(tick=f['tick'], id=i, name=buildings.get(i, {}).get('name')) for i in sorted(prev_alive - alive)
            )
        prev_alive, prev_tick = alive, f['tick']
        for i, a in loons.items():
            track = paths.setdefault(i, dict(distance=0.0, samples=0, targets=set(), hp_drop=0))
            track['samples'] += 1
            target = a.get('target')
            if target not in (None, -1):
                track['targets'].add(target)
            old = previous.get(i)
            if old:
                track['distance'] += dist(point(a), point(old))
                track['hp_drop'] += max(0, old['hp'] - a['hp'])
                if old.get('target') != target and old.get('target') not in (None, -1) and target not in (None, -1):
                    changes.append(
                        dict(
                            tick=f['tick'],
                            actor=i,
                            before=old['target'],
                            after=target,
                            before_name=buildings.get(old['target'], {}).get('name'),
                            after_name=buildings.get(target, {}).get('name'),
                        )
                    )
        for old in prev_groups:
            children = [sorted(old & new) for new in ids if old & new]
            if len(children) > 1:
                splits.append(dict(tick=f['tick'], children=children))
        for new in ids:
            parents = [sorted(old & new) for old in prev_groups if old & new]
            if len(parents) > 1:
                merges.append(dict(tick=f['tick'], parents=parents))
        ward = next((a for a in f['actors'] if a['team'] == 0 and a['data_id'] == 28_000_002), None)
        if loons:
            coverage.append(
                sum(ward is not None and dist(point(a), point(ward)) <= WARDEN_RADIUS for a in loons.values())
                / len(loons)
            )
        f['groups'] = groups
        previous, prev_groups = loons, ids
    return dict(
        samples=len(frames),
        peak_balloons=peak,
        retargets=changes,
        split_samples=splits,
        merge_samples=merges,
        sampled_warden_coverage=mean(coverage) if coverage else None,
        last_balloon_tick=last_balloon_tick,
        observed_destroyed=destroyed,
        loss_windows=sorted(
            loss_windows, key=lambda x: (-x['surviving_hp_drop'], -len(x['disappeared']), x['to_tick'])
        )[:20],
        tracks={str(i): dict(v, targets=sorted(v['targets'])) for i, v in paths.items()},
    )


def windows(trace, tick):
    # The unmodified parent was actually simulated through this interval.
    # It is evidence for proposals, not a prediction after changing a cast.
    f = trace.by_tick.get(tick)
    if f is None:
        return []
    return [f] + [x for x in trace.frames if tick < x['tick'] <= tick + 160][:4]


def threat_points(trace, frames):
    weights = Counter()
    for f in frames:
        loons = balloon_rows(f)
        for i in f['alive']:
            b = trace.buildings[i]
            air = trace.base.air_threat(b)
            profile = trace.base.profiles.get(b['id'], {})
            pos = center(b)
            directional = b['name'] in ('Air Sweeper', 'Firespitter') and bool((b.get('defense') or {}).get('initial'))
            hits = sum(
                cone(b, point(a), trace.base.profiles)
                if directional
                else profile.get('min', 0) <= dist(pos, point(a)) <= profile.get('range', 0)
                for a in loons
            )
            if hits:
                weights[i] += hits * (min(20.0, air / 1000.0) + (3.0 if b['name'] == 'Air Sweeper' else 0.0))
    return [(trace.buildings[i], weight) for i, weight in weights.items() if weight > 0]


def spell_cells(trace, tick, name, original):
    frames = windows(trace, tick)
    if not frames:
        return []
    if name == 'Haste':
        points = [(*point(a), 1.0) for f in frames for a in balloon_rows(f)]
        radius = HASTE_RADIUS
    else:
        threats = threat_points(trace, frames)
        if name == 'Overgrowth':
            # Avoid anchoring the long root spell on the main group's
            # actual observed targets. This is a soft proposal preference.
            targets = {a.get('target') for f in frames for a in balloon_rows(f)}
            excluded = {center(trace.buildings[i]) for i in targets if i in trace.buildings}
            threats = [(b, w) for b, w in threats if center(b) not in excluded]
        points = [(*center(b), w) for b, w in threats]
        radius = FREEZE_RADIUS if name == 'Freeze' else ROOT_RADIUS
    if not points:
        return []
    scores = replay_search.disk_scores(points, radius)
    # Restrict before ranking, otherwise distant maxima can use all slots
    # and wrongly eliminate promising changes within the common budget.
    for cell in range(len(scores)):
        if max(abs(cell % 50 - original % 50), abs(cell // 50 - original // 50)) > 6:
            scores[cell] = float('-inf')
    return replay_search.spell_alternatives(scores, original, limit=8)


def eligible(commands, cards, category):
    names = [cards[c]['name'] for _, c, _ in commands]
    if category == 'spell_position':
        return [i for i, n in enumerate(names) if n in SPELLS]
    if category == 'warden_timing':
        return [i for i, n in enumerate(names) if n == ABILITY_NAME.format('Grand Warden')]
    if category == 'reserve_position':
        squads = [i for i, n in enumerate(names) if n == 'Balloon Squad']
        return squads[max(2, len(squads) - 4) :] + [i for i, n in enumerate(names) if n in ('Minion', 'Archer')]
    return [
        i
        for i, n in enumerate(names)
        if n in ('Dragon Duke', 'Archer Queen', 'Earthquake')
        and phase_search.partition(commands, cards)[i] == 'opening'
    ]


def replacement(env, commands, i, new):
    changed = list(commands)
    changed[i] = new
    if tuple(changed) == commands or not phase_search.warden_guard(commands, changed, env.cards):
        return None
    return phase_search.compile_actions(changed)


def ability_swaps(commands, cards, i):
    # Preserve all command slots; changing two actions by swapping their
    # times is explicit. Never move ability before Warden deployment.
    t, c, cell = commands[i]
    deploy = next((j for j, (_, card, _) in enumerate(commands) if cards[card]['name'] == 'Grand Warden'), None)
    if deploy is None:
        return []
    return [
        j
        for j, (at, card, _) in enumerate(commands)
        if j != i and j > deploy and abs(at - t) <= 500 and cards[card]['kind'] == 'spell'
    ]


def timing_risk(trace, tick):
    frames = [f for f in trace.frames if tick <= f['tick'] <= tick + 192]
    if not frames:
        return -1
    old = {a['id']: a for a in balloon_rows(frames[0])}
    risk = 0.0
    for f in frames[1:]:
        new = {a['id']: a for a in balloon_rows(f)}
        risk += sum(max(0, a['hp'] - new[i]['hp']) / max(1, a['max_hp']) for i, a in old.items() if i in new)
        old = new
    return risk


def proposals(env, parent, trace, category, guided, rng):
    cmds = phase_search.effective(parent['actions'], env.cards)
    candidates = []
    if category == 'coordinated':
        # A Queen/Overgrowth combination solved Base08; preserve the
        # opportunity to modify separate phases together. Compare with
        # the same pair families under unguided location proposals.
        for first, second in (('opening_position', 'spell_position'), ('spell_position', 'reserve_position')):
            left = proposals(env, parent, trace, first, guided, rng)[:8]
            right = proposals(env, parent, trace, second, guided, rng)[:8]
            for a, x, edit_x in left:
                for b, y, edit_y in right:
                    ix, iy = edit_x['indices'][0], edit_y['indices'][0]
                    if ix == iy:
                        continue
                    changed = list(cmds)
                    changed[ix] = phase_search.effective(x, env.cards)[ix]
                    changed[iy] = phase_search.effective(y, env.cards)[iy]
                    actions = phase_search.compile_actions(changed)
                    if actions and phase_search.warden_guard(cmds, changed, env.cards):
                        candidates.append(
                            (
                                a + b,
                                actions,
                                dict(kind='coordinated_position', indices=[ix, iy], edits=[edit_x, edit_y]),
                            )
                        )
        return sorted(candidates, key=lambda x: x[0], reverse=True)
    for i in eligible(cmds, env.cards, category):
        t, c, cell = cmds[i]
        name = env.cards[c]['name']
        if category == 'warden_timing':
            for j in ability_swaps(cmds, env.cards, i):
                changed = list(cmds)
                changed[i] = (t, *cmds[j][1:])
                changed[j] = (cmds[j][0], c, cell)
                actions = phase_search.compile_actions(changed)
                if actions and phase_search.warden_guard(cmds, changed, env.cards):
                    priority = timing_risk(trace, cmds[j][0]) if guided else rng.random()
                    candidates.append(
                        (
                            priority,
                            actions,
                            dict(card=name, indices=[i, j], kind='timing_swap', from_tick=t, to_tick=cmds[j][0]),
                        )
                    )
            continue
        if guided and category == 'spell_position':
            cells = spell_cells(trace, t, name, cell)
        elif guided and category == 'reserve_position':
            f = trace.by_tick.get(t)
            points = []
            if f:
                if name == 'Balloon Squad':
                    groups = group_rows(f)
                    points.extend(g['center'] for g in groups)
                    points.extend(
                        center(trace.buildings[a['target']])
                        for a in balloon_rows(f)
                        if a.get('target') in trace.buildings
                    )
                points.extend(b['position'] for b in parent['remaining'] if b['defense'] == (name == 'Balloon Squad'))
            cells = [replay_search.nearest_to_point(env, c, q) for q in points]
        elif guided and category == 'opening_position':
            # Use observed Queen/Duke target sequence, and actual nearby
            # defenses where quake was deployed. Propose nearby approach
            # points around the same real target, not a new untested aim line.
            f = trace.by_tick.get(t)
            cells = []
            if name == 'Earthquake' and f:
                near = [
                    trace.buildings[k]
                    for k in f['alive']
                    if dist(center(trace.buildings[k]), (cell % 50, cell // 50)) <= 8
                    and (trace.base.is_defense(trace.buildings[k]) or trace.buildings[k]['name'] in EXTRA)
                ]
                cells = [replay_search.nearest_to_point(env, c, center(b)) for b in near]
            else:
                hero = env._hero_type(name)
                observed = [
                    a
                    for f in trace.frames
                    if t < f['tick'] <= t + 256
                    for a in f['actors']
                    if a['team'] == 0 and a['data_id'] == hero and a.get('target') in trace.buildings
                ]
                for actor in observed:
                    target = center(trace.buildings[actor['target']])
                    for dx, dy in ((0, 0), (-3, 0), (3, 0), (0, -3), (0, 3)):
                        cells.append(replay_search.nearest_to_point(env, c, (target[0] + dx, target[1] + dy)))
        else:
            cells = [
                replay_search.nearest_allowed(env, c, (cell % 50 + dx, cell // 50 + dy))
                for dx in (-6, -4, -2, 0, 2, 4, 6)
                for dy in (-6, -4, -2, 0, 2, 4, 6)
            ]
            rng.shuffle(cells)
        for rank, new in enumerate(dict.fromkeys(cells)):
            # Same local spatial envelope for both arms. Different directions
            # and target hypotheses, not a larger search radius.
            if max(abs(new % 50 - cell % 50), abs(new // 50 - cell // 50)) > 6:
                continue
            actions = replacement(env, cmds, i, (t, c, new))
            if actions:
                # Round-robin across edits of different commands rather than
                # spend the whole quota on the first spell's alternatives.
                priority = -rank + rng.random() * 0.01
                candidates.append(
                    (
                        priority,
                        actions,
                        dict(card=name, indices=[i], kind='position', tick=t, from_cell=cell, to_cell=new),
                    )
                )
    return sorted(candidates, key=lambda x: x[0], reverse=True)


def choose_parents(folder, count):
    rows = json.loads((folder / 'refinement_parents.json').read_text())
    rows.append(json.loads((folder / 'best.json').read_text()))
    refined = json.loads((folder / 'refinement.json').read_text())
    rows.extend(
        dict(x['live'], candidate_id=x['candidate_id'], group=x['group'], privileged=True)
        for x in refined
        if x.get('score_equal') and x.get('live', {}).get('valid')
    )
    parents = []
    families = set()
    groups = set()
    ordered = sorted(
        (row for row in rows if row.get('privileged') is True and row['valid']),
        key=replay_search.finish_rank,
        reverse=True,
    )
    for distinct_group in (True, False):
        for row in ordered:
            family = strategic_search.coarse_family(row)
            group = row.get('group')
            if family in families or (distinct_group and group in groups):
                continue
            parents.append(row)
            families.add(family)
            groups.add(group)
            if len(parents) >= count:
                return parents
    return parents


def batch_unique(engine, env, jobs):
    """Reuse identical effective commands within this fixed native setup."""
    unique = {}
    for row in jobs:
        key = phase_search.effective(row['actions'], env.cards)
        if key in unique:
            row['batch_reused_from'] = unique[key]['id']
        else:
            unique[key] = row
    strategic_search.batch_candidates(engine, env, list(unique.values()))
    for row in jobs:
        if 'batch_reused_from' in row:
            first = unique[phase_search.effective(row['actions'], env.cards)]
            for field in ('batch', 'compile_error', 'batch_error'):
                if field in first:
                    row[field] = first[field]
    return len(unique)


def compare_base(engine, env, source, folder, args, prior=()):
    rng = random.Random(args.seed)
    parents = choose_parents(source, args.parents)
    jobs = []
    traces = []
    deficits = []
    known = {phase_search.effective(actions, env.cards) for actions in prior}
    for line in (source / 'exploration.jsonl').read_text().splitlines():
        row = json.loads(line)
        known.add(phase_search.effective(row['actions'], env.cards))
    for row in json.loads((source / 'refinement.json').read_text()):
        known.add(phase_search.effective(row['actions'], env.cards))
    for row in parents:
        known.add(phase_search.effective(row['actions'], env.cards))
    seen = {arm: set(known) for arm in ('guided', 'control')}
    for n, parent in enumerate(parents):
        trace = FlightTrace(env)
        observed = replay_search.execute(env, replay_search.signature(parent['actions']), observer=trace)
        if not observed['valid'] or any(observed[k] != parent[k] for k in ('stars', 'destruction', 'tick')):
            raise RuntimeError('Parent score mismatch')
        stats = trace.summary()
        with gzip.open(folder / f'parent_{n}.frames.json.gz', 'xt') as f:
            json.dump(dict(privileged=True, parent_id=parent['candidate_id'], frames=trace.frames), f)
        traces.append(dict(parent_id=parent['candidate_id'], score=score(observed), summary=stats))
        for category in CATEGORIES:
            pools = {}
            for arm in ('guided', 'control'):
                pool = []
                local = set(seen[arm])
                for _, actions, mutation in proposals(env, observed, trace, category, arm == 'guided', rng):
                    key = phase_search.effective(actions, env.cards)
                    if key in local:
                        continue
                    local.add(key)
                    pool.append((key, actions, mutation))
                    if len(pool) >= args.per_category:
                        break
                pools[arm] = pool
            budget = min(args.per_category, *(len(pool) for pool in pools.values()))
            if budget < args.per_category:
                deficits.append(
                    dict(
                        parent=n,
                        category=category,
                        matched=budget,
                        available={arm: len(pool) for arm, pool in pools.items()},
                    )
                )
            for arm, pool in pools.items():
                for key, actions, mutation in pool[:budget]:
                    seen[arm].add(key)
                    jobs.append(
                        dict(
                            id=f'{arm}:{len(jobs)}',
                            parent=n,
                            parent_id=parent['candidate_id'],
                            arm=arm,
                            category=category,
                            actions=actions,
                            mutation=mutation,
                            parent_score={k: observed[k] for k in ('stars', 'destruction', 'tick')},
                            counterfactual=phase_search.changes(parent['actions'], actions, env.cards),
                            privileged=True,
                        )
                    )
    multi3.write_json(folder / 'telemetry.json', traces)
    multi3.write_json(folder / 'parents.json', parents)
    t = clock()
    unique_batch = batch_unique(engine, env, jobs)
    batch_s = clock() - t
    archive = {arm: list(parents) for arm in seen}
    multi3.write_json(folder / 'candidates.json', jobs)
    t = clock()
    live_cache = {}
    for n in range(len(parents)):
        for category in CATEGORIES:
            for arm in seen:
                ranked = sorted(
                    (
                        x
                        for x in jobs
                        if x['parent'] == n
                        and x['category'] == category
                        and x['arm'] == arm
                        and apparent_success(x.get('batch', {}))
                    ),
                    key=lambda x: score(x['batch'], True)[:2],
                    reverse=True,
                )
                for row in ranked[: args.verify]:
                    key = phase_search.effective(row['actions'], env.cards)
                    if key in live_cache:
                        first, live = live_cache[key]
                        row['live_reused_from'] = first
                    else:
                        live = replay_search.execute(env, row['actions'])
                        live_cache[key] = (row['id'], live)
                    row['live'] = live
                    if live['valid']:
                        row['score_equal'] = score(live)[:2] == score(row['batch'], True)[:2]
                        row['delta'] = {k: live[k] - row['parent_score'][k] for k in ('stars', 'destruction', 'tick')}
                        if not row['score_equal']:
                            multi3.write_json(folder / 'candidates.json', jobs)
                            raise RuntimeError('Batch/live score difference')
                        archive[arm].append(dict(live, privileged=True, candidate_id=row['id']))
    verification_s = clock() - t
    multi3.write_json(folder / 'candidates.json', jobs)
    results = {}
    for arm, rows in archive.items():
        subset = [x for x in jobs if x['arm'] == arm]
        tested = [x for x in subset if 'live' in x]
        best = max(rows, key=replay_search.finish_rank)
        dest = folder / arm
        dest.mkdir()
        multi3.save_best(dest, env, best)
        valid = [x['live'] for x in tested if x['live']['valid']]
        screened = [x['batch'] for x in subset if apparent_success(x.get('batch', {}))]
        results[arm] = dict(
            proposals=len(subset),
            verified=len(tested),
            valid=len(valid),
            mean_verified_destruction=mean(x['destruction'] for x in valid) if valid else None,
            mean_verified_stars=mean(x['stars'] for x in valid) if valid else None,
            batch_apparent_success=len(screened),
            mean_batch_destruction_unverified=mean(x['destruction'] for x in screened) if screened else None,
            improved=sum(
                x.get('delta', {}).get('stars', 0) > 0
                or (x.get('delta', {}).get('stars') == 0 and x['delta']['destruction'] > 0)
                for x in tested
            ),
            triples=sum(x['live']['valid'] and x['live']['stars'] == 3 for x in tested),
            best=list(replay_search.finish_rank(best)[:2]),
            best_id=best['candidate_id'],
            by_category={
                cat: dict(
                    proposals=sum(x['category'] == cat for x in subset),
                    verified=sum(x['category'] == cat for x in tested),
                    valid=sum(x['category'] == cat and x['live']['valid'] for x in tested),
                    improved=sum(
                        x['category'] == cat
                        and x.get('delta') is not None
                        and (x['delta']['stars'], x['delta']['destruction']) > (0, 0)
                        for x in tested
                    ),
                    best=max(
                        (score(x['live'])[:2] for x in tested if x['category'] == cat and x['live']['valid']),
                        default=None,
                    ),
                )
                for cat in CATEGORIES
            },
        )
    return dict(
        parents=len(parents),
        baseline=list(replay_search.finish_rank(max(parents, key=replay_search.finish_rank))[:2]),
        batch_s=batch_s,
        verification_s=verification_s,
        unique_batch_candidates=unique_batch,
        unique_live_verifications=len(live_cache),
        deficits=deficits,
        arms=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=phase_search.BASES, default=['Base11', 'Base15'])
    parser.add_argument('--parents', type=int, default=3)
    parser.add_argument('--per-category', type=int, default=6)
    parser.add_argument('--verify', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=719)
    args = parser.parse_args()
    if min(args.parents, args.per_category, args.verify, args.workers) < 1 or len(set(args.bases)) != len(args.bases):
        parser.error('Positive budgets and distinct bases required')
    engine_rev = phase_search.validate_source(args.run)
    manifest = json.loads((args.run / 'summary.json').read_text())
    args.out.mkdir(parents=True)
    report = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine_rev,
        project=revision(multi3.REPO),
        source_run=str(args.run),
        seed=args.seed,
        parents=args.parents,
        per_category=args.per_category,
        verify=args.verify,
        bases={},
    )
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(args.workers) as native:
            if not getattr(native.pool, 'actor_visuals_available', False):
                raise RuntimeError('Native actor visuals required for route telemetry')
            for name in args.bases:
                folder = args.out / name
                folder.mkdir()
                setup, _ = multi3.prepare(native, 'bases/' + name + '.json')
                env = multi3.LaloEnv(native, setup)
                private = dict(setup=setup, cards=env.cards, engine=engine_rev)
                if digest(private) != manifest['bases'][name]['setup_hash']:
                    raise ValueError('Setup mismatch')
                multi3.write_json(folder / 'setup.json', private)
                _, prior = strategic_search.historical_rows(Path(manifest['source_run']), name)
                report['bases'][name] = compare_base(native, env, args.run / name, folder, args, prior)
                print(name, json.dumps(report['bases'][name]), flush=True)
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
