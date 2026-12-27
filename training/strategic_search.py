"""Private full-rollout portfolio: independent hero openings + verified batch refinement.

Geometry proposes candidates; only native full live rollouts establish elites.
No new battle mechanics or public state features are introduced.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import product
import json
from math import dist
from pathlib import Path
import random
from time import perf_counter as clock
from statistics import mean

import multi3
import phase_search
import replay_search
import strength_probe as strength
from base_map import center, line_distance, angle_between
from candidate_benchmark import apparent_success
from replay_benchmark import document, score
from engine_probe import digest, revision
from lalo_tactics import Layout
from localization import MessageError
from clash_sim import SimulationError

CONCEPTS = ('hall', 'air_defense', 'sweeper', 'splash_cluster', 'funnel', 'corridor')


def separated(items, rank, limit=8, radius=5):
    """Spatially diverse objective anchors, ranked only as proposals."""
    selected = []
    for b in sorted(items, key=lambda b: (-rank(b), b['id'])):
        if all(dist(center(b), center(old)) >= radius for old in selected):
            selected.append(b)
        if len(selected) >= limit:
            break
    return selected


def anchors(layout, concept, entry):
    base = layout.base
    buildings = [b for b in base.buildings if b['name'] != 'Hidden Tesla']
    defenses = [b for b in buildings if layout.defense(b)]
    air = [b for b in defenses if base.air_threat(b) > 0]

    def cluster(b):
        return sum(base.value(x) for x in defenses if dist(center(x), center(b)) <= 4)

    if concept == 'hall':
        return [b for b in buildings if b['name'] == 'Town Hall'] or separated(defenses, cluster)
    if concept == 'air_defense':
        return separated([b for b in buildings if b['name'] == 'Air Defense'] or air, cluster, radius=3)
    if concept == 'sweeper':
        return separated([b for b in buildings if b['name'] == 'Air Sweeper'] or air, cluster, radius=3)
    if concept == 'splash_cluster':
        return separated(air, lambda b: cluster(b) + base.value(b))
    if concept == 'funnel':
        return separated(buildings, lambda b: -dist(center(b), base.nearest_cell(center(b))) + base.value(b) * 0.2)
    if concept == 'corridor':
        return separated(air, lambda b: base.value(b) - line_distance(center(b), entry, base.center) * 0.8)
    raise ValueError(concept)


def queen_edges(layout, target):
    """Approximate first aim direction from nearby buildings; not a native trajectory."""
    base = layout.base
    visible = [b for b in base.buildings if b['name'] != 'Hidden Tesla']

    def cost(edge):
        pos = (edge[0] + 0.5, edge[1] + 0.5)
        first = center(min(visible, key=lambda b: dist(pos, center(b))))
        a = (first[0] - pos[0], first[1] - pos[1])
        b = (target[0] - pos[0], target[1] - pos[1])
        return angle_between(a, b) * 0.12 + dist(pos, target) * 0.5

    return sorted(layout.edges, key=lambda edge: (cost(edge), edge))


def geometry(layout, concept, n):
    base = layout.base
    edges = layout.edges
    entry_hint = edges[n % len(edges)]
    targets = anchors(layout, concept, entry_hint)
    if not targets:
        raise ValueError(f'No anchors for {concept}')
    target = targets[(n // 2) % len(targets)]
    aim = center(target)
    options = queen_edges(layout, aim)
    queen = options[n % min(6, len(options))]
    # Independently locate Duke and spell objectives. Force no particular
    # native target selection; the subsequent simulation must measure it.
    defense = [b for b in base.buildings if layout.defense(b) and b['name'] != 'Hidden Tesla']
    nearby = sorted(defense, key=lambda b: (dist(center(b), aim), -base.value(b), b['id']))
    quake = center(nearby[n % min(4, len(nearby))]) if nearby and n % 3 else aim
    duke_targets = sorted(defense, key=lambda b: (-base.value(b) + 0.35 * dist(center(b), quake), b['id']))
    if concept in ('funnel', 'corridor'):
        duke_targets = sorted(defense, key=lambda b: (dist(center(b), entry_hint) - base.value(b), b['id']))
    duke_goal = center(duke_targets[n % min(5, len(duke_targets))]) if duke_targets else quake
    duke_options = sorted(edges, key=lambda edge: (dist(edge, duke_goal), edge))
    # Prefer different edges; occasionally intentionally allow nearby cooperation.
    if n % 3 != 0:
        separated_edges = [e for e in duke_options if dist(e, queen) >= 5]
        duke_options = separated_edges or duke_options
    duke = duke_options[(n // 2) % min(4, len(duke_options))]
    mode = ('near_duke', 'near_queen', 'opposite_queen', 'independent')[n % 4]
    if mode == 'near_duke':
        entry = min(edges, key=lambda e: dist(e, duke))
    elif mode == 'near_queen':
        entry = min(edges, key=lambda e: dist(e, queen))
    elif mode == 'opposite_queen':
        entry = max(edges, key=lambda e: dist(e, queen))
    else:
        entry = entry_hint
    return dict(
        duke=duke,
        queen=queen,
        quake=quake,
        queen_aim=aim,
        objective=target['name'],
        objective_id=target['id'],
        intended_duke_target=duke_goal,
        entry_mode=mode,
        entry_slot=edges.index(entry),
    )


def plan_key(plan):
    return tuple(tuple(plan[k]) for k in ('duke', 'queen', 'quake', 'queen_aim')) + (plan['entry_slot'],)


def pairs(layout, per_concept, seed):
    rng = random.Random(seed)
    seen = set()
    for concept in CONCEPTS:
        for i in range(per_concept):
            for attempt in range(250):
                n = i + attempt * per_concept
                plan = geometry(layout, concept, n)
                identity = plan_key(plan)
                if identity not in seen:
                    seen.add(identity)
                    break
            else:
                raise RuntimeError(f'Unable to generate distinct strategic geometry: {concept}')
            params = {k: rng.choice(v) for k, v in multi3.CHOICES.items()}
            params.update(
                style=('itzu', 'selinho')[i % 2],
                formation='concentrated',
                wave_gap=(0.55, 1.1)[(i // 2) % 2],
                protection=True,
                reinforce=bool(i % 2),
                burst=(6, 8, 10, 12)[i % 4],
                quake_time=(1.3, 3.2, 5.5)[i % 3],
                queen_time=(2.0, 3.0, 4.0, 5.0)[i % 4],
                entry_slot=plan['entry_slot'],
            )
            # Matched controller genome and entry; coupled original line vs
            # independent opening geometry (including aim target).
            baseline = layout.openings[(i + CONCEPTS.index(concept) * per_concept) % len(layout.openings)]
            baseline = dict(baseline, queen_aim=baseline['quake'], entry_slot=plan['entry_slot'])
            yield concept, params, baseline, plan


def single_rollout(env, layout, params, plan, seed):
    # Private plan injection does not mutate base Layout or public policies.
    local = copy(layout)
    local.openings = [dict(plan)]
    return strength.fight(copy(env), local, seed, dict(params, opening=0))


def coarse_family(row):
    # Three deployment sectors, not every one-tile coordinate variation.
    return tuple(None if pos is None else (pos[0] // 5, pos[1] // 5) for pos in replay_search.root_family(row))


def report_rows(rows):
    valid = [x for x in rows if x.get('valid', not x['rejected'])]
    best = max(valid, key=multi3.rank) if valid else None
    return dict(
        games=len(rows),
        valid=len(valid),
        best=list(multi3.rank(best)[:2]) if best else None,
        mean_damage=mean(x['destruction'] for x in valid) if valid else None,
        triples=sum(x['stars'] == 3 for x in valid),
        unique_commands=len({digest(x['moves']) for x in valid}),
        coarse_families=len({coarse_family(x) for x in valid}),
    )


def exploration(env, layout, args, folder):
    rows = []
    with (folder / 'exploration.jsonl').open('x') as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, (concept, params, baseline, plan) in enumerate(pairs(layout, args.per_concept, args.seed)):

            def run(item):
                mode, geom = item
                seed = 2 * index + (mode == 'independent') + 1
                row = single_rollout(env, layout, params, geom, seed)
                row.update(
                    source='strategic_search',
                    mode=mode,
                    concept=concept,
                    geometry=geom,
                    pair=index,
                    valid=not row['rejected'],
                    candidate_id=f'{mode}:{index}',
                )
                return row

            for row in pool.map(run, (('coupled', baseline), ('independent', plan))):
                rows.append(row)
                log.write(json.dumps(row) + '\n')
                log.flush()
                print(folder.name, row['mode'], concept, row['seed'], row['stars'], row['destruction'], flush=True)
    stats = {mode: report_rows([x for x in rows if x['mode'] == mode]) for mode in ('coupled', 'independent')}
    stats['by_concept'] = {
        c: {
            mode: report_rows([x for x in rows if x['mode'] == mode and x['concept'] == c])
            for mode in ('coupled', 'independent')
        }
        for c in CONCEPTS
    }
    wins = Counter()
    for a, b in zip(rows[::2], rows[1::2]):
        if not (a['valid'] and b['valid']):
            wins['invalid_pair'] += 1
        else:
            av, bv = multi3.rank(a)[:2], multi3.rank(b)[:2]
            wins['independent_win' if bv > av else 'coupled_win' if av > bv else 'tie'] += 1
    stats['paired'] = dict(wins)
    return rows, stats


def historical_rows(source, name):
    folder = source / name
    manifest = json.loads((source / 'summary.json').read_text())
    rows, known = [], set()
    for arm in manifest['bases'][name]['arms']:
        armfolder = folder / arm
        for row in json.loads((armfolder / 'parents.json').read_text()) + [
            json.loads(line) for line in (armfolder / 'trials.jsonl').read_text().splitlines()
        ]:
            if row.get('privileged') is not True:
                raise ValueError('Non-private source row')
            if row.get('valid'):
                rows.append(dict(row, candidate_id=f'history:{arm}:{row["seed"]}'))
            # include invalid proposals in deduplication
            for key in ('actions', 'proposed_actions'):
                if row.get(key):
                    known.add(tuple(tuple(x) for x in row[key]))
    original = Path(manifest['source_run']) / name / 'trials.json'
    if original.is_file():
        for row in json.loads(original.read_text()):
            for key in ('actions', 'proposed_actions'):
                if row.get(key):
                    known.add(tuple(tuple(x) for x in row[key]))
    return rows, known


def pick_parents(historical, explored, count):
    old = {}
    for row in historical:
        root = row['root_seed']
        if root not in old or replay_search.finish_rank(row) > replay_search.finish_rank(old[root]):
            old[root] = row
    selected = [(f'historical:{root}', row) for root, row in sorted(old.items())]
    used = {coarse_family(row) for _, row in selected}
    eligible = sorted((x for x in explored if x['valid']), key=multi3.rank, reverse=True)
    concepts = set()
    fresh = []

    def add(row):
        selected.append((f'fresh:{row["concept"]}', row))
        fresh.append(row)
        concepts.add(row['concept'])
        used.add(coarse_family(row))

    if eligible:
        add(eligible[0])  # never discard the strongest new full rollout
    # Reserve some local improvement for new independent concepts even
    # if the coupled controls have the stronger initial scores.
    for row in eligible:
        if len(fresh) >= count or sum(x['mode'] == 'independent' for x in fresh) >= max(1, count // 2):
            break
        if row['mode'] == 'independent' and row['concept'] not in concepts and coarse_family(row) not in used:
            add(row)
    for row in eligible:
        if len(fresh) >= count:
            break
        if row['concept'] not in concepts and coarse_family(row) not in used:
            add(row)
    return selected


def batch_candidates(engine, env, jobs):
    docs, slots = [], []
    for row in jobs:
        commands = phase_search.effective(row['actions'], env.cards)
        if any(not env.cell_mask(c)[cell] for _, c, cell in commands):
            row['compile_error'] = 'static placement mask'
            continue
        try:
            docs.append(document(env, row['actions']))
            slots.append(row)
        except MessageError as exc:
            row['compile_error'] = str(exc)
    if not docs:
        return
    try:
        replies = engine.pool.run_many(docs)
        if len(replies) != len(slots):
            raise RuntimeError('Unexpected batch response count')
        for row, reply in zip(slots, replies):
            row['batch'] = reply
    except SimulationError as exc:
        if not str(exc).startswith('The engine rejected the request (status '):
            raise
        for row, doc in zip(slots, docs):
            try:
                row['batch'] = engine.pool.run(doc)
            except SimulationError as error:
                if not str(error).startswith('The engine rejected the request (status '):
                    raise
                row['batch_error'] = str(error)


def exploit(engine, env, selected, known, args, folder):
    rng = random.Random(args.seed + 991)
    parents, archive, jobs, shortages = [], [], [], []
    for group, row in selected:
        measured = replay_search.execute(env, replay_search.signature(row['actions']))
        if not measured['valid'] or any(measured[k] != row[k] for k in ('stars', 'destruction', 'tick')):
            raise RuntimeError(f'Parent reference mismatch: {group}')
        measured.update(candidate_id=row['candidate_id'], group=group, privileged=True)
        parents.append(measured)
        archive.append(measured)
        for phase in phase_search.PHASES:
            for n in range(args.batch_per_phase):
                count = 1 + n % 2
                operator = phase_search.OPERATORS[n % len(phase_search.OPERATORS)]
                for _ in range(500):
                    proposal = phase_search.mutate(env, measured, rng, phase, operator, count)
                    if proposal is None:
                        continue
                    actions, mutation = proposal
                    key = phase_search.effective(actions, env.cards)
                    if key in known:
                        continue
                    known.add(key)
                    jobs.append(
                        dict(
                            candidate_id=f'batch:{len(jobs)}',
                            parent_id=measured['candidate_id'],
                            group=group,
                            phase=phase,
                            mutation=mutation,
                            actions=actions,
                            parent_score={k: measured[k] for k in ('stars', 'destruction', 'tick')},
                            counterfactual=phase_search.changes(measured['actions'], actions, env.cards),
                            privileged=True,
                        )
                    )
                    break
                else:
                    shortages.append(dict(group=group, phase=phase, count=count, operator=operator))
    multi3.write_json(folder / 'refinement_parents.json', parents)
    t = clock()
    batch_candidates(engine, env, jobs)
    batch_s = clock() - t
    multi3.write_json(folder / 'refinement.json', jobs)
    verified = 0
    t = clock()
    for group, phase in product([g for g, _ in selected], phase_search.PHASES):
        ranked = sorted(
            (
                x
                for x in jobs
                if x['group'] == group and x['phase'] == phase and x.get('batch') and apparent_success(x['batch'])
            ),
            key=lambda x: score(x['batch'], True)[:2],
            reverse=True,
        )
        for row in ranked[: args.verify_per_group]:
            trace = {}
            live = replay_search.execute(env, row['actions'], trace=trace)
            row['live'] = live
            row['execution_trace'] = trace
            verified += 1
            if live['valid']:
                row['score_equal'] = score(live)[:2] == score(row['batch'], True)[:2]
                row['delta'] = {k: live[k] - row['parent_score'][k] for k in ('stars', 'destruction', 'tick')}
                if row['score_equal']:
                    archive.append(dict(live, candidate_id=row['candidate_id'], group=group, privileged=True))
                else:
                    # Any differing batch score invalidates the screening
                    # decision for this base. Keep diagnostics, fail closed.
                    multi3.write_json(folder / 'refinement.json', jobs)
                    raise RuntimeError(f'Batch/live score mismatch: {row["candidate_id"]}')
    verify_s = clock() - t
    multi3.write_json(folder / 'refinement.json', jobs)
    best = max(archive, key=replay_search.finish_rank)
    multi3.save_best(folder, env, best)
    return dict(
        parents=len(parents),
        batch_candidates=len(jobs),
        shortages=shortages,
        batch_s=batch_s,
        verify_s=verify_s,
        verified=verified,
        valid_verified=sum(x.get('live', {}).get('valid', False) for x in jobs),
        invalid_verified=sum('live' in x and not x['live']['valid'] for x in jobs),
        parents_best=list(replay_search.finish_rank(max(parents, key=replay_search.finish_rank))[:2]),
        best=list(replay_search.finish_rank(best)[:2]),
        best_id=best['candidate_id'],
        verified_triples=sum(x.get('live', {}).get('valid', False) and x['live']['stars'] == 3 for x in jobs),
        archive=report_rows(archive),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Completed phase_search source')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=phase_search.BASES, default=list(phase_search.BASES))
    parser.add_argument('--per-concept', type=int, default=8)
    parser.add_argument('--fresh-parents', type=int, default=4)
    parser.add_argument('--batch-per-phase', type=int, default=4)
    parser.add_argument('--verify-per-group', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=601)
    args = parser.parse_args()
    if min(args.per_concept, args.fresh_parents, args.batch_per_phase, args.verify_per_group, args.workers) < 1 or len(
        set(args.bases)
    ) != len(args.bases):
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
        per_concept=args.per_concept,
        fresh_parents=args.fresh_parents,
        batch_per_phase=args.batch_per_phase,
        verify_per_group=args.verify_per_group,
        workers=args.workers,
        bases={},
    )
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(args.workers) as native:
            for name in args.bases:
                folder = args.out / name
                folder.mkdir()
                setup, _ = multi3.prepare(native, 'bases/' + name + '.json')
                env = multi3.LaloEnv(native, setup)
                private = dict(setup=setup, cards=env.cards, engine=engine_rev)
                setup_hash = digest(private)
                if manifest['bases'][name]['setup_hash'] != setup_hash:
                    raise ValueError('Setup mismatch')
                multi3.write_json(folder / 'setup.json', private)
                layout = Layout(env, diagnostic_full=True)
                t = clock()
                rows, stats = exploration(env, layout, args, folder)
                exploration_s = clock() - t
                old, raw = historical_rows(args.run, name)
                known = {phase_search.effective(actions, env.cards) for actions in raw}
                known.update(phase_search.effective(x['actions'], env.cards) for x in rows)
                selected = pick_parents(old, rows, args.fresh_parents)
                refinement = exploit(native, env, selected, known, args, folder)
                refinement['historical_best'] = list(
                    replay_search.finish_rank(max(old, key=replay_search.finish_rank))[:2]
                )
                triple_rows = [x for x in rows if x['valid'] and x['stars'] == 3]
                for item in json.loads((folder / 'refinement.json').read_text()):
                    live = item.get('live')
                    if live and live['valid'] and item.get('score_equal') and live['stars'] == 3:
                        triple_rows.append(dict(live, candidate_id=item['candidate_id']))
                saved = []
                families = set()
                for row in sorted(triple_rows, key=multi3.rank, reverse=True):
                    family = coarse_family(row)
                    if family in families:
                        continue
                    families.add(family)
                    target = folder / 'verified_triples' / str(len(saved))
                    target.mkdir(parents=True)
                    multi3.save_best(target, env, row)
                    saved.append(row['candidate_id'])
                refinement['verified_distinct_coarse_triples'] = saved
                report['bases'][name] = dict(
                    setup_hash=setup_hash, exploration=stats, exploration_s=exploration_s, refinement=refinement
                )
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as e:
        report.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
