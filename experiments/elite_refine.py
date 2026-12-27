"""Private iterative elite refinement: native score, compatible edit reuse, fixed quotas."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import gzip
import json
from pathlib import Path
import random
from time import perf_counter as clock

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import multi3
import route_refine
import phase_search
import replay_search
import strategic_search
from engine_probe import digest, revision
from lalo_env import ABILITY_NAME
from candidate_benchmark import apparent_success
from replay_benchmark import document, score
from clash_sim import SimulationError
from localization import MessageError

CATEGORIES = ('combine', 'residual', 'timing', 'wave', 'local')


def load(path):
    return json.loads(path.read_text())


def pair_score(row):
    return row['stars'], row['destruction']


def command_key(env, row):
    return phase_search.effective(row['actions'], env.cards)


def compatible_patch(base, changed, current):
    """Apply a same-slot patch only when all affected commands are untouched."""
    if len(base) != len(changed) or len(base) != len(current):
        return None
    if any(a[0] != b[0] or a[0] != c[0] for a, b, c in zip(base, changed, current)):
        return None
    if any(a[1] != c[1] for a, c in zip(base, current)):
        return None
    indices = [i for i, (a, b) in enumerate(zip(base, changed)) if a != b]
    if not indices or any(current[i] != base[i] for i in indices):
        return None
    result = list(current)
    for i in indices:
        result[i] = changed[i]
    return tuple(result)


def beam_parents(env, archive, expanded, width):
    """Best first, then a different opening/entry family if available."""
    ordered = sorted(
        (x for x in archive if command_key(env, x) not in expanded), key=replay_search.finish_rank, reverse=True
    )
    chosen = []
    families = set()
    keys = set()
    for diverse in (True, False):
        for row in ordered:
            key = command_key(env, row)
            family = strategic_search.coarse_family(row)
            # Diversity must not consume the entire exploitation budget
            # on substantially weaker families.
            competitive = not chosen or (
                row['stars'] == chosen[0]['stars'] and row['destruction'] >= chosen[0]['destruction'] - 5
            )
            if key in keys or (diverse and (family in families or not competitive)):
                continue
            chosen.append(row)
            keys.add(key)
            families.add(family)
            if len(chosen) == width:
                return chosen
    return chosen


def timing_proposals(env, parent, rng):
    actions = replay_search.signature(parent['actions'])
    orders = [
        x
        for x in replay_search.orders(actions, env.cards)
        if env.cards[x[2]]['name']
        in ('Haste', 'Freeze', 'Overgrowth', ABILITY_NAME.format('Grand Warden'), 'Balloon Squad', 'Minion', 'Archer')
    ]
    candidates = [(i, t, c, dt) for i, t, c, _ in orders for dt in (-128, -64, -32, -16, 16, 32, 64, 128)]
    rng.shuffle(candidates)
    for i, t, c, dt in candidates:
        after = replay_search.retime(actions, env.cards, i, dt)
        if after is not None:
            yield after, dict(kind='retime', card=env.cards[c]['name'], tick=t, shift_ticks=dt)


def wave_proposals(env, parent):
    """Move a coherent first wave together, or change its split; Warden stays attached."""
    commands = command_key(env, parent)
    names = [env.cards[c]['name'] for _, c, _ in commands]
    balloons = [i for i, n in enumerate(names) if n == 'Balloon Squad']
    if not balloons or 'Grand Warden' not in names:
        return
    w = names.index('Grand Warden')
    escort = balloons[:3]
    if abs(commands[w][0] - commands[escort[0]][0]) > 500:
        return
    group = sorted(
        set(
            escort
            + [w]
            + [
                i
                for i, n in enumerate(names)
                if n == 'Ice Hound' and abs(commands[i][0] - commands[escort[0]][0]) <= 500
            ]
        )
    )
    for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-5, 0), (5, 0), (0, -5), (0, 5)):
        for mode, indices in (('entry_shift', group), ('split', escort[1:])):
            updated = list(commands)
            for i in indices:
                t, c, cell = commands[i]
                updated[i] = (t, c, replay_search.nearest_allowed(env, c, (cell % 50 + dx, cell // 50 + dy)))
            if tuple(updated) != commands and phase_search.warden_guard(commands, updated, env.cards):
                actions = phase_search.compile_actions(updated)
                if actions:
                    yield actions, dict(kind=mode, indices=indices, offset=[dx, dy])


def local_proposals(env, parent, trace, rng):
    streams = []

    def stream(category, guided):
        for _, actions, mutation in route_refine.proposals(env, parent, trace, category, guided, rng):
            yield actions, dict(mutation, guide=guided, category=category)

    for category in route_refine.CATEGORIES:
        if category == 'warden_timing':
            continue
        for guided in (True, False):
            streams.append(stream(category, guided))
    while streams:
        next_streams = []
        for stream in streams:
            proposal = next(stream, None)
            if proposal is not None:
                yield proposal
                next_streams.append(stream)
        streams = next_streams


def combine_proposals(env, parent, patches):
    current = command_key(env, parent)
    for base, changed, origin in patches:
        after = compatible_patch(base, changed, current)
        if after and phase_search.warden_guard(current, after, env.cards):
            actions = phase_search.compile_actions(after)
            if actions:
                yield actions, dict(kind='reuse_verified_edit', origin=origin)


def initial_data(env, source, strategic):
    parents = load(source / 'parents.json')
    if not parents or any(not row.get('valid') or row.get('privileged') is not True for row in parents):
        raise ValueError('Require verified private route parents')
    archive = [dict(row, candidate_id='route_parent:' + str(i)) for i, row in enumerate(parents)]
    patches = []
    route_rows = load(source / 'candidates.json')
    known = set()
    for row in route_rows:
        known.add(command_key(env, row))
        if row.get('score_equal') and row.get('live', {}).get('valid'):
            live = dict(row['live'], candidate_id='route:' + row['id'], privileged=True)
            archive.append(live)
            if pair_score(live) >= pair_score(parents[row['parent']]):
                patches.append((command_key(env, parents[row['parent']]), command_key(env, row), live['candidate_id']))
    for row in load(strategic / 'refinement.json'):
        known.add(command_key(env, row))
    for line in (strategic / 'exploration.jsonl').read_text().splitlines():
        known.add(command_key(env, json.loads(line)))
    known.update(command_key(env, row) for row in archive)
    return archive, patches, known


def shortlist(jobs, idx, count):
    ranked = sorted(
        (x for x in jobs if x['parent'] == idx and apparent_success(x.get('batch', {}))),
        key=lambda x: score(x['batch'], True)[:2],
        reverse=True,
    )
    chosen = ranked[: max(1, count // 2)]
    for cat in CATEGORIES:
        if len(chosen) >= count:
            break
        first = next((x for x in ranked if x['category'] == cat and x not in chosen), None)
        if first is not None:
            chosen.append(first)
    chosen.extend(x for x in ranked if x not in chosen and len(chosen) < count)
    return chosen


def evaluate_live(env, row, parent):
    trace = {}
    live = replay_search.execute(copy(env), row['actions'], trace=trace)
    row['live'] = live
    row['execution_trace'] = trace
    row['live_verified'] = bool(live['valid'])
    row['executed_all'] = phase_search.effective(row['actions'], env.cards) == phase_search.effective(
        trace['executed_actions'], env.cards
    )
    row['score_equal'] = None
    if live['valid']:
        row['delta'] = {k: live[k] - parent[k] for k in ('stars', 'destruction', 'tick')}
        if apparent_success(row.get('batch', {})):
            row['score_equal'] = score(live)[:2] == score(row['batch'], True)[:2]


def diagnose_mismatch(native, env, row):
    live = row['live']
    repeat = replay_search.execute(copy(env), row['actions'])
    audit = dict(
        id=row['id'],
        category=row['category'],
        mutation=row['mutation'],
        batch=score(row['batch'], True),
        live=score(live),
        executed_all=row['executed_all'],
        requested_count=len(command_key(env, row)),
        executed_count=len(command_key(env, live)),
        repeat=score(repeat) if repeat.get('valid') else repeat,
        repeat_matches=repeat == live,
        termination=row['execution_trace'].get('termination'),
        probes={},
    )
    # Two distinct probes isolate a live-truncated command suffix from a
    # different endpoint. Neither is used as an elite score.
    if audit['repeat_matches']:
        probes = [
            ('executed_natural', live['actions'], None),
            ('executed_exact_endpoint', live['actions'], live['tick']),
        ]
        if not audit['executed_all']:
            probes.append(('requested_natural', row['actions'], None))
        for label, actions, endpoint in probes:
            try:
                reply = native.pool.run(document(env, actions, endpoint))
                audit['probes'][label] = dict(
                    score=score(reply, True), status=reply.get('status'), pending=reply.get('pendingCommands')
                )
            except (SimulationError, MessageError) as exc:
                audit['probes'][label] = dict(error=str(exc))
    return audit


def evaluate_round(native, env, jobs, parents, args, screening, log):
    """Batch is only a shortlist. A parity failure disables it for this run."""
    batch_s = 0.0
    before = screening['enabled']
    if before:
        t = clock()
        strategic_search.batch_candidates(native, env, jobs)
        batch_s = clock() - t
        multi3.write_json(log, jobs)
    t = clock()
    if before:
        for idx, parent in enumerate(parents):
            for row in shortlist(jobs, idx, args.verify):
                evaluate_live(env, row, parent)
                if row['score_equal'] is False:
                    # Persist the counterexample before doing any more work.
                    multi3.write_json(log, jobs)
                    audit = diagnose_mismatch(native, env, row)
                    row['parity_audit'] = audit
                    multi3.write_json(log, jobs)
                    if not audit['repeat_matches']:
                        raise RuntimeError('Live replay is non-deterministic; no elite admission')
                    screening['enabled'] = False
                    screening['failure'] = audit
                    print('Batch screening disabled; full live fallback:', json.dumps(audit), flush=True)
                    break
            if not screening['enabled']:
                break
    if not screening['enabled']:
        # Run *all* remaining jobs, including those batch would have rejected.
        # Previously completed live results are reused. The batch score never
        # decides the winner or legality once screening has been disabled.
        pending = [row for row in jobs if 'live' not in row]

        def run(row):
            evaluate_live(env, row, parents[row['parent']])

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run, pending))
    multi3.write_json(log, jobs)
    return batch_s, clock() - t, ('batch' if screening['enabled'] else 'fallback_live' if before else 'live_only')


def search(native, env, source, strategic, folder, args, prior, screening):
    archive, patches, seen = initial_data(env, source, strategic)
    seen.update(phase_search.effective(a, env.cards) for a in prior)
    initial = max(archive, key=replay_search.finish_rank)
    multi3.write_json(folder / 'initial_archive.json', archive)
    expanded = set()
    history = []
    rng = random.Random(args.seed)
    for generation in range(args.rounds):
        parents = beam_parents(env, archive, expanded, args.width)
        if not parents or initial['stars'] == 3 or max(archive, key=replay_search.finish_rank)['stars'] == 3:
            break
        jobs = []
        parent_stats = []
        for idx, parent in enumerate(parents):
            expanded.add(command_key(env, parent))
            trace = route_refine.FlightTrace(env)
            measured = replay_search.execute(env, replay_search.signature(parent['actions']), observer=trace)
            if not measured['valid'] or score(measured) != score(parent):
                raise RuntimeError('Parent score mismatch')
            telemetry = trace.summary()
            with gzip.open(folder / f'round{generation}_parent{idx}.json.gz', 'xt') as f:
                json.dump(dict(privileged=True, parent_id=parent['candidate_id'], frames=trace.frames), f)
            parent_stats.append(
                dict(
                    id=parent['candidate_id'], score=score(parent), remaining=measured['remaining'], telemetry=telemetry
                )
            )
            residual = list(replay_search.finishing_proposals(env, measured))
            rng.shuffle(residual)
            streams = {
                'combine': combine_proposals(env, measured, patches),
                'residual': iter(residual),
                'timing': timing_proposals(env, measured, rng),
                'wave': wave_proposals(env, measured),
                'local': local_proposals(env, measured, trace, rng),
            }
            # Empty streams reallocate to others within the same parent cap.
            cap = args.per_category * len(CATEGORIES)
            counts = Counter()
            active = list(CATEGORIES)
            while active and sum(counts.values()) < cap:
                remaining = []
                for cat in active:
                    if sum(counts.values()) >= cap:
                        break
                    for actions, mutation in streams[cat]:
                        key = phase_search.effective(actions, env.cards)
                        if key in seen or not phase_search.warden_guard(command_key(env, parent), key, env.cards):
                            continue
                        seen.add(key)
                        jobs.append(
                            dict(
                                id=f'elite:{generation}:{len(jobs)}',
                                parent=idx,
                                parent_id=parent['candidate_id'],
                                category=cat,
                                actions=actions,
                                mutation=mutation,
                                privileged=True,
                                parent_score=score(parent),
                                counterfactual=phase_search.changes(parent['actions'], actions, env.cards),
                            )
                        )
                        counts[cat] += 1
                        remaining.append(cat)
                        break
                active = remaining
            parent_stats[-1]['counts'] = dict(counts)
        multi3.write_json(folder / f'round{generation}_parents.json', parent_stats)
        batch_s, verification_s, evaluation_mode = evaluate_round(
            native, env, jobs, parents, args, screening, folder / f'round{generation}_candidates.json'
        )
        # Admit only complete valid live results; batch parity is mandatory
        # only while batch screening remains enabled for this round.
        valid = [
            x for x in jobs if x.get('live_verified') and (evaluation_mode != 'batch' or x.get('score_equal') is True)
        ]
        for row in valid:
            parent = parents[row['parent']]
            live = row['live']
            seen.add(command_key(env, live))
            archive.append(dict(live, privileged=True, candidate_id=row['id']))
            if pair_score(live) >= pair_score(parent):
                patches.append((command_key(env, parent), command_key(env, live), row['id']))
        best = max(archive, key=replay_search.finish_rank)
        result = dict(
            round=generation,
            parents=[x['candidate_id'] for x in parents],
            proposals=len(jobs),
            verified=sum('live' in x for x in jobs),
            valid=len(valid),
            improvements=sum((x['delta']['stars'], x['delta']['destruction']) > (0, 0) for x in valid),
            triples=sum(x['live']['stars'] == 3 for x in valid),
            batch_mismatches=sum(x.get('score_equal') is False for x in jobs),
            evaluation_mode=evaluation_mode,
            counts=dict(Counter(x['category'] for x in jobs)),
            best=score(best),
            best_id=best['candidate_id'],
            batch_s=batch_s,
            verification_s=verification_s,
        )
        history.append(result)
        print(folder.name, json.dumps(result), flush=True)
        multi3.write_json(folder / 'rounds.json', history)
    best = max(archive, key=replay_search.finish_rank)
    multi3.save_best(folder, env, best)
    return dict(
        baseline=score(initial),
        best=score(best),
        best_id=best['candidate_id'],
        proposals=sum(x['proposals'] for x in history),
        verified=sum(x['verified'] for x in history),
        triples=sum(x['triples'] for x in history),
        rounds=history,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=phase_search.BASES, default=['Base15', 'Base11'])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--width', type=int, default=2)
    parser.add_argument('--per-category', type=int, default=6)
    parser.add_argument('--verify', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=811)
    parser.add_argument('--live-only', action='store_true', help='Skip batch screening; evaluate every proposal live')
    args = parser.parse_args()
    if min(args.rounds, args.width, args.per_category, args.verify, args.workers) < 1 or len(set(args.bases)) != len(
        args.bases
    ):
        parser.error('Positive budgets and distinct bases required')
    engine = phase_search.validate_source(args.run)
    manifest = load(args.run / 'summary.json')
    strategic = Path(manifest['source_run'])
    if phase_search.validate_source(strategic) != engine:
        raise ValueError('Strategic source mismatch')
    source = Path(load(strategic / 'summary.json')['source_run'])
    args.out.mkdir(parents=True)
    report = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine,
        project=revision(multi3.REPO),
        source_run=str(args.run),
        seed=args.seed,
        width=args.width,
        rounds=args.rounds,
        per_category=args.per_category,
        verify=args.verify,
        workers=args.workers,
        bases={},
    )
    screening = dict(enabled=not args.live_only)
    report['screening'] = screening
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(args.workers) as native:
            if not getattr(native.pool, 'actor_visuals_available', False):
                raise RuntimeError('Native actor visuals required')
            for name in args.bases:
                folder = args.out / name
                folder.mkdir()
                setup, _ = multi3.prepare(native, 'bases/' + name + '.json')
                env = multi3.LaloEnv(native, setup)
                private = dict(setup=setup, cards=env.cards, engine=engine)
                if json.loads(json.dumps(private)) != load(args.run / name / 'setup.json'):
                    raise ValueError('Setup mismatch')
                if digest(private) != load(strategic / 'summary.json')['bases'][name]['setup_hash']:
                    raise ValueError('Strategic setup mismatch')
                multi3.write_json(folder / 'setup.json', private)
                _, prior = strategic_search.historical_rows(source, name)
                report['bases'][name] = search(
                    native, env, args.run / name, strategic / name, folder, args, prior, screening
                )
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
