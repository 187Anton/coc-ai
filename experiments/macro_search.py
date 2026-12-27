"""Private main-army replanning after measured elite openings, full native horizon.

No policy/termination changes are enabled in the public controller. All new
scores use the same explicit full-horizon evaluator, including reference runs.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from math import dist
import json
from pathlib import Path
from statistics import mean
from time import perf_counter as clock

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import multi3
import elite_refine
import phase_search
import replay_search
import strength_probe as strength
from lalo_tactics import Layout, route_cost
from engine_probe import revision
from replay_benchmark import document, score
from clash_sim import SimulationError
from localization import MessageError

PROFILES = (
    dict(
        name='dense_fast',
        style='itzu',
        burst=10,
        spacing=1.0,
        wave_gap=0.55,
        interval=1.5,
        roots=10,
        tome=8,
        freeze_gap=5,
        reinforce=True,
    ),
    dict(
        name='staged_reserve',
        style='selinho',
        burst=6,
        spacing=1.5,
        wave_gap=1.1,
        interval=3.0,
        roots=17,
        tome=11,
        freeze_gap=6,
        reinforce=False,
    ),
    dict(
        name='wide_pressure',
        style='itzu',
        burst=8,
        spacing=2.5,
        wave_gap=0.55,
        interval=2.0,
        roots=24,
        tome=14,
        freeze_gap=5,
        reinforce=False,
    ),
)


def prefix_of(env, row):
    first = next(
        (
            (i, t, c, cell)
            for i, t, c, cell in replay_search.orders(row['actions'], env.cards)
            if env.cards[c]['name'] == 'Ice Hound'
        ),
        None,
    )
    if first is None:
        return None
    i, t, c, cell = first
    return dict(actions=replay_search.signature(row['actions'][:i]), tick=t, entry=(cell % 50, cell // 50))


def prefix_key(env, prefix):
    return phase_search.effective(prefix['actions'], env.cards), prefix['tick']


def opening_family(env, prefix):
    return tuple(
        (env.cards[c]['name'], cell % 50 // 5, cell // 50 // 5)
        for _, c, cell in phase_search.effective(prefix['actions'], env.cards)
        if env.cards[c]['name'] in ('Dragon Duke', 'Archer Queen', 'Earthquake')
    )


def archive_rows(source):
    rows = elite_refine.load(source / 'initial_archive.json')
    for file in sorted(source.glob('round*_candidates.json')):
        for job in elite_refine.load(file):
            if job.get('live_verified') and job.get('live', {}).get('valid'):
                rows.append(dict(job['live'], candidate_id=job['id'], privileged=True))
    rows.append(elite_refine.load(source / 'best.json'))
    return rows


def select_prefixes(env, rows, count):
    ordered = sorted(
        (x for x in rows if x.get('valid') and x.get('privileged') is True), key=replay_search.finish_rank, reverse=True
    )
    chosen = []
    keys = set()
    families = set()
    for diverse in (True, False):
        for row in ordered:
            prefix = prefix_of(env, row)
            if prefix is None:
                continue
            key = prefix_key(env, prefix)
            family = opening_family(env, prefix)
            if key in keys or (diverse and family in families):
                continue
            chosen.append((row, prefix))
            keys.add(key)
            families.add(family)
            if len(chosen) >= count:
                return chosen
    return chosen


def play_prefix(env, prefix):
    env.reset()
    for c, cell in prefix['actions']:
        if env.done or not env.card_mask()[c] or not env.cell_mask(c)[cell]:
            raise RuntimeError('Previously verified opening prefix invalid')
        env.step((c, cell))
    if env.done or env.rejected or env.battle.tick != prefix['tick']:
        raise RuntimeError('Opening prefix replay mismatch')


def entry_options(layout, targets, original, count):
    """Use actual remaining defenses for proposals, not a flight prediction."""
    original = min(layout.edges, key=lambda edge: dist(edge, original))
    ordered = sorted(layout.edges, key=lambda edge: (route_cost(edge, targets, layout.base), edge))
    result = [original]
    # One opposite entry, then cheap separated routes. Keep original
    # attack direction as explicit reference in every opening family.
    opposite = max(layout.edges, key=lambda edge: dist(edge, original))
    if count > 1 and opposite != original:
        result.append(opposite)
    for edge in ordered:
        if len(result) >= count:
            break
        if all(dist(edge, other) >= 7 for other in result):
            result.append(edge)
    for edge in ordered:
        if len(result) >= count:
            break
        if edge not in result:
            result.append(edge)
    return result[:count]


def restore_controller(env, layout, prefix, entry, profile):
    # Opening is not generated again: restore exactly the policy bookkeeping
    # needed by the continuation from the native command prefix.
    local = copy(layout)
    plan = dict(layout.openings[0])
    for _, c, cell in phase_search.effective(prefix['actions'], env.cards):
        name = env.cards[c]['name']
        if name in ('Dragon Duke', 'Archer Queen', 'Earthquake'):
            plan[{'Dragon Duke': 'duke', 'Archer Queen': 'queen', 'Earthquake': 'quake'}[name]] = (
                cell % 50,
                cell // 50,
            )
    plan['queen_aim'] = plan['quake']
    local.openings = [plan]
    params = dict(
        profile,
        opening=0,
        entry=0,
        delay=0,
        aim=0.75,
        queen_time=3,
        formation='concentrated',
        protection=True,
        route=True,
    )
    policy = strength.DiagnosticController(env, local, params)
    for tick, c, cell in phase_search.effective(prefix['actions'], env.cards):
        name = env.cards[c]['name']
        policy.used[name] = policy.used.get(name, 0) + 1
        policy.last[name] = tick * 0.016
        if name == 'Overgrowth':
            policy.root = (cell % 50, cell // 50)
    policy.start = env.battle.tick * 0.016
    policy.entry = entry
    return policy


def adaptive_branch(template, layout, prefix, entry, profile):
    env = copy(template)
    try:
        play_prefix(env, prefix)
        policy = restore_controller(env, layout, prefix, entry, profile)
        hound = policy.cards['Ice Hound']
        cell = replay_search.nearest_allowed(env, hound, entry)
        if not env.card_mask()[hound] or not env.cell_mask(hound)[cell]:
            return dict(valid=False, reason='hound unavailable')
        policy.used['Ice Hound'] = 1
        policy.last['Ice Hound'] = policy.start
        env.step((hound, cell))
        while not env.done:
            action = policy.choose()
            if not env.card_mask()[action[0]] or not env.cell_mask(action[0])[action[1]]:
                return dict(valid=False, reason='invalid adaptive action', tick=env.battle.tick)
            env.step(action)
        # Reuse the canonical replay result shape without a different evaluator.
        state = env.battle.state
        from base_map import center

        remaining = [
            dict(
                id=b['id'], name=b['name'], position=center(b), hp=env._health(state, native), defense=layout.defense(b)
            )
            for b, native in zip(env.buildings, env.native_ids)
            if env._health(state, native) > 0
        ]
        actions = list(env.actions)
        moves = [
            [tick, env.cards[c]['name'], cell % 50, cell // 50]
            for _, tick, c, cell in replay_search.orders(actions, env.cards)
        ]
        return dict(
            valid=not env.rejected,
            stars=state['stars'],
            destruction=state['destruction'],
            tick=env.battle.tick,
            actions=actions,
            moves=moves,
            rejected=list(env.rejected),
            remaining=remaining,
            privileged=True,
            protection_events=policy.protection_events,
        )
    finally:
        env.close()


def splice(env, parent, donor, shift=0):
    """Preserve the donor's full main-wave timing and relative Warden deployment."""
    prefix = prefix_of(env, parent)
    tail = prefix_of(env, donor)
    if prefix is None or tail is None:
        return None
    a = phase_search.effective(prefix['actions'], env.cards)
    b = phase_search.effective(donor['actions'], env.cards)
    b = tuple((t - tail['tick'] + prefix['tick'] + shift, c, cell) for t, c, cell in b if t >= tail['tick'])
    combined = a + b
    if not b or any(n > env.cards[c]['count'] for c, n in Counter(c for _, c, _ in combined).items()):
        return None
    if not phase_search.warden_guard(phase_search.effective(donor['actions'], env.cards), combined, env.cards):
        return None
    return phase_search.compile_actions(combined)


def run_base(native, env, source, folder, args):
    layout = Layout(env, diagnostic_full=True)
    rows = archive_rows(source)
    chosen = select_prefixes(env, rows, args.prefixes)
    if not chosen:
        raise RuntimeError('No verified opening prefixes')
    refs = []
    jobs = []
    seen = set()
    # Full horizon is a new evaluator, so deliberately re-evaluate the old
    # references instead of comparing an extended score to an older early stop.
    for idx, (parent, prefix) in enumerate(chosen):
        live = replay_search.execute(env, parent['actions'])
        if not live['valid']:
            raise RuntimeError('Full-horizon reference invalid')
        live.update(privileged=True, candidate_id=f'reference:{idx}')
        reference = dict(
            id=live['candidate_id'], source=parent['candidate_id'], old=score(parent), full=score(live), live=live
        )
        try:
            native_result = native.pool.run(document(env, live['actions']))
            reference.update(
                native=score(native_result, True), score_equal=score(live)[:2] == score(native_result, True)[:2]
            )
        except (MessageError, SimulationError) as exc:
            reference.update(native_error=str(exc), score_equal=None)
        refs.append(reference)
        seen.add(phase_search.effective(live['actions'], env.cards))
        play_prefix(env, prefix)
        targets = [
            b
            for b, n in zip(env.buildings, env.native_ids)
            if layout.defense(b) and env._health(env.battle.state, n) > 0
        ]
        entries = entry_options(layout, targets, prefix['entry'], args.entries)
        state = env.battle.state
        reference['opening_state'] = dict(
            tick=env.battle.tick,
            stars=state['stars'],
            destruction=state['destruction'],
            actors=state['actors'],
            buildings=[
                dict(id=b['id'], name=b['name'], hp=env._health(state, n))
                for b, n in zip(env.buildings, env.native_ids)
            ],
            entry_options=entries,
        )
        env.close()
        for entry in entries:
            for profile in PROFILES:
                jobs.append(
                    dict(
                        id=f'adaptive:{len(jobs)}',
                        kind='adaptive',
                        parent=idx,
                        entry=entry,
                        prefix=prefix,
                        profile=profile,
                        privileged=True,
                    )
                )
    # Fixed whole-tail crossovers of verified diverse openings and main
    # armies. This is intentionally a macro mutation, not point jitter.
    seen.update(phase_search.effective(row['actions'], env.cards) for row in rows)
    for i, (parent, _) in enumerate(chosen):
        for j, (donor, _) in enumerate(chosen):
            if i == j:
                continue
            for shift in (0, -128, 128):
                actions = splice(env, parent, donor, shift)
                if actions is None:
                    continue
                key = phase_search.effective(actions, env.cards)
                if key in seen:
                    continue
                seen.add(key)
                jobs.append(
                    dict(
                        id=f'splice:{len(jobs)}',
                        kind='splice',
                        parent=i,
                        donor=j,
                        shift=shift,
                        actions=actions,
                        privileged=True,
                    )
                )
    multi3.write_json(folder / 'references.json', refs)
    multi3.write_json(folder / 'proposals.json', jobs)
    t = clock()

    def run(job):
        if job['kind'] == 'adaptive':
            live = adaptive_branch(env, layout, job['prefix'], job['entry'], job['profile'])
        else:
            live = replay_search.execute(copy(env), job['actions'])
        job['live'] = live
        if live.get('valid'):
            job['counterfactual'] = phase_search.changes(
                chosen[job['parent']][0]['actions'], live['actions'], env.cards
            )
            job['delta'] = {k: live[k] - refs[job['parent']]['live'][k] for k in ('stars', 'destruction', 'tick')}
        return job

    with ThreadPoolExecutor(max_workers=args.workers) as pool, (folder / 'trials.jsonl').open('x') as log:
        for index, row in enumerate(pool.map(run, jobs)):
            log.write(json.dumps(row) + '\n')
            log.flush()
            if (index + 1) % 12 == 0 or index + 1 == len(jobs):
                print(folder.name, 'progress', index + 1, len(jobs), flush=True)
    valid = [j for j in jobs if j['live'].get('valid')]
    archive = [x['live'] for x in refs]
    # Recheck the top new candidates against the canonical evaluator before
    # any become an elite. Full scores and exact executed scripts must agree.
    checked = {phase_search.effective(x['live']['actions'], env.cards) for x in refs}
    verified = 0
    for j in sorted(valid, key=lambda x: replay_search.finish_rank(x['live']), reverse=True):
        if verified >= args.verify and j['live']['stars'] < 3:
            break
        key = phase_search.effective(j['live']['actions'], env.cards)
        if key in checked:
            continue
        checked.add(key)
        live = replay_search.execute(env, j['live']['actions'])
        if (
            not live['valid']
            or score(live) != score(j['live'])
            or phase_search.effective(live['actions'], env.cards) != key
        ):
            raise RuntimeError('Adaptive/splice replay mismatch')
        j['verified'] = True
        verified += 1
        archive.append(dict(live, privileged=True, candidate_id=j['id']))
    best = max(archive, key=replay_search.finish_rank)
    multi3.save_best(folder, env, best)
    multi3.write_json(folder / 'trials.json', jobs)
    metrics = dict(
        old_best=score(max(rows, key=replay_search.finish_rank)),
        full_horizon_baseline=score(max((x['live'] for x in refs), key=replay_search.finish_rank)),
        best=score(best),
        best_id=best['candidate_id'],
        proposals=len(jobs),
        valid=len(valid),
        verified=sum(bool(j.get('verified')) for j in jobs),
        verified_triples=sum(j.get('verified', False) and j['live']['stars'] == 3 for j in valid),
        unique_executed=len({phase_search.effective(j['live']['actions'], env.cards) for j in valid}),
        elapsed_s=clock() - t,
        categories={
            kind: dict(
                games=sum(j['kind'] == kind for j in jobs),
                valid=sum(j['kind'] == kind for j in valid),
                mean_damage=mean(j['live']['destruction'] for j in valid if j['kind'] == kind)
                if any(j['kind'] == kind for j in valid)
                else None,
                triples=sum(j['kind'] == kind and j['live']['stars'] == 3 for j in valid),
                best=max(
                    ((j['live']['stars'], j['live']['destruction']) for j in valid if j['kind'] == kind), default=None
                ),
            )
            for kind in ('adaptive', 'splice')
        },
    )
    metrics['references'] = [
        {k: x.get(k) for k in ('id', 'source', 'old', 'full', 'native', 'score_equal')} for x in refs
    ]
    metrics['profiles'] = {
        profile['name']: dict(
            games=sum(j['kind'] == 'adaptive' and j['profile']['name'] == profile['name'] for j in jobs),
            best=max(
                (
                    (j['live']['stars'], j['live']['destruction'])
                    for j in valid
                    if j['kind'] == 'adaptive' and j['profile']['name'] == profile['name']
                ),
                default=None,
            ),
        )
        for profile in PROFILES
    }
    print(folder.name, json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=phase_search.BASES, default=['Base15', 'Base11'])
    parser.add_argument('--prefixes', type=int, default=4)
    parser.add_argument('--entries', type=int, default=4)
    parser.add_argument('--verify', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.prefixes, args.entries, args.verify, args.workers) < 1 or len(set(args.bases)) != len(args.bases):
        parser.error('Positive budgets and distinct bases required')
    engine = phase_search.validate_source(args.run)
    args.out.mkdir(parents=True)
    report = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine,
        project=revision(multi3.REPO),
        source_run=str(args.run),
        evaluation='native_full_horizon',
        prefixes=args.prefixes,
        entries=args.entries,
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
                private = dict(setup=setup, cards=env.cards, engine=engine)
                if json.loads(json.dumps(private)) != elite_refine.load(args.run / name / 'setup.json'):
                    raise ValueError('Setup mismatch')
                env.full_horizon = True
                multi3.write_json(folder / 'setup.json', private)
                report['bases'][name] = run_base(native, env, args.run / name, folder, args)
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
