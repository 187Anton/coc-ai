"""Private matched-prefix counterfactual block transfers, full native horizon."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import gzip
import json
from pathlib import Path
from statistics import mean
from math import dist

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import elite_refine
import multi3
import macro_search
import route_refine
import replay_search
import phase_search
from engine_probe import digest, revision
from lalo_env import ABILITY_NAME
from replay_benchmark import score

# Seconds after the first Hound; boundaries are fixed before evaluation.
WINDOWS = ((0, 12), (12, 26), (26, 45), (45, 72), (72, None))
MODES = ('position', 'order', 'joint')


def occurrence_keys(commands):
    seen = Counter()
    result = []
    for _, card, _ in commands:
        seen[card] += 1
        result.append((card, seen[card]))
    return result


def transplant(env, recipient, donor, window, mode):
    """Transfer matched card occurrences, keeping the recipient's time slots.

    Positions and ordering are tested separately. The original inventory,
    number of commands, and all slots outside this block stay unchanged.
    """
    a = phase_search.effective(recipient['actions'], env.cards)
    b = phase_search.effective(donor['actions'], env.cards)
    start = macro_search.prefix_of(env, recipient)['tick']
    lo, hi = window
    counterpart = dict(zip(occurrence_keys(b), b))
    keys = occurrence_keys(a)
    indices = [
        i
        for i, (t, _, _) in enumerate(a)
        if t >= start + round(lo / 0.016) and (hi is None or t < start + round(hi / 0.016)) and keys[i] in counterpart
    ]
    if not indices:
        return None
    out = list(a)
    candidates = []
    for i in indices:
        original = a[i]
        other = counterpart[keys[i]]
        cell = other[2] if mode in ('position', 'joint') else original[2]
        candidates.append((other[0], i, original[1], cell))
    if mode in ('order', 'joint'):
        candidates.sort(key=lambda x: (x[0], x[1]))
    for slot, (_, _, card, cell) in zip(indices, candidates):
        out[slot] = (a[slot][0], card, cell)
    out = tuple(out)
    if out == a or not phase_search.warden_guard(a, out, env.cards):
        return None
    if any(not env.cell_mask(c)[cell] for _, c, cell in out):
        return None
    actions = phase_search.compile_actions(out)
    if actions is None:
        return None
    return actions, dict(window=window, mode=mode, matched=len(indices), changes=sum(x != y for x, y in zip(a, out)))


def stage_samples(trace, start, env):
    frames = trace.frames
    if not frames:
        return []
    ward_type = env._hero_type('Grand Warden')
    rows = []
    for age in (0, 6, 12, 20, 26, 35, 45, 60, 72, 90, 120, 150):
        tick = start + round(age / 0.016)
        if tick > frames[-1]['tick']:
            continue
        f = max((f for f in frames if f['tick'] <= tick), key=lambda f: f['tick'], default=None)
        if f is None:
            continue
        loons = route_refine.balloon_rows(f)
        sent = Counter(
            env.cards[x['action'][0]]['name'] for x in frames if x['tick'] < f['tick'] and x['action'] is not None
        )
        ward = next((x for x in f['actors'] if x['team'] == 0 and x['data_id'] == ward_type), None)
        rows.append(
            dict(
                age=age,
                tick=f['tick'],
                stars=f['stars'],
                destruction=f['destruction'],
                loons=len(loons),
                loon_hp=sum(x['hp'] for x in loons),
                squads_sent=sent['Balloon Squad'],
                freeze_casts=sent['Freeze'],
                haste_casts=sent['Haste'],
                tome_cast=bool(sent[ABILITY_NAME.format('Grand Warden')]),
                cleanup_sent=sent['Minion'] + sent['Archer'],
                warden_alive=ward is not None,
                warden_coverage=(
                    sum(
                        dist(route_refine.point(x), route_refine.point(ward)) <= route_refine.WARDEN_RADIUS
                        for x in loons
                    )
                    / len(loons)
                    if ward
                    else 0.0
                )
                if loons
                else None,
                alive_defenses=sum(trace.base.is_defense(trace.buildings[i]) for i in f['alive']),
            )
        )
    return rows


def select_pairs(env, refs, trials, limit):
    pairs = []
    for idx, ref in sorted(enumerate(refs), key=lambda x: replay_search.finish_rank(x[1]['live']), reverse=True):
        parent = ref['live']
        prefix = macro_search.prefix_of(env, parent)
        if prefix is None:
            continue
        options = []
        for trial in trials:
            if trial['kind'] != 'adaptive' or trial['parent'] != idx or not trial['live'].get('valid'):
                continue
            other = macro_search.prefix_of(env, trial['live'])
            if other is None or macro_search.prefix_key(env, other) != macro_search.prefix_key(env, prefix):
                continue
            options.append((dist(other['entry'], prefix['entry']), trial))
        if not options:
            continue
        # Identical actual entry first; otherwise explicitly report distance.
        nearest = min(x[0] for x in options)
        trial = max((x[1] for x in options if x[0] == nearest), key=lambda x: replay_search.finish_rank(x['live']))
        pairs.append(
            dict(
                reference=parent,
                adaptive=dict(trial['live'], candidate_id=trial['id']),
                parent=idx,
                entry_distance=nearest,
                profile=trial['profile']['name'],
            )
        )
        if len(pairs) >= limit:
            break
    return pairs


def replay_trace(env, row, folder, label):
    trace = route_refine.FlightTrace(env)
    live = replay_search.execute(env, row['actions'], observer=trace)
    if not live['valid'] or score(live) != score(row):
        raise RuntimeError(f'Reference replay mismatch: {label}')
    summary = trace.summary()
    prefix = macro_search.prefix_of(env, row)
    opening = trace.by_tick[prefix['tick']]
    fingerprint = digest(
        dict(
            tick=opening['tick'],
            actors=sorted(opening['actors'], key=lambda x: x['id']),
            alive=sorted(opening['alive']),
            stars=opening['stars'],
            destruction=opening['destruction'],
        )
    )
    with gzip.open(folder / f'{label}.json.gz', 'wt') as f:
        json.dump(dict(privileged=True, frames=trace.frames), f)
    return dict(
        score=score(live),
        opening_fingerprint=fingerprint,
        samples=stage_samples(trace, prefix['tick'], env),
        loss_windows=summary['loss_windows'],
        peak_balloons=summary['peak_balloons'],
        warden_coverage=summary['sampled_warden_coverage'],
        remaining=live['remaining'],
    )


def run_base(env, source, folder, args):
    refs = elite_refine.load(source / 'references.json')
    trials = elite_refine.load(source / 'trials.json')
    best = elite_refine.load(source / 'best.json')
    pairs = select_pairs(env, refs, trials, args.pairs)
    if not pairs:
        raise RuntimeError('No matched opening comparisons')
    seen = {phase_search.effective(x['live']['actions'], env.cards) for x in refs}
    seen.update(phase_search.effective(x['live']['actions'], env.cards) for x in trials if x['live'].get('valid'))
    jobs = []
    comparisons = []
    for i, pair in enumerate(pairs):
        reference = pair['reference']
        adaptive = pair['adaptive']
        ref_trace = replay_trace(env, reference, folder, f'pair{i}_reference')
        adapt_trace = replay_trace(env, adaptive, folder, f'pair{i}_adaptive')
        if ref_trace['opening_fingerprint'] != adapt_trace['opening_fingerprint']:
            raise RuntimeError('Matched prefixes produce different native opening states')
        comparisons.append(
            dict(
                pair=i,
                entry_distance=pair['entry_distance'],
                profile=pair['profile'],
                reference_id=reference['candidate_id'],
                adaptive_id=adaptive['candidate_id'],
                opening_state_equal=True,
                reference=ref_trace,
                adaptive=adapt_trace,
            )
        )
        for direction, recipient, donor in (('repair', adaptive, reference), ('improve', reference, adaptive)):
            for window in WINDOWS:
                for mode in MODES:
                    candidate = transplant(env, recipient, donor, window, mode)
                    if candidate is None:
                        continue
                    actions, edit = candidate
                    key = phase_search.effective(actions, env.cards)
                    if key in seen:
                        continue
                    seen.add(key)
                    jobs.append(
                        dict(
                            id=f'block:{len(jobs)}',
                            pair=i,
                            direction=direction,
                            parent=recipient['candidate_id'],
                            parent_score=score(recipient),
                            donor=donor['candidate_id'],
                            actions=actions,
                            edit=edit,
                            privileged=True,
                            counterfactual=phase_search.changes(recipient['actions'], actions, env.cards),
                        )
                    )
    multi3.write_json(folder / 'comparisons.json', comparisons)
    multi3.write_json(folder / 'proposals.json', jobs)

    def run(job):
        live = replay_search.execute(copy(env), job['actions'])
        job['live'] = live
        if live['valid']:
            job['delta'] = [a - b for a, b in zip(score(live), job['parent_score'])]
        return job

    with ThreadPoolExecutor(max_workers=args.workers) as pool, (folder / 'trials.jsonl').open('x') as log:
        for job in pool.map(run, jobs):
            log.write(json.dumps(job) + '\n')
            log.flush()
    valid = [j for j in jobs if j['live']['valid']]
    archive = [best]
    verified_keys = set()
    for j in sorted(valid, key=lambda j: replay_search.finish_rank(j['live']), reverse=True):
        if len(verified_keys) >= args.verify and j['live']['stars'] < 3:
            break
        key = phase_search.effective(j['live']['actions'], env.cards)
        if key in verified_keys:
            continue
        verified_keys.add(key)
        live = replay_search.execute(env, j['live']['actions'])
        if not live['valid'] or score(live) != score(j['live']):
            raise RuntimeError('Block replay mismatch')
        j['verified'] = True
        archive.append(dict(live, privileged=True, candidate_id=j['id']))
    best_new = max(archive, key=replay_search.finish_rank)
    multi3.save_best(folder, env, best_new)
    multi3.write_json(folder / 'trials.json', jobs)
    summary = dict(
        baseline=score(best),
        best=score(best_new),
        best_id=best_new['candidate_id'],
        proposals=len(jobs),
        valid=len(valid),
        verified=sum(j.get('verified', False) for j in jobs),
        triples=sum(j['live']['stars'] == 3 for j in valid),
        verified_triples=sum(j.get('verified', False) and j['live']['stars'] == 3 for j in valid),
        pairs=[
            dict(
                pair=x['pair'],
                entry_distance=x['entry_distance'],
                profile=x['profile'],
                opening_state_equal=x['opening_state_equal'],
                reference=x['reference']['score'],
                adaptive=x['adaptive']['score'],
                reference_samples=x['reference']['samples'],
                adaptive_samples=x['adaptive']['samples'],
            )
            for x in comparisons
        ],
        effects=[],
    )
    for direction in ('repair', 'improve'):
        for window in WINDOWS:
            members = [j for j in valid if j['direction'] == direction and j['edit']['window'] == window]
            if members:
                top = max(members, key=lambda j: (j['delta'][0], j['delta'][1]))
                summary['effects'].append(
                    dict(
                        direction=direction,
                        window=window,
                        valid=len(members),
                        mean_damage_delta=mean(j['delta'][1] for j in members),
                        best_delta=top['delta'][:2],
                        best_id=top['id'],
                        mode=top['edit']['mode'],
                    )
                )
    print(folder.name, json.dumps(summary), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=phase_search.BASES, default=['Base15', 'Base11'])
    parser.add_argument('--pairs', type=int, default=1)
    parser.add_argument('--verify', type=int, default=6)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.pairs, args.verify, args.workers) < 1 or len(set(args.bases)) != len(args.bases):
        parser.error('Positive budgets and distinct bases required')
    engine = phase_search.validate_source(args.run)
    manifest = elite_refine.load(args.run / 'summary.json')
    if manifest.get('evaluation') != 'native_full_horizon':
        raise ValueError('Require full-horizon macro source')
    args.out.mkdir(parents=True)
    report = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine,
        project=revision(multi3.REPO),
        evaluation='native_full_horizon',
        source_run=str(args.run),
        bases={},
    )
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(args.workers) as native:
            if not getattr(native.pool, 'actor_visuals_available', False):
                raise RuntimeError('Native actor targeting required')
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
                report['bases'][name] = run_base(env, args.run / name, folder, args)
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
