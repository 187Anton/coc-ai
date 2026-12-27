"""Private paired factorial test of initial wave mass and Warden cohesion."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from statistics import mean
import json

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import elite_refine
import multi3
import block_probe
import macro_search
import route_refine
import replay_search
import phase_search
from engine_probe import revision
from replay_benchmark import score
from lalo_tactics import Layout

ARMS = {
    'control': {},
    'mass': {'mass_floor': True},
    'cohesion': {'cohesive_wave': True},
    'both': {'mass_floor': True, 'cohesive_wave': True},
}


def evaluate(env, layout, trial, arm):
    profile = dict(trial['profile'], **ARMS[arm])
    generated = macro_search.adaptive_branch(env, layout, trial['prefix'], trial['entry'], profile)
    row = dict(arm=arm, source=trial['id'], profile=profile, live=generated, privileged=True)
    if not generated.get('valid'):
        if arm == 'control':
            raise RuntimeError('Previously valid control became invalid')
        return row
    if arm == 'control' and (
        score(generated) != score(trial['live'])
        or phase_search.effective(generated['actions'], env.cards)
        != phase_search.effective(trial['live']['actions'], env.cards)
    ):
        raise RuntimeError('Control does not reproduce original adaptive attack')
    # Measure all valid arms against the same native replay evaluator.
    local = copy(env)
    trace = route_refine.FlightTrace(local)
    live = replay_search.execute(local, generated['actions'], observer=trace)
    if (
        not live['valid']
        or score(live) != score(generated)
        or phase_search.effective(live['actions'], env.cards) != phase_search.effective(generated['actions'], env.cards)
    ):
        raise RuntimeError('Generated attack replay mismatch')
    row['live'] = live
    row['verified'] = True
    summary = trace.summary()
    prefix = macro_search.prefix_of(env, live)
    row['samples'] = block_probe.stage_samples(trace, prefix['tick'], env)
    row['peak_balloons'] = summary['peak_balloons']
    row['warden_coverage'] = summary['sampled_warden_coverage']
    return row


def summarize(rows, arm):
    members = [x for x in rows if x['arm'] == arm and x.get('verified')]
    ctl = {x['source']: x for x in rows if x['arm'] == 'control' and x.get('verified')}
    pairs = [(x, ctl[x['source']]) for x in members if x['source'] in ctl]

    def at(age, field):
        values = [f[field] for x in members for f in x['samples'] if f['age'] == age and f[field] is not None]
        return mean(values) if values else None

    wins = sum(score(x['live'])[:2] > score(c['live'])[:2] for x, c in pairs)
    losses = sum(score(x['live'])[:2] < score(c['live'])[:2] for x, c in pairs)
    attempted = sum(x['arm'] == arm for x in rows)
    return dict(
        attempted=attempted,
        valid=len(members),
        invalid=attempted - len(members),
        pairs=len(pairs),
        wins=wins,
        losses=losses,
        ties=len(pairs) - wins - losses,
        mean_damage=mean(x['live']['destruction'] for x in members) if members else None,
        mean_paired_delta=mean(x['live']['destruction'] - c['live']['destruction'] for x, c in pairs)
        if pairs
        else None,
        best=max((score(x['live'])[:2] for x in members), default=None),
        triples=sum(x['live']['stars'] == 3 for x in members),
        squads_6=at(6, 'squads_sent'),
        squads_12=at(12, 'squads_sent'),
        balloons_20=at(20, 'loons'),
        coverage_20=at(20, 'warden_coverage'),
        coverage_26=at(26, 'warden_coverage'),
    )


def run_base(env, folder, source, args):
    layout = Layout(env, diagnostic_full=True)
    refs = elite_refine.load(source / 'references.json')
    trials = elite_refine.load(source / 'trials.json')
    selected = block_probe.select_pairs(env, refs, trials, args.pairs)
    if not selected:
        raise RuntimeError('No matched macro contexts')
    by_id = {x['id']: x for x in trials}
    trial_rows = [by_id[x['adaptive']['candidate_id']] for x in selected]
    # The control must match the exact prior main policy, including its
    # original entry proposal (not just the actual rounded Hound cell).
    multi3.write_json(
        folder / 'contexts.json',
        [
            dict(source=t['id'], profile=t['profile'], prefix=t['prefix'], entry=t['entry'], parent=t['parent'])
            for t in trial_rows
        ],
    )
    jobs = [(trial, arm) for trial in trial_rows for arm in ARMS]
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (folder / 'trials.jsonl').open('x') as log:
        for index, row in enumerate(pool.map(lambda job: evaluate(env, layout, *job), jobs)):
            rows.append(row)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print(
                folder.name,
                row['source'],
                row['arm'],
                score(row['live']) if row.get('verified') else row['live'],
                flush=True,
            )
    multi3.write_json(folder / 'trials.json', rows)
    baseline = elite_refine.load(source / 'best.json')
    archive = [baseline] + [
        dict(x['live'], privileged=True, candidate_id=x['source'] + ':' + x['arm']) for x in rows if x.get('verified')
    ]
    best = max(archive, key=replay_search.finish_rank)
    multi3.save_best(folder, env, best)
    report = dict(
        baseline=score(baseline),
        best=score(best),
        best_id=best['candidate_id'],
        contexts=len(trial_rows),
        arms={arm: summarize(rows, arm) for arm in ARMS},
    )
    print(folder.name, json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=phase_search.BASES, default=['Base15', 'Base11'])
    parser.add_argument('--pairs', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.pairs, args.workers) < 1 or len(set(args.bases)) != len(args.bases):
        parser.error('Positive budgets and distinct bases required')
    engine = phase_search.validate_source(args.run)
    if elite_refine.load(args.run / 'summary.json').get('evaluation') != 'native_full_horizon':
        raise ValueError('Require full-horizon source')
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
                report['bases'][name] = run_base(env, folder, args.run / name, args)
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
