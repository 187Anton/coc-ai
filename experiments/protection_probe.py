"""Paired offline strength experiment: original policy vs one tactical variant.

Private full-layout training benchmark; no public planning or held-out bases.
Identical initial candidate parameters and simulator setup for both arms.
"""

import argparse
from pathlib import Path
from statistics import mean

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import multi3
import strength_probe as strength
from lalo_tactics import Layout
from engine_probe import revision, ENGINE_DIR


def outcome(row):
    return row['stars'], row['destruction']


def summarize(pairs, arm_name="protected"):
    baseline = [p['baseline'] for p in pairs]
    protected = [p[arm_name] for p in pairs]
    wins = sum(outcome(b) > outcome(a) for a, b in zip(baseline, protected))
    losses = sum(outcome(b) < outcome(a) for a, b in zip(baseline, protected))

    def arm(rows):
        result = multi3.summary(rows)
        result['mean_stars'] = mean(r['stars'] for r in rows)
        result['failure_counts'] = {
            flag: sum(flag in r['diagnostic']['flags'] for r in rows)
            for flag in sorted({f for r in rows for f in r['diagnostic']['flags']})
        }
        result['event_counts'] = {
            event: sum(e[1] == event for r in rows for e in r['protection_events'])
            for event in ('early_warden', 'urgent_tome', 'urgent_freeze')
        }
        return result

    return dict(
        pairs=len(pairs),
        wins=wins,
        losses=losses,
        ties=len(pairs) - wins - losses,
        mean_star_delta=mean(b['stars'] - a['stars'] for a, b in zip(baseline, protected)),
        mean_damage_delta=mean(b['destruction'] - a['destruction'] for a, b in zip(baseline, protected)),
        entry_changed=sum(a['entry'] != b['entry'] for a, b in zip(baseline, protected)),
        baseline=arm(baseline),
        **{arm_name: arm(protected)},
    )


def compare(engine, name, args):
    if name not in strength.DEVELOPMENT:
        raise ValueError('Privileged benchmark is restricted to training bases')
    setup, _ = multi3.prepare(engine, 'bases/' + name + '.json')
    env = multi3.LaloEnv(engine, setup)
    layout = Layout(env, diagnostic_full=True)
    variant = getattr(args, "variant", "protection")
    arm_name = "protected" if variant == "protection" else "routed"
    result = {}
    for method in args.methods:
        folder = args.out / name / method
        folder.mkdir(parents=True)
        pairs = []
        for seed, params in multi3.candidates(method, len(layout.openings), args, 0, []):
            a = strength.fight(env, layout, seed, params)
            b = strength.fight(env, layout, seed, dict(params, **{variant: True}))
            pairs.append(dict(seed=seed, baseline=a, **{arm_name: b}))
            multi3.write_json(folder / 'pairs.json', pairs)
            print(
                name,
                method,
                seed,
                outcome(a),
                '->',
                outcome(b),
                'entry',
                a['entry'],
                '->',
                b['entry'],
                b['protection_events'],
                flush=True,
            )
        for arm in ('baseline', arm_name):
            dst = folder / arm
            dst.mkdir()
            rows = [p[arm] for p in pairs]
            multi3.save_best(dst, env, max(rows, key=multi3.rank))
            seen = set()
            for row in rows:
                signature = tuple(tuple(a) for a in row['moves'])
                if outcome(row) == (3, 100) and signature not in seen:
                    seen.add(signature)
                    target = dst / 'verified_triples' / str(row['seed'])
                    target.mkdir(parents=True)
                    multi3.save_best(target, env, row)
        result[method] = summarize(pairs, arm_name)
        print(name, method, result[method], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=strength.DEVELOPMENT, default=['Base07', 'Base10'])
    parser.add_argument('--methods', nargs='+', choices=('itzu', 'selinho'), default=['itzu', 'selinho'])
    parser.add_argument('--variant', choices=('protection', 'route'), default='protection')
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--seed', type=int, default=301)
    args = parser.parse_args()
    if args.batch < 1 or len(set(args.bases)) != len(args.bases) or len(set(args.methods)) != len(args.methods):
        parser.error('Positive batch and unique bases/methods required')
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(
        status='running',
        privileged=True,
        split='training',
        engine=revision(ENGINE_DIR),
        project=revision(multi3.REPO),
        batch=args.batch,
        seed=args.seed,
        variant=args.variant,
        bases={},
    )
    multi3.write_json(args.out / 'summary.json', result)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as engine:
            for name in args.bases:
                result['bases'][name] = compare(engine, name, args)
                multi3.write_json(args.out / 'summary.json', result)
        result['status'] = 'completed'
    except BaseException as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', result)


if __name__ == '__main__':
    main()
