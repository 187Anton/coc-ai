"""Inventory saved, replay-confirmed private training plans without running the engine."""
import argparse
import json
from pathlib import Path

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
from lookahead import TRAINING_BASES


def load(path):
    return json.loads(path.read_text())


def audit(root, engine):
    """Only completed runs of the requested engine; never inspect held-out folders.

    save_best writes best_replay.json and then best.json after score/tick equality.
    Count distinct recorded moves, not independent strategies or simulation worlds.
    """
    bases = {name: dict(runs=[], saved_replays=0, best=None,
                        best_full_horizon=None, triple_sequences=0,
                        triple_sources=[]) for name in TRAINING_BASES}
    triples = {name: set() for name in bases}
    ignored, warnings = [], []
    for path in sorted(root.glob('*/summary.json')):
        run = path.parent
        manifest = load(path)
        if (manifest.get('status') != 'completed' or manifest.get('privileged') is not True
                or manifest.get('split') != 'training' or manifest.get('engine') != engine):
            ignored.append(run.name)
            continue
        for name, info in bases.items():
            if name not in manifest.get('bases', {}):
                continue
            info['runs'].append(run.name)
            full = manifest.get('evaluation') == 'native_full_horizon'
            for saved in sorted((run / name).rglob('best.json')):
                if not saved.with_name('best_replay.json').is_file():
                    warnings.append(f'{saved}: missing replay')
                    continue
                row = load(saved)
                if (row.get('privileged') is not True or row.get('valid') is False
                        or row.get('rejected') != [] or not row.get('moves')):
                    warnings.append(f'{saved}: not a valid privileged command record')
                    continue
                stars, damage = row.get('stars'), row.get('destruction')
                if (type(stars) is not int or type(damage) is not int
                        or not 0 <= stars <= 3 or not 0 <= damage <= 100
                        or (stars == 3) != (damage == 100)):
                    warnings.append(f'{saved}: invalid score')
                    continue
                score = [stars, damage]
                info['saved_replays'] += 1
                for field in ['best'] + (['best_full_horizon'] if full else []):
                    if info[field] is None or score > info[field]:
                        info[field] = score
                if score == [3, 100]:
                    signature = json.dumps(row['moves'], separators=(',', ':'), sort_keys=True)
                    triples[name].add(signature)
                    info['triple_sources'].append(str(saved.relative_to(root)))
    for name, info in bases.items():
        info['triple_sequences'] = len(triples[name])
    missing = [n for n, b in bases.items() if not b['runs']]
    no_replays = [n for n, b in bases.items() if b['runs'] and b['best'] is None]
    # Prefer new bases and potentially easy sources of examples; do not keep
    # allocating all of the budget to the two already extensively optimized bases.
    near = sorted((n for n, b in bases.items() if b['best'] and not b['triple_sequences']
                   and n not in ('Base11', 'Base15')),
                  key=lambda n: (bases[n]['best'], -len(bases[n]['runs'])), reverse=True)
    suggested = [n for n in missing + no_replays + near if n not in ('Base11', 'Base15')][:4]
    if not any(info['runs'] for info in bases.values()):
        suggested = []
        warnings.append('No completed training manifests for this engine; verify --root and --engine')
    return dict(engine=engine, bases=bases, bases_with_triples=sum(bool(v) for v in triples.values()),
                distinct_recorded_triple_sequences=sum(map(len, triples.values())),
                no_completed_runs=missing, no_confirmed_replays=no_replays,
                suggested_new_search_bases=suggested, ignored_runs=ignored, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/training/strength'))
    parser.add_argument('--engine', required=True, help='Exact engine revision recorded in run manifests')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_dir() or not args.engine.strip():
        parser.error('Existing result directory and nonempty engine revision required')
    report = audit(args.root, args.engine)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out:
        json.dump(report, out, indent=2)
    for name, row in report['bases'].items():
        print(name, 'runs', len(row['runs']), 'best', row['best'],
              'full horizon', row['best_full_horizon'], 'triple sequences', row['triple_sequences'])
    print('Bases with confirmed triples:', report['bases_with_triples'], '/', len(TRAINING_BASES))
    print('Suggested search bases:', ' '.join(report['suggested_new_search_bases']))
    print('Ignored runs:', len(report['ignored_runs']), 'warnings:', len(report['warnings']))


if __name__ == '__main__':
    main()
