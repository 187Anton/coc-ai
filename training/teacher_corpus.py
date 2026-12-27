"""Build a lineage-balanced private teacher dataset from replay-verified triples.

Only training bases are allowed. The exported actions are privileged labels,
not public observations, and must not be used to select public plans.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import multi3 as m
import strength_probe as strength
import replay_search as replay
from engine_probe import revision, ENGINE_DIR


def lineage(parents, trials):
    """Recover original parents for old and new replay-search outputs."""
    roots, root_of, seen = {}, {}, {}
    for r in parents:
        seed = r['seed']
        if seed in seen or r.get('parent_seed') is not None or not r.get('valid'):
            raise ValueError('Invalid original parent')
        roots[seed] = r
        root_of[seed] = seed
        seen[seed] = r
    for r in trials:
        seed, parent = r['seed'], r['parent_seed']
        if seed in seen or parent not in root_of or not seen[parent].get('valid'):
            raise ValueError('Broken replay lineage')
        root_of[seed] = root_of[parent]
        if r.get('root_seed', root_of[seed]) != root_of[seed]:
            raise ValueError('Stored root disagrees with parent chain')
        seen[seed] = r
    return roots, root_of, seen


def first_triple(seed, rows):
    """First triple in this ancestor chain, rather than a count of descendants."""
    first = None
    while seed is not None:
        r = rows[seed]
        if r.get('valid') and (r.get('stars'), r.get('destruction')) == (3, 100):
            first = seed
        seed = r['parent_seed']
    return first


def candidates(run, engine_version):
    run = Path(run)
    manifest = json.loads((run / 'summary.json').read_text())
    if (
        manifest.get('status') != 'completed'
        or manifest.get('privileged') is not True
        or manifest.get('split') != 'training'
        or not engine_version
        or manifest.get('engine') != engine_version
    ):
        raise ValueError(f'{run}: require completed private training results from current engine')
    for base, summary in manifest['bases'].items():
        if base not in strength.DEVELOPMENT:
            raise ValueError(f'Non-training base {base}')
        path = run / base
        roots, root_of, rows = lineage(
            json.loads((path / 'parents.json').read_text()), json.loads((path / 'trials.json').read_text())
        )
        seeds = summary['verified_triple_seeds']
        if len(seeds) != len(set(seeds)) or len(seeds) != summary['verified_distinct_triples']:
            raise ValueError(f'{path}: wrong verified triple count')
        for seed in seeds:
            row = rows[seed]
            verified = path / 'verified_triples' / str(seed)
            saved = json.loads((verified / 'best.json').read_text())
            if not (verified / 'best_replay.json').is_file():
                raise ValueError(f'{verified}: no verified replay')
            if (
                not row.get('valid')
                or row.get('privileged') is not True
                or row['rejected']
                or (row['stars'], row['destruction']) != (3, 100)
                or any(
                    row[k] != saved[k] for k in ('seed', 'actions', 'moves', 'stars', 'destruction', 'tick', 'rejected')
                )
            ):
                raise ValueError(f'{verified}: invalid or mismatched verified example')
            root = root_of[seed]
            family = replay.root_family(roots[root])
            yield dict(
                base=base,
                run=str(run),
                seed=seed,
                root_seed=root,
                first_triple_seed=first_triple(seed, rows),
                family=family,
                stars=3,
                destruction=100,
                tick=row['tick'],
                actions=row['actions'],
                moves=row['moves'],
                privileged=True,
                source='verified_replay_teacher',
            )


def select(rows, per_family, per_base):
    """Deduplicate exact commands and round-robin distinct root families per base."""
    by_base = defaultdict(lambda: defaultdict(list))
    seen = set()
    # Faster triples preferred within each family, not across families/bases.
    for r in sorted(rows, key=lambda a: (a['tick'], a['run'], a['seed'])):
        sig = (r['base'], tuple(tuple(a) for a in r['moves']))
        if sig in seen:
            continue
        seen.add(sig)
        by_base[r['base']][r['family']].append(r)
    selected, stats = [], {}
    for base, families in sorted(by_base.items()):
        groups = sorted(families.values(), key=lambda g: (g[0]['tick'], str(g[0]['family'])))
        chosen = []
        for index in range(per_family):
            for group in groups:
                if len(chosen) >= per_base:
                    break
                if index < len(group):
                    chosen.append(group[index])
        selected.extend(chosen)
        stats[base] = dict(
            distinct_triples=sum(map(len, groups)),
            families=len(groups),
            roots=len({(r['run'], r['root_seed']) for g in groups for r in g}),
            first_triple_lineages=len({(r['run'], r['first_triple_seed']) for g in groups for r in g}),
            selected=len(chosen),
            selected_families=len({r['family'] for r in chosen}),
        )
    return selected, stats


def collect(runs, out, engine_version, per_family=3, per_base=12):
    if min(per_family, per_base) < 1:
        raise ValueError('Positive corpus caps required')
    rows = [r for run in runs for r in candidates(run, engine_version)]
    attempted = sorted({base for run in runs for base in json.loads((Path(run) / 'summary.json').read_text())['bases']})
    selected, stats = select(rows, per_family, per_base)
    out.mkdir(parents=True, exist_ok=False)
    # No native actor/building snapshots or hidden state in the export. Actions
    # remain privileged labels until replayed through a public observation adapter.
    with (out / 'examples.jsonl').open('x') as file:
        for r in selected:
            file.write(json.dumps({k: v for k, v in r.items() if k != 'moves'}) + '\n')
    result = dict(
        privileged=True,
        split='training',
        engine=engine_version,
        per_family=per_family,
        per_base=per_base,
        successful_bases=len(stats),
        source_runs=[str(run) for run in runs],
        attempted_bases=attempted,
        bases_without_verified_triples=[b for b in attempted if b not in stats],
        verified_candidates=len(rows),
        selected=len(selected),
        bases=stats,
    )
    m.write_json(out / 'summary.json', result)
    print('teacher corpus summary', result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-family', type=int, default=3)
    parser.add_argument('--per-base', type=int, default=12)
    args = parser.parse_args()
    collect(args.runs, args.out, revision(ENGINE_DIR), args.per_family, args.per_base)


if __name__ == '__main__':
    main()
