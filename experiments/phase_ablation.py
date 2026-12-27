"""Privileged offline factorial replay of independent position edits on a winning lineage."""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter as clock

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import multi3
import phase_search
import replay_search
from engine_probe import digest, revision


def lineage(roots, trials, seed=None):
    rows = roots + trials
    by_id = {row['seed']: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate lineage IDs')
    if seed is None:
        row = next((row for row in trials if row['valid'] and row['stars'] == 3), None)
        if row is None:
            raise ValueError('No valid triple in this arm')
    else:
        row = by_id[seed]
    chain, seen = [], set()
    while row is not None:
        if row['seed'] in seen or not row['valid']:
            raise ValueError('Cyclic or invalid lineage')
        seen.add(row['seed'])
        chain.append(row)
        row = by_id[row['parent_seed']] if row['parent_seed'] is not None else None
    chain.reverse()
    if chain[0] not in roots:
        raise ValueError('Lineage is not anchored in original parents')
    return chain


def factorial_plan(chain, cards, max_edits=8):
    """Fail closed for interacting edits to the same slot or changes in timing/order."""
    original = phase_search.effective(chain[0]['actions'], cards)
    current, edits, indices = list(original), [], set()
    checkpoints = {0: chain[0]}
    for child in chain[1:]:
        mutation = child['mutation']
        if mutation['kind'] not in ('position', 'target'):
            raise ValueError('Only independent position edits supported in this diagnostic')
        for edit in mutation['edits']:
            i = edit['index']
            before, after = tuple(edit['before']), tuple(edit['after'])
            if (
                i in indices
                or not 0 <= i < len(current)
                or current[i] != before
                or before[:2] != after[:2]
                or before == after
            ):
                raise ValueError('Conflicting or non-position edit in lineage')
            indices.add(i)
            edits.append(dict(edit, before=before, after=after, child_seed=child['seed']))
            current[i] = after
        if tuple(current) != phase_search.effective(child['actions'], cards):
            raise ValueError('Lineage contains additional or truncated commands; cannot isolate edits')
        checkpoints[(1 << len(edits)) - 1] = child
    if not edits or len(edits) > max_edits:
        raise ValueError(f'Need 1..{max_edits} independent edits')
    variants = []
    for bits in product((False, True), repeat=len(edits)):
        mask = sum(1 << i for i, bit in enumerate(bits) if bit)
        commands = list(original)
        for bit, edit in zip(bits, edits):
            if bit:
                commands[edit['index']] = edit['after']
        actions = phase_search.compile_actions(commands)
        if actions is None:
            raise ValueError('Non-compilable factorial variant')
        variants.append(
            dict(
                mask=mask,
                enabled=[e['card'] for bit, e in zip(bits, edits) if bit],
                actions=actions,
                expected=checkpoints.get(mask),
            )
        )
    return edits, sorted(variants, key=lambda x: x['mask'])


def analyze(env, chain, log, max_edits=8):
    edits, variants = factorial_plan(chain, env.cards, max_edits)
    results = []
    for item in variants:
        trace = {}
        t = clock()
        row = replay_search.execute(env, item['actions'], trace=trace)
        expected = item['expected']
        record = dict(
            mask=item['mask'],
            enabled=item['enabled'],
            proposed_actions=item['actions'],
            result=row,
            execution_trace=trace,
            simulation_s=clock() - t,
            reference_seed=expected['seed'] if expected else None,
        )
        if expected is not None:
            record['reference_match'] = row['valid'] and all(
                row[k] == expected[k] for k in ('stars', 'destruction', 'tick')
            )
        log.write(json.dumps(record) + '\n')
        log.flush()
        results.append(record)
        print(
            item['mask'],
            item['enabled'],
            {k: row.get(k) for k in ('valid', 'stars', 'destruction', 'tick')},
            flush=True,
        )
    by_mask = {row['mask']: row['result'] for row in results}
    effects = []
    for i, edit in enumerate(edits):
        pairs = []
        for mask, before in by_mask.items():
            if mask & (1 << i):
                continue
            after = by_mask[mask | (1 << i)]
            if before['valid'] and after['valid']:
                pairs.append(
                    dict(context_mask=mask, delta={k: after[k] - before[k] for k in ('stars', 'destruction', 'tick')})
                )
        effects.append(dict(edit=edit, paired_effects=pairs))
    return dict(
        edits=edits,
        cases=len(results),
        valid=sum(x['result']['valid'] for x in results),
        reference_match=all(x.get('reference_match', True) for x in results),
        results=[
            {k: v for k, v in x.items() if k not in ('execution_trace', 'proposed_actions', 'result')}
            | {k: x['result'].get(k) for k in ('valid', 'stars', 'destruction', 'tick')}
            for x in results
        ],
        effects=effects,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', choices=phase_search.BASES, default='Base08')
    parser.add_argument('--arm', choices=phase_search.ARMS, default='phased_coordinated')
    parser.add_argument('--seed', type=int, help='Child ID; default is first valid triple')
    parser.add_argument('--max-edits', type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    engine_rev = phase_search.validate_source(args.run)
    folder = args.run / args.base / args.arm
    roots = json.loads((folder / 'parents.json').read_text())
    trials = [json.loads(line) for line in (folder / 'trials.jsonl').read_text().splitlines()]
    chain = lineage(roots, trials, args.seed)
    args.out.mkdir(parents=True)
    report = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine_rev,
        project=revision(multi3.REPO),
        base=args.base,
        arm=args.arm,
        source_run=str(args.run),
        lineage=[x['seed'] for x in chain],
    )
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as native:
            setup, _ = multi3.prepare(native, 'bases/' + args.base + '.json')
            env = multi3.LaloEnv(native, setup)
            setup_hash = digest(dict(setup=setup, cards=env.cards, engine=engine_rev))
            if any(row['setup_hash'] != setup_hash for row in chain[1:]):
                raise ValueError('Setup does not match the saved lineage')
            report['setup_hash'] = setup_hash
            with (args.out / 'trials.jsonl').open('x') as log:
                report.update(analyze(env, chain, log, args.max_edits))
        if not report['reference_match']:
            raise RuntimeError('Previously observed reference scores did not reproduce')
        report['status'] = 'completed'
    except BaseException as e:
        report.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
