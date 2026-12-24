"""Offline full-attack search on training layouts only.

All candidate scores come from actual completed simulations, not route scores.
Produces privileged, deterministic replay-verified training examples; never
uses the search results as public observations or public plan selection.
"""
import argparse
import json
import random
from pathlib import Path

import multi3 as m
import strength_probe as strength
from engine_probe import revision, ENGINE_DIR
from lalo_tactics import Layout

# Larger initial waves, narrow center-out deployment, and two ways of spending
# the reserves. The existing controller remains the baseline.
FORMATIONS = (
    dict(formation='concentrated', burst=8, spacing=1., reinforce=False),
    dict(formation='concentrated', burst=8, spacing=1., reinforce=True),
    dict(formation='concentrated', burst=12, spacing=.75, reinforce=False),
    dict(formation='concentrated', burst=12, spacing=.75, reinforce=True),
    dict(formation='concentrated', burst=14, spacing=1., reinforce=True),
    dict(formation='concentrated', burst=6, spacing=1.5, reinforce=True),
)


def key(params):
    p = dict(params)
    for flag in ('route', 'protection', 'reinforce'):
        if not p.get(flag):
            p.pop(flag, None)
    if p.get('formation') == 'line':
        p.pop('formation')
    if 'entry_slot' in p:
        p.pop('route', None)
        p.pop('entry', None)
    return json.dumps(p, sort_keys=True)


def elites(rows, count, diversity):
    """Best completed runs, preserving different opening/entry families."""
    found, seen = [], set()
    for row in sorted(rows, key=m.rank, reverse=True):
        identity = diversity(row)
        if identity in seen:
            continue
        seen.add(identity)
        found.append(row)
        if len(found) >= count:
            break
    return found


def opening_family(row):
    p = row['params']
    return p['opening'], p['style'], p['queen_time'], p['aim'], p['delay']


def opening_rank(row):
    start = row['diagnostic']['opening']
    if start is None:
        return (-float('inf'),)*4
    hall = start['hall_hp_fraction']
    return (-(hall if hall is not None else 1.), -start['air_threat_remaining'],
            -start['enemy_heroes'], start['destruction'])


def opening_seeds(rows, count):
    # Reserve one slot for measured opening strength, not just complete results.
    candidates = elites(rows, count, opening_family)
    if count > 1:
        seen = {opening_family(r) for r in candidates[:-1]}
        eligible = [r for r in rows if opening_family(r) not in seen and r['diagnostic']['opening'] is not None]
        if eligible and len(candidates) == count:
            candidates[-1] = max(eligible, key=opening_rank)
    return candidates


def entry_family(row):
    return opening_family(row), tuple(row['entry'])


def refine_candidates(rows, count, rng, openings, edges, seen):
    """Mutate full plans, retaining all structural choices in the genome."""
    choices = dict(m.CHOICES, opening=range(openings), entry_slot=range(len(edges)),
                   formation=('line', 'concentrated'), burst=(4, 6, 8, 10, 12, 14),
                   spacing=(.75, 1., 1.5, 2., 2.5, 3.), reinforce=(False, True),
                   protection=(False, True), style=('itzu', 'selinho'))
    # Pin the actual entry, even for an original heuristic row.
    choices.pop('entry')
    candidates = elites(rows, 12, entry_family)
    for _ in range(count):
        for attempt in range(250):
            parent = rng.choice(candidates)
            p = dict(parent['params'], entry_slot=edges.index(parent['entry']))
            for k in rng.sample(list(choices), rng.randint(1, 4)):
                p[k] = rng.choice(choices[k])
            if key(p) not in seen:
                seen.add(key(p))
                yield p
                break
        else:
            raise RuntimeError('No new refinement candidate found')


def summary(rows):
    best = max(rows, key=m.rank)
    return dict(m.summary(rows), mean_stars=sum(r['stars'] for r in rows)/len(rows),
                best_seed=best['seed'], max_damage=max(r['destruction'] for r in rows),
                distinct_entries=len({tuple(r['entry']) for r in rows}))


def search(engine, name, args):
    if name not in strength.DEVELOPMENT:
        raise ValueError('Privileged search is restricted to training bases')
    setup, _ = m.prepare(engine, 'bases/'+name+'.json')
    env = m.LaloEnv(engine, setup)
    layout = Layout(env, diagnostic_full=True)
    folder = args.out / name
    folder.mkdir(parents=True)
    rng = random.Random(args.seed)
    rows, seen, phases = [], set(), {}
    def run(phase, params):
        before = len(rows)
        for p in params:
            if key(p) in seen:
                continue
            seen.add(key(p))
            row = strength.fight(env, layout, args.seed+len(rows), p)
            row.update(source='attack_search', phase=phase)
            rows.append(row)
            print(name, phase, row['seed'], row['stars'], row['destruction'],
                  row['entry'], 'best', m.rank(max(rows, key=m.rank))[:2], flush=True)
        subset = rows[before:]
        if subset:
            phases[phase] = summary(subset)
        m.write_json(folder/'games.json', rows)
        print(name, phase, phases.get(phase, {}), flush=True)

    # Unchanged controller and both previously tested entry heuristics are
    # competing starting points, rather than committing to either heuristic.
    initial = [p for style in ('itzu', 'selinho') for _,p in
               m.candidates(style, len(layout.openings), args, 0, [])]
    run('baseline', initial)
    run('route', [dict(p, route=True) for p in initial])
    seeds = opening_seeds(rows, args.entry_elites)
    print(name, 'selected openings', [(r['seed'], opening_rank(r)) for r in seeds], flush=True)
    run('entry_sweep', [dict(row['params'], entry_slot=i)
                        for row in seeds for i in range(len(layout.edges))])
    seeds = elites(rows, args.formation_elites, entry_family)
    run('formation', [dict(row['params'], entry_slot=layout.edges.index(row['entry']), **form)
                      for row in seeds for form in FORMATIONS])
    # Recompute elites between rounds; at least one full evaluation per mutant.
    remaining = args.refine
    while remaining:
        batch = min(remaining, 12)
        # Generator maintains an independent seen set so run() can still
        # recognize uniqueness and count actual evaluations.
        params = list(refine_candidates(rows, batch, rng, len(layout.openings),
                                        layout.edges, set(seen)))
        run('refine_'+str(args.refine-remaining), params)
        remaining -= batch

    best = max(rows, key=m.rank)
    m.save_best(folder, env, best)
    verified, signatures = [], set()
    for row in sorted(rows, key=m.rank, reverse=True):
        if (row['stars'], row['destruction']) != (3, 100) or row['rejected']:
            continue
        signature = tuple(tuple(a) for a in row['moves'])
        if signature in signatures:
            continue
        signatures.add(signature)
        dst = folder/'verified_triples'/str(row['seed'])
        dst.mkdir(parents=True)
        m.save_best(dst, env, row)
        verified.append(row['seed'])
    result = dict(phases=phases, overall=summary(rows), verified_triple_seeds=verified,
                  verified_distinct_triples=len(verified), best_params=best['params'])
    m.write_json(folder/'summary.json', result)
    print(name, 'search summary', result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=strength.DEVELOPMENT, default=['Base07', 'Base10'])
    parser.add_argument('--batch', type=int, default=12, help='initial candidates per style')
    parser.add_argument('--entry-elites', type=int, default=3)
    parser.add_argument('--formation-elites', type=int, default=4)
    parser.add_argument('--refine', type=int, default=48)
    parser.add_argument('--seed', type=int, default=301)
    args = parser.parse_args()
    if min(args.batch, args.entry_elites, args.formation_elites) < 1 or args.refine < 0 or len(set(args.bases)) != len(args.bases):
        parser.error('Positive search budgets, nonnegative refine and unique bases required')
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(status='running', privileged=True, split='training', engine=revision(ENGINE_DIR),
                  project=revision(m.REPO), settings={k:v for k,v in vars(args).items() if k != 'out'}, bases={})
    m.write_json(args.out/'summary.json', result)
    try:
        m.torch.set_num_threads(1)
        with m.Engine(1) as engine:
            for name in args.bases:
                result['bases'][name] = search(engine, name, args)
                m.write_json(args.out/'summary.json', result)
        result['status'] = 'completed'
    except BaseException as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        m.write_json(args.out/'summary.json', result)


if __name__ == '__main__':
    main()
