"""Offline full-attack search on training layouts only.

All candidate scores come from actual completed simulations, not route scores.
Produces privileged, deterministic replay-verified training examples; never
uses the search results as public observations or public plan selection.
"""
import argparse
import json
import random
from pathlib import Path

import multi3
import strength_probe as strength
from engine_probe import revision, ENGINE_DIR
from lalo_env import ABILITY_NAME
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
    for flag in ('route', 'protection', 'reinforce', 'wave_gap'):
        if not p.get(flag):
            p.pop(flag, None)
    if p.get('quake_time') == 1.3:
        p.pop('quake_time')
    if p.get('formation') == 'line':
        p.pop('formation')
    if p.get('queen_fire_delay') is not None:
        p.pop('aim', None)
    if 'entry_slot' in p:
        p.pop('route', None)
        p.pop('entry', None)
    return json.dumps(p, sort_keys=True)


def elites(rows, count, diversity):
    """Best completed runs, preserving different opening/entry families."""
    found, seen = [], set()
    for row in sorted((r for r in rows if not r['rejected']), key=multi3.rank, reverse=True):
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
    return p['opening'], p['style'], p['queen_time'], p['aim'], p['delay'], p.get('quake_time',1.3), p.get('queen_fire_delay')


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
        eligible = [r for r in rows if not r['rejected'] and opening_family(r) not in seen
                    and r['diagnostic']['opening'] is not None]
        if eligible and len(candidates) == count:
            candidates[-1] = max(eligible, key=opening_rank)
    return candidates


def entry_family(row):
    return opening_family(row), tuple(row['entry'])


def refine_candidates(rows, count, rng, openings, edges, seen):
    """Mutate full plans, retaining all structural choices in the genome."""
    choices = dict(multi3.CHOICES, opening=range(openings), entry_slot=range(len(edges)),
                   formation=('line', 'concentrated'), burst=(4, 6, 8, 10, 12, 14),
                   spacing=(.75, 1., 1.5, 2., 2.5, 3.), reinforce=(False, True),
                   protection=(False, True), style=('itzu', 'selinho'))
    # Pin the actual entry, even for an original heuristic row.
    choices.pop('entry')
    candidates = elites(rows, 12, entry_family)
    if not candidates:
        raise RuntimeError('No valid refinement parents')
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


def opening_profiles():
    """Explore alternative deployment/aim/quake timings; keep original as one."""
    return [
        {},
        dict(queen_time=1.5, aim=.75),
        dict(queen_time=3., aim=4.),
        dict(quake_time=5.5),
        dict(queen_time=3., aim=4., quake_time=7.),
    ]


def select_openings(probes, count):
    """Round-robin several measured objectives, with distinct opening lines."""
    usable = [r for r in probes if r['opening'] is not None and not r['rejected']]
    def hall(f):
        return f['hall_hp_fraction'] if f['hall_hp_fraction'] is not None else 1.
    objectives = [
        lambda f: (-f['air_threat_remaining'], -f['enemy_heroes'], -hall(f), f['opening_hero_hp']),
        lambda f: (-hall(f), -f['air_threat_remaining'], -f['enemy_heroes'], f['opening_hero_hp']),
        lambda f: (f['opening_hero_hp'], -f['enemy_heroes'], -f['air_threat_remaining'], -hall(f)),
    ]
    tables = [sorted(usable, key=lambda r: objective(r['opening']), reverse=True) for objective in objectives]
    picked, seen = [], set()
    for i in range(len(usable)):
        for table in tables:
            r = table[i]
            line = r['params']['opening']
            if line in seen:
                continue
            seen.add(line)
            picked.append(r)
            if len(picked) >= count:
                return picked
    return picked


def opening_branch(env, layout, previous, keep, run, rows, folder):
    """Probe all lines cheaply; evaluate only selected prefixes as full attacks."""
    parents = [max((r for r in previous if not r['rejected'] and
                    r['params']['style']==style and not r['params'].get('wave_gap')),
                   key=multi3.rank, default=None) for style in ('itzu','selinho')]
    parents = [r for r in parents if r is not None]
    if not parents:
        raise ValueError('No valid opening templates')
    run('opening_baseline', [r['params'] for r in parents])
    baseline = {key(r['params']):r for r in rows}
    for parent in parents:
        actual = baseline[key(parent['params'])]
        if any(actual[k] != parent[k] for k in ('stars','destruction','tick','moves','rejected')):
            raise RuntimeError(f'Opening baseline mismatch {parent["seed"]}')
    all_probes, selected, candidates, expected = [], [], [], {}
    for parent in parents:
        probes, seen = [], set()
        for i in range(len(layout.openings)):
            for change in opening_profiles():
                p = dict(parent['params'], opening=i, **change)
                if key(p) in seen:
                    continue
                seen.add(key(p))
                r = strength.opening_probe(env, layout, p)
                probes.append(dict(r, params=p, template_seed=parent['seed']))
        all_probes.extend(probes)
        chosen = select_openings(probes, keep)
        selected.extend(chosen)
        for probe in chosen:
            p = probe['params']
            # Maintain the previous entry as an option; also recompute route
            # from the real surviving defenses of the new opening.
            pinned = dict(p, entry_slot=layout.edges.index(tuple(parent['entry'])))
            adaptive = dict(p, entry=0, route=False)
            adaptive.pop('entry_slot',None)
            route = dict(adaptive, route=True)
            for variant in (pinned, adaptive, route):
                candidates.append(variant)
                expected[key(variant)] = probe
    multi3.write_json(folder/'opening_probes.json', all_probes)
    multi3.write_json(folder/'opening_selected.json', selected)
    run('opening_full', candidates)
    for row in rows:
        if row['phase'] != 'opening_full':
            continue
        r = expected[key(row['params'])]
        if (row['diagnostic']['opening'] != r['opening'] or
                row['actions'][:len(r['prefix'])] != r['prefix']):
            raise RuntimeError('Full replay disagrees with measured opening prefix')
    return dict(probes=len(all_probes), selected=len(selected), full_candidates=sum(r['phase']=='opening_full' for r in rows),
                valid_probes=sum(r['opening'] is not None and not r['rejected'] for r in all_probes))



ARROW_DELAYS = (.25, .75, 1.5, 2.5, 4.)


def timing_variants(params, parent_entry, edges):
    """Same three continuation choices for both arms of an opening pair."""
    pinned = dict(params, entry_slot=edges.index(tuple(parent_entry)))
    adaptive = dict(params, entry=0, route=False)
    adaptive.pop('entry_slot', None)
    return (pinned, adaptive, dict(adaptive, route=True))


def opening_timing_branch(env, layout, previous, keep, run, rows, folder):
    """Probe scheduled Giant Arrow pulses, compare selected ones with same-line controls.

    This is privileged development only. Exact and heuristic continuations have
    the same parent parameters and entry options; legal timing can affect the
    state at Hound deployment and therefore adaptive entry choice.
    """
    parents = [max((r for r in previous if not r['rejected'] and
                    r['params']['style'] == style and not r['params'].get('wave_gap') and
                    r['params'].get('queen_fire_delay') is None), key=multi3.rank, default=None)
               for style in ('itzu', 'selinho')]
    parents = [r for r in parents if r is not None]
    if not parents:
        raise ValueError('No valid heuristic opening parents')
    run('timing_reference', [r['params'] for r in parents])
    refs = {key(r['params']): r for r in rows}
    for parent in parents:
        if any(refs[key(parent['params'])][k] != parent[k]
               for k in ('stars', 'destruction', 'tick', 'moves', 'rejected')):
            raise RuntimeError(f'Timing reference mismatch {parent["seed"]}')
    arrow_card = next(i for i, card in enumerate(env.cards)
                      if card['name'] == ABILITY_NAME.format('Archer Queen'))
    def valid_prefix(probe):
        return probe['opening'] is not None and not probe['rejected']
    def has_arrow(probe):
        return valid_prefix(probe) and any(a[0] == arrow_card for a in probe['prefix'])
    probes, matched, expected = [], [], {}
    for parent in parents:
        controls, options = {}, []
        for line in range(len(layout.openings)):
            p = dict(parent['params'], opening=line)
            control = dict(strength.opening_probe(env, layout, p), params=p,
                           template_seed=parent['seed'], arm='heuristic')
            controls[line] = control
            probes.append(control)
            seen = {tuple(tuple(a) for a in control['prefix'])}
            for delay in ARROW_DELAYS:
                exact = dict(p, queen_fire_delay=delay)
                trial = dict(strength.opening_probe(env, layout, exact), params=exact,
                             template_seed=parent['seed'], arm='scheduled')
                sig = tuple(tuple(a) for a in trial['prefix'])
                trial['duplicate_prefix'] = sig in seen
                seen.add(sig)
                probes.append(trial)
                if valid_prefix(control) and has_arrow(trial) and not trial['duplicate_prefix']:
                    options.append(trial)
        for trial in select_openings(options, keep):
            control = controls[trial['params']['opening']]
            for mode, c, e in zip(('pinned', 'adaptive', 'route'),
                                  timing_variants(control['params'], parent['entry'], layout.edges),
                                  timing_variants(trial['params'], parent['entry'], layout.edges)):
                ck, ek = key(c), key(e)
                expected[ck], expected[ek] = control, trial
                matched.append(dict(template_seed=parent['seed'], line=trial['params']['opening'],
                                    delay=trial['params']['queen_fire_delay'], entry_mode=mode,
                                    control_params=c, exact_params=e, control_key=ck, exact_key=ek))
    multi3.write_json(folder/'timing_probes.json', probes)
    run('timing_heuristic', [pair['control_params'] for pair in matched])
    run('timing_scheduled', [pair['exact_params'] for pair in matched])
    lookup = {key(r['params']): r for r in rows}
    for signature, probe in expected.items():
        actual = lookup[signature]
        if (actual['diagnostic']['opening'] != probe['opening'] or
                actual['actions'][:len(probe['prefix'])] != probe['prefix']):
            raise RuntimeError('Full replay disagrees with scheduled opening prefix')
    for pair in matched:
        c, e = (lookup[pair[k]] for k in ('control_key', 'exact_key'))
        control, exact = ([r['stars'], r['destruction']] for r in (c,e))
        before, after = c['diagnostic']['opening'], e['diagnostic']['opening']
        fields = ('tick', 'destruction', 'air_threat_remaining', 'enemy_heroes',
                  'hall_hp_fraction', 'opening_hero_hp')
        delta = {k: after[k]-before[k] if after[k] is not None and before[k] is not None else None
                 for k in fields}
        pair.update(control_seed=c['seed'], exact_seed=e['seed'], control=control, exact=exact,
                    opening_delta=delta,
                    outcome=('invalid' if c['rejected'] or e['rejected'] else
                             'win' if exact > control else 'loss' if exact < control else 'tie'))
    multi3.write_json(folder/'timing_pairs.json', matched)
    valid_pairs = [p for p in matched if p['outcome'] != 'invalid']
    return dict(probes=len(probes), valid_prefixes=sum(valid_prefix(p) for p in probes),
                prefixes_with_arrow=sum(has_arrow(p) for p in probes),
                duplicate_scheduled_prefixes=sum(p.get('duplicate_prefix', False) for p in probes),
                pairs=len(matched), unique_full_candidates=len(expected), full_simulations=len(rows),
                mean_paired_damage_delta=(sum(p['exact'][1]-p['control'][1] for p in valid_pairs)/len(valid_pairs)
                                          if valid_pairs else None),
                outcomes={k:sum(p['outcome']==k for p in matched) for k in ('win','loss','tie','invalid')},
                control_best=max((p['control'] for p in matched if p['outcome'] != 'invalid'), default=None),
                scheduled_best=max((p['exact'] for p in matched if p['outcome'] != 'invalid'), default=None))

def summary(rows):
    best = max(rows, key=multi3.rank)
    valid = [r for r in rows if not r['rejected']]
    return dict(multi3.summary(rows), mean_stars=sum(r['stars'] for r in rows)/len(rows),
                best_seed=best['seed'], max_damage=max(r['destruction'] for r in rows),
                distinct_entries=len({tuple(r['entry']) for r in rows}),
                valid_games=len(valid), invalid_games=len(rows)-len(valid),
                valid_best=list(multi3.rank(max(valid, key=multi3.rank))[:2]) if valid else None,
                valid_mean_damage=sum(r['destruction'] for r in valid)/len(valid) if valid else None,
                valid_triples=sum((r['stars'], r['destruction']) == (3, 100) for r in valid),
                valid_unique_orders=len({tuple(tuple(a) for a in r['moves']) for r in valid}))


def search(engine, name, args):
    if name not in strength.DEVELOPMENT:
        raise ValueError('Privileged search is restricted to training bases')
    setup, _ = multi3.prepare(engine, 'bases/'+name+'.json')
    env = multi3.LaloEnv(engine, setup)
    env.full_horizon = getattr(args, 'full_horizon', False)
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
                  row['entry'], 'best', multi3.rank(max(rows, key=multi3.rank))[:2], flush=True)
        subset = rows[before:]
        if subset:
            phases[phase] = summary(subset)
        multi3.write_json(folder/'games.json', rows)
        print(name, phase, phases.get(phase, {}), flush=True)

    wave_from = getattr(args, 'wave_from', None)
    pairs = {}
    opening_result = None
    opening_from = getattr(args, 'opening_from', None)
    if opening_from:
        previous = json.loads((opening_from/name/'games.json').read_text())
        if not previous or any(r.get('source') != 'attack_search' or r.get('privileged') is not True for r in previous):
            raise ValueError('Require private attack_search candidates')
        opening_result = (opening_timing_branch if getattr(args, 'opening_timing', False) else opening_branch)(
            env, layout, previous, args.opening_keep, run, rows, folder)
    elif wave_from:
        previous = json.loads((wave_from/name/'games.json').read_text())
        if not previous or any(r.get('source') != 'attack_search' or r.get('privileged') is not True
                               for r in previous):
            raise ValueError('Require private attack_search candidates')
        parents = elites([r for r in previous if not r['rejected'] and not r['params'].get('wave_gap')],
                         args.wave_parents, entry_family)
        if not parents:
            raise ValueError('No valid wave parents')
        run('wave_baseline', [r['params'] for r in parents])
        baselines = {key(r['params']):r for r in rows}
        for parent in parents:
            row = baselines[key(parent['params'])]
            if any(row[k] != parent[k] for k in ('stars','destruction','tick','moves','rejected')):
                raise RuntimeError(f'{name}: baseline replay mismatch {parent["seed"]}')
        for gap in (.55, 1.1):
            phase = f'wave_{gap}'
            run(phase, [dict(r['params'], wave_gap=gap) for r in parents])
            comparisons = []
            for row in rows:
                if row['phase'] != phase:
                    continue
                p = dict(row['params'])
                p.pop('wave_gap')
                baseline = baselines[key(p)]
                # Score quality first: faster equal-score attacks are not wins.
                delta = (row['stars'],row['destruction'])
                before = (baseline['stars'],baseline['destruction'])
                comparisons.append(dict(baseline_seed=baseline['seed'], candidate_seed=row['seed'],
                                        baseline=before, candidate=delta,
                                        outcome='invalid' if row['rejected'] else 'win' if delta>before else 'loss' if delta<before else 'tie'))
            pairs[phase] = comparisons
        multi3.write_json(folder/'wave_pairs.json', pairs)
    else:
        # Unchanged controller and both previously tested entry heuristics are
        # competing starting points, rather than committing to either heuristic.
        initial = [p for style in ('itzu', 'selinho') for _,p in
                   multi3.candidates(style, len(layout.openings), args, 0, [])]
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

    valid_rows = [r for r in rows if not r['rejected']]
    if not valid_rows:
        raise RuntimeError('No valid full attack candidate')
    best = max(valid_rows, key=multi3.rank)
    multi3.save_best(folder, env, best)
    verified, signatures = [], set()
    for row in sorted(rows, key=multi3.rank, reverse=True):
        if (row['stars'], row['destruction']) != (3, 100) or row['rejected']:
            continue
        signature = tuple(tuple(a) for a in row['moves'])
        if signature in signatures:
            continue
        signatures.add(signature)
        dst = folder/'verified_triples'/str(row['seed'])
        dst.mkdir(parents=True)
        multi3.save_best(dst, env, row)
        verified.append(row['seed'])
    result = dict(phases=phases, overall=summary(rows), verified_triple_seeds=verified,
                  verified_distinct_triples=len(verified), best_params=best['params'])
    if opening_result is not None:
        result['opening_search'] = opening_result
    if pairs:
        result['wave_pairs'] = {phase: {k:sum(r['outcome']==k for r in entries) for k in ('win','loss','tie','invalid')}
                                for phase,entries in pairs.items()}
    multi3.write_json(folder/'summary.json', result)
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
    parser.add_argument('--full-horizon', action='store_true',
                        help='Use native completion/end tick instead of the heuristic early stop')
    expansion = parser.add_mutually_exclusive_group()
    expansion.add_argument('--wave-from', type=Path, help='Retest diverse existing plans with coordinated wave cadence')
    expansion.add_argument('--opening-from', type=Path, help='Probe all opening lines and test promising prefixes')
    parser.add_argument('--opening-keep', type=int, default=6)
    parser.add_argument('--opening-timing', action='store_true',
                        help='Paired simulator sweep of explicit Queen ability timings with --opening-from')
    parser.add_argument('--wave-parents', type=int, default=12)
    args = parser.parse_args()
    if min(args.batch, args.entry_elites, args.formation_elites) < 1 or args.refine < 0 or len(set(args.bases)) != len(args.bases):
        parser.error('Positive search budgets, nonnegative refine and unique bases required')
    if args.wave_parents < 1 or args.opening_keep < 1:
        parser.error('Positive wave parent count required')
    if args.opening_timing and (not args.opening_from or not args.full_horizon):
        parser.error('--opening-timing requires --opening-from and --full-horizon')
    source_run = args.wave_from or args.opening_from
    if source_run:
        manifest = json.loads((source_run/'summary.json').read_text())
        current_engine = revision(ENGINE_DIR)
        if (not current_engine or manifest.get('engine') != current_engine or manifest.get('status') != 'completed'
                or manifest.get('privileged') is not True or manifest.get('split') != 'training'
                or not set(args.bases) <= set(manifest['bases'])):
            parser.error('Require a completed private training attack search from the current engine revision')
        if args.full_horizon != (manifest.get('evaluation') == 'native_full_horizon'):
            parser.error('Source and new search must use the same evaluation mode')
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(status='running', privileged=True, split='training', engine=revision(ENGINE_DIR),
                  evaluation='native_full_horizon' if args.full_horizon else 'heuristic_early_stop',
                  project=revision(multi3.REPO), settings={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items() if k != 'out'}, bases={})
    multi3.write_json(args.out/'summary.json', result)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as engine:
            for name in args.bases:
                result['bases'][name] = search(engine, name, args)
                multi3.write_json(args.out/'summary.json', result)
        result['status'] = 'completed'
    except BaseException as error:
        result.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        multi3.write_json(args.out/'summary.json', result)


if __name__ == '__main__':
    main()
