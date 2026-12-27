"""Private, controlled full-replay experiment; never use held-out bases."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter as clock

import multi3
import replay_search
from engine_probe import digest, revision, ENGINE_DIR
from lalo_env import MAP_SIZE, PLACE_TICKS, WAIT_TICKS
from base_map import center

PHASES = ('opening', 'main', 'cleanup')
ARMS = ('legacy', 'unbudgeted_single', 'phased_single', 'phased_coordinated')
BASES = ('Base08', 'Base11', 'Base15')
OPERATORS = ('position', 'timing', 'target')


def effective(actions, cards):
    """Timed native intent, independent of wait chunks and ignored cells."""
    return tuple(
        (t, c, 0 if cards[c]['kind'] == 'hero_ability' else p) for _, t, c, p in replay_search.orders(actions, cards)
    )


def compile_actions(commands):
    """Canonical long-first waits, no trailing waits (execute supplies those)."""
    actions, tick = [], 0
    for t, c, p in commands:
        gap = t - tick
        if gap < 0 or gap % WAIT_TICKS[0]:
            return None
        long, short = divmod(gap, WAIT_TICKS[1])
        actions.extend([(1, 0)] * long + [(0, 0)] * (short // WAIT_TICKS[0]))
        actions.append((c, p))
        tick = t + PLACE_TICKS
    return tuple(actions)


def partition(commands, cards):
    names = [cards[c]['name'] for _, c, _ in commands]
    squads = [i for i, n in enumerate(names) if n == 'Balloon Squad']
    start = next((i for i, n in enumerate(names) if n in ('Ice Hound', 'Balloon Squad')), len(names))
    reserves = set(squads[max(2, len(squads) - 4) :])
    result = []
    for i, name in enumerate(names):
        if 'Warden' in name:
            phase = 'main'
        elif i < start:
            phase = 'opening'
        elif i in reserves or name in ('Minion', 'Archer'):
            phase = 'cleanup'
        else:
            phase = 'main'
        result.append(phase)
    return result


def distance(a, b):
    return ((a % MAP_SIZE - b % MAP_SIZE) ** 2 + (a // MAP_SIZE - b // MAP_SIZE) ** 2) ** 0.5


def warden_guard(before, after, cards):
    """Preserve Warden association with the initial balloon wave, not heroes."""

    def wave(commands):
        w = next(((t, p) for t, c, p in commands if cards[c]['name'] == 'Grand Warden'), None)
        first = [(t, p) for t, c, p in commands if cards[c]['name'] == 'Balloon Squad'][:2]
        return w, first

    w, first = wave(before)
    v, second = wave(after)
    if not w or not first or not v or not second:
        return True
    # Do not make an existing coupling worse beyond the small local tolerance.
    return abs(v[0] - second[0][0]) <= max(abs(w[0] - first[0][0]), 64) and min(
        distance(v[1], p) for _, p in second
    ) <= max(min(distance(w[1], p) for _, p in first), 4)


def mutate(env, parent, rng, phase, operator, count):
    commands = effective(parent['actions'], env.cards)
    phases = partition(commands, env.cards)
    indices = [i for i, p in enumerate(phases) if phase is None or p == phase]
    if not indices:
        return None
    changed = list(commands)
    edits = []
    # In the global arm an anchor is sampled uniformly from all commands.
    # Coordinated edits always stay in the anchor's phase.
    anchor = rng.choice(indices)
    phase = phases[anchor]
    partners = [i for i in indices if i != anchor and phases[i] == phase]
    if count > 1 and not partners:
        return None
    for i in [anchor] + (rng.sample(partners, count - 1) if count > 1 else []):
        t, c, p = changed[i]
        card = env.cards[c]
        if operator == 'timing':
            q = t + rng.choice((-8, -4, -2, -1, 1, 2, 4, 8)) * WAIT_TICKS[0]
            replacement = (q, c, p)
        else:
            if card['kind'] == 'hero_ability':
                return None
            if operator == 'target':
                if phase == 'cleanup':
                    targets = [b['position'] for b in parent['remaining']]
                else:
                    # Use known static targets, not a single prescribed objective.
                    targets = [center(b) for b in env.buildings if b['name'] != 'Hidden Tesla']
                if not targets:
                    return None
                cell = replay_search.nearest_to_point(env, c, rng.choice(targets))
            else:
                cell = replay_search.nearest_allowed(
                    env, c, (p % MAP_SIZE + rng.randint(-6, 6), p // MAP_SIZE + rng.randint(-6, 6))
                )
            replacement = (t, c, cell)
        if replacement == changed[i]:
            return None
        edits.append(dict(index=i, card=card['name'], before=changed[i], after=replacement))
        changed[i] = replacement
    if not warden_guard(commands, changed, env.cards):
        return None
    actions = compile_actions(changed)
    if actions is None:
        return None
    return actions, dict(kind=operator, phase=phase, edits=edits, coordinated=count > 1)


def changes(parent, candidate, cards):
    a, b = effective(parent, cards), effective(candidate, cards)
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    edits = [
        dict(operation=op, parent=a[i:j], candidate=b[k:l])
        for op, i, j, k, l in SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
        if op != 'equal'
    ]
    return dict(
        edits=edits,
        changed_commands=sum(max(len(e['parent']), len(e['candidate'])) for e in edits),
        prefix=a[:n],
        first_difference_tick=min([x[n][0] for x in (a, b) if n < len(x)], default=None),
        parent_suffix=a[n:],
        candidate_suffix=b[n:],
    )


def metrics(trials, archive, counts, elapsed, budget, roots):
    valid = [x for x in trials if x['valid']]
    best = max(archive, key=replay_search.finish_rank)
    return dict(
        budget=budget,
        simulations=len(trials),
        shortfall=budget - len(trials),
        valid=len(valid),
        invalid=len(trials) - len(valid),
        unique_proposals=len({x['candidate_hash'] for x in trials}),
        unique_executed=len({digest(x['moves']) for x in valid}),
        mean_damage=mean(x['destruction'] for x in valid) if valid else None,
        stars=dict(Counter(str(x['stars']) for x in valid)),
        triples=sum(x['stars'] == 3 for x in valid),
        triple_rate=sum(x['stars'] == 3 for x in valid) / len(trials) if trials else None,
        best=[best['stars'], best['destruction']],
        best_seed=best['seed'],
        triple_roots=sorted({x['root_seed'] for x in archive if x['stars'] == 3}),
        families=len({replay_search.root_family(x) for x in archive}),
        triple_families=len({replay_search.root_family(x) for x in archive if x['stars'] == 3}),
        best_by_root={
            str(root['root_seed']): list(
                replay_search.finish_rank(
                    max((x for x in archive if x['root_seed'] == root['root_seed']), key=replay_search.finish_rank)
                )[:2]
            )
            for root in roots
        },
        root_count=len(roots),
        counts=dict(counts),
        wall_s=elapsed,
        simulation_s=sum(x['simulation_s'] for x in trials),
        better_than_parent=sum(
            x['delta'] is not None and (x['delta']['stars'], x['delta']['destruction']) > (0, 0) for x in trials
        ),
    )


def run_arm(env, roots, arm, args, folder, setup_hash):
    folder.mkdir()
    multi3.write_json(folder / 'parents.json', roots)
    rng = random.Random(args.seed)
    archive, trials, counts = list(roots), [], Counter()
    seen = {effective(x['actions'], env.cards) for x in roots}
    streams = {}
    budget = 3 * args.per_phase
    start = clock()
    with (folder / 'trials.jsonl').open('x') as log:
        for n in range(budget):
            # Identical parent policy across experimental arms; legacy retains
            # its original balanced global elite selection.
            root = roots[n % len(roots)]['root_seed']
            if arm == 'legacy':
                elite = sorted(archive, key=replay_search.finish_rank, reverse=True)[: len(roots)]
                parent = elite[n % len(elite)]
                if n % 2 == 0:
                    root = roots[(n // 2) % len(roots)]['root_seed']
                    members = sorted(
                        (x for x in archive if x['root_seed'] == root), key=replay_search.finish_rank, reverse=True
                    )[:2]
                    parent = members[(n // (2 * len(roots))) % len(members)]
            else:
                parent = max((x for x in archive if x['root_seed'] == root), key=replay_search.finish_rank)
            phase = PHASES[(n // len(roots)) % 3] if arm.startswith('phased') else None
            operator = OPERATORS[(n // (3 * len(roots))) % len(OPERATORS)]
            count = 2 if arm == 'phased_coordinated' and (n // (3 * len(roots))) % 2 else 1
            if arm == 'legacy':
                targeted = n % 3 != 2
                stream = streams.setdefault(
                    (parent['seed'], targeted), replay_search.proposals(env, parent, rng, finish=targeted)
                )
            for _ in range(args.max_proposals):
                counts['drawn'] += 1
                proposal = next(stream) if arm == 'legacy' else mutate(env, parent, rng, phase, operator, count)
                if proposal is None:
                    counts['infeasible_proposal'] += 1
                    continue
                actions, mutation = proposal
                key = effective(actions, env.cards)
                if key in seen:
                    counts['duplicates_skipped'] += 1
                    continue
                actions = compile_actions(key)
                if actions is None:
                    counts['infeasible_proposal'] += 1
                    continue
                break
            else:
                counts[f'shortfall:{phase or "global"}:{operator}:{count}'] += 1
                continue
            seen.add(key)
            diff = changes(parent['actions'], actions, env.cards)
            parent_phases = partition(effective(parent['actions'], env.cards), env.cards)
            actual_phase = mutation.get('phase') or (
                parent_phases[len(diff['prefix'])] if len(diff['prefix']) < len(parent_phases) else 'cleanup'
            )
            t = clock()
            trace = {}
            result = replay_search.execute(env, actions, trace=trace)
            duration = clock() - t
            delta = {k: result[k] - parent[k] for k in ('stars', 'destruction', 'tick')} if result['valid'] else None
            result.update(
                seed=-(n + 1),
                parent_seed=parent['seed'],
                root_seed=parent['root_seed'],
                privileged=True,
                source='phase_search',
                arm=arm,
                setup_hash=setup_hash,
                mutation=mutation,
                allocated_phase=phase,
                phase=actual_phase,
                candidate_hash=digest(key),
                proposed_actions=actions,
                counterfactual=diff,
                execution_trace=trace,
                parent_score={k: parent[k] for k in ('stars', 'destruction', 'tick')},
                delta=delta,
                simulation_s=duration,
                wall_s=clock() - start,
            )
            trials.append(result)
            if result['valid']:
                executed = effective(result['actions'], env.cards)
                if executed not in {effective(x['actions'], env.cards) for x in archive}:
                    archive.append(result)
                seen.add(executed)
            counts['phase:' + actual_phase] += 1
            counts['operator:' + mutation['kind']] += 1
            counts[f'root:{parent["root_seed"]}:{actual_phase}'] += 1
            counts['multi_command' if diff['changed_commands'] > 1 else 'single_command'] += 1
            result['best_so_far'] = list(replay_search.finish_rank(max(archive, key=replay_search.finish_rank))[:2])
            log.write(json.dumps(result) + '\n')
            log.flush()
            if (n + 1) % 12 == 0:
                print(folder.name, n + 1, 'simulations', len(trials), 'best', result['best_so_far'], flush=True)
    elapsed = clock() - start
    best = max(archive, key=replay_search.finish_rank)
    t = clock()
    multi3.save_best(folder, env, best)
    report = metrics(trials, archive, counts, elapsed, budget, roots)
    report['verification_s'] = clock() - t
    multi3.write_json(folder / 'summary.json', report)
    return report


def load_roots(env, source):
    rows = json.loads(source.read_text())
    if len(rows) != 4 or len({x['seed'] for x in rows}) != 4:
        raise ValueError(f'{source}: expected four distinct original roots')
    roots = []
    for row in rows:
        if (
            row.get('privileged') is not True
            or row.get('source') != 'replay_search'
            or row.get('parent_seed') is not None
        ):
            raise ValueError('Expected original private replay roots, not refined descendants')
        original = replay_search.execute(env, replay_search.signature(row['actions']))
        if not original['valid'] or any(original[k] != row[k] for k in ('stars', 'destruction', 'tick')):
            raise RuntimeError(f'Original root mismatch: {source} {row["seed"]}')
        canonical = replay_search.execute(env, compile_actions(effective(row['actions'], env.cards)))
        if not canonical['valid'] or any(canonical[k] != row[k] for k in ('stars', 'destruction')):
            raise RuntimeError(f'Canonical root score mismatch: {source} {row["seed"]}')
        canonical.update(
            seed=row['seed'],
            root_seed=row['seed'],
            parent_seed=None,
            original_tick=row['tick'],
            original_actions=row['actions'],
            privileged=True,
        )
        roots.append(canonical)
    if len({effective(x['actions'], env.cards) for x in roots}) != 4:
        raise ValueError('Duplicate effective original roots')
    return roots


def validate_source(source):
    manifest = json.loads((source / 'summary.json').read_text())
    engine = revision(ENGINE_DIR)
    if (
        not engine
        or manifest.get('engine') != engine
        or manifest.get('status') != 'completed'
        or manifest.get('split') != 'training'
        or manifest.get('privileged') is not True
    ):
        raise ValueError('Require completed private training source on the same engine revision')
    return engine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bases', nargs='+', choices=BASES, default=list(BASES))
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--per-phase', type=int, default=48)
    p.add_argument('--max-proposals', type=int, default=500)
    p.add_argument('--seed', type=int, default=403)
    args = p.parse_args()
    if (
        args.per_phase <= 0
        or args.per_phase % 4
        or args.max_proposals < 1
        or len(set(args.bases)) != len(args.bases)
        or len(set(args.arms)) != len(args.arms)
    ):
        p.error('Positive per-phase multiple of four, positive proposal cap and unique bases/arms required')
    engine = validate_source(args.run)
    historic = json.loads((args.run / 'summary.json').read_text()).get('bases', {})
    args.out.mkdir(parents=True)
    manifest = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine,
        project=revision(multi3.REPO),
        source_run=str(args.run),
        seed=args.seed,
        per_phase=args.per_phase,
        max_proposals=args.max_proposals,
        arms=args.arms,
        bases={},
    )
    multi3.write_json(args.out / 'summary.json', manifest)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as native:
            for name in args.bases:
                folder = args.out / name
                folder.mkdir()
                setup, _ = multi3.prepare(native, 'bases/' + name + '.json')
                env = multi3.LaloEnv(native, setup)
                private = dict(setup=setup, cards=env.cards, engine=engine)
                setup_hash = digest(private)
                multi3.write_json(folder / 'setup.json', private)
                t = clock()
                roots = load_roots(env, args.run / name / 'parents.json')
                row = dict(
                    root_replay_s=clock() - t,
                    setup_hash=setup_hash,
                    arms={},
                    historical={
                        k: v
                        for k, v in historic.get(name, {}).items()
                        if k in ('baseline', 'best', 'trials', 'valid', 'mean_damage', 'observed_triples')
                    },
                )
                manifest['bases'][name] = row
                for arm in args.arms:
                    row['arms'][arm] = run_arm(env, roots, arm, args, folder / arm, setup_hash)
                    multi3.write_json(args.out / 'summary.json', manifest)
        aggregate = {}
        for arm in args.arms:
            data = [x['arms'][arm] for x in manifest['bases'].values()]
            aggregate[arm] = dict(
                bases_with_triple=sum(x['best'][0] == 3 for x in data),
                best_by_base={name: x['arms'][arm]['best'] for name, x in manifest['bases'].items()},
                simulations=sum(x['simulations'] for x in data),
                valid=sum(x['valid'] for x in data),
                triples=sum(x['triples'] for x in data),
                wall_s=sum(x['wall_s'] for x in data),
                mean_damage=(
                    sum(x['mean_damage'] * x['valid'] for x in data if x['valid']) / sum(x['valid'] for x in data)
                    if any(x['valid'] for x in data)
                    else None
                ),
            )
        for name, row in manifest['bases'].items():
            cutoff = min(x['wall_s'] for x in row['arms'].values())
            for arm, report in row['arms'].items():
                directory = args.out / name / arm
                roots = json.loads((directory / 'parents.json').read_text())
                trials = [json.loads(line) for line in (directory / 'trials.jsonl').read_text().splitlines()]
                completed = [x for x in trials if x['wall_s'] <= cutoff]
                best = max(roots + [x for x in completed if x['valid']], key=replay_search.finish_rank)
                report['common_time'] = dict(
                    seconds=cutoff, simulations=len(completed), best=[best['stars'], best['destruction']]
                )
                multi3.write_json(directory / 'summary.json', report)
        manifest['aggregate'] = aggregate
        manifest['status'] = 'completed'
    except BaseException as e:
        manifest.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', manifest)


if __name__ == '__main__':
    main()
