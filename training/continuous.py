"""Continuous training (V4): existing plan generators, persistent experience,
paired ranker comparison, public-proxy imitation and isolated validation.

No test bases are loaded. Only native full-horizon current-setup results fit the
candidate evaluator. Old runs are historical seed proposals, not comparable labels.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import mean
from time import monotonic
from types import SimpleNamespace
import os
import numpy as np
import torch

import multi3
import attack_search
import strategic_search
import strength_probe as strength
import phase_search
import replay_search
import lookahead
import continuous_policy as policy
import continuous_ppo as ppo
import continuous_strategy as strategy
from continuous_preflight import PreflightError, check_run, experience_setups
from continuous_store import Store
from engine_probe import revision, ENGINE_DIR, digest
from multi_data import GROUPS
from lalo_tactics import Layout

SCHEMA = 4


def rank(row):
    return (row.get('stars', 0), row.get('destruction', 0), -row.get('tick', 11250)) if row.get('valid') else (-1, 0, 0)


def candidate_key(env, candidate):
    if candidate['kind'] == 'script':
        return digest(['script', phase_search.effective(candidate['actions'], env.cards)])
    return digest(['macro', attack_search.key(candidate['params']), candidate.get('plan')])


def feature(env, layout, candidate):
    # Compact hashed nonlinear/categorical plan descriptors; no observed future
    # score, native damage, hidden-state or validation label in feature vector.
    features = np.zeros(192, np.float64)
    features[0] = 1.0

    def add(name, value=1.0):
        index = 1 + int(hashlib.sha256(name.encode()).hexdigest()[:10], 16) % (len(features) - 1)
        features[index] += value

    add('kind:' + candidate['kind'])
    add('operator:' + candidate.get('operator', 'unknown'))
    for building in layout.base.buildings:
        if building['name'] == 'Hidden Tesla':
            continue
        add('def:' + building['name'], 0.05)
        add('def:' + building['name'] + ':sector:' + str((int(building['x']) // 10, int(building['y']) // 10)), 0.15)
    if candidate['kind'] == 'macro':
        params = candidate['params']
        plan = candidate.get('plan') or layout.openings[params['opening']]
        for parameter, setting in sorted(params.items()):
            add(f'param:{parameter}:{setting}')
            if isinstance(setting, (int, float)):
                add('num:' + parameter, float(setting) / 32)
        for name in ('duke', 'queen', 'quake'):
            x, y = plan[name]
            add(name + ':sector:' + str((int(x) // 10, int(y) // 10)))
            add(name + ':x', x / 50)
            add(name + ':y', y / 50)
    else:
        commands = phase_search.effective(candidate['actions'], env.cards)
        for tick, card, cell in commands:
            name = env.cards[card]['name']
            add(name + ':phase:' + str(tick // 1875), 0.2)
            if name in (
                'Archer Queen',
                'Dragon Duke',
                'Grand Warden',
                'Balloon Squad',
                'Freeze',
                'Haste',
                'Overgrowth',
            ):
                add(name + ':sector:' + str((cell % 50 // 10, cell // 50 // 10)), 0.2)
        add('length', len(commands) / 50)
    return features.tolist()


def fit_ranker(records):
    rows = [(c['features'], row) for _, _, _, c, row in records if 'features' in c]
    if len(rows) < 12:
        return None
    X = np.asarray([f for f, _ in rows])
    y = (
        np.array([(101 * r.get('stars', 0) + r.get('destruction', 0)) if r.get('valid') else -20 for _, r in rows])
        / 403
    )
    # Regularized lightweight regression; fixed before the comparison batch.
    return np.linalg.solve(X.T @ X + np.eye(X.shape[1]) * 2.0, X.T @ y)


def choose_arms(pool, budget, weights, seed):
    if len(pool) < budget:
        raise ValueError('Insufficient unique candidates')
    rng = random.Random(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)
    n = max(1, budget // 3)
    # Shared model-independent exploration includes a fresh concept when possible.
    fresh = [i for i in order if pool[i].get('operator', '').startswith(('fresh', 'concept:'))]
    seeds = [i for i in order if pool[i].get('operator') == 'historical_seed']
    explore = fresh[:1] + seeds[: max(0, n - 1)]
    explore = (explore + [i for i in order if i not in explore])[:n]
    rest = [i for i in order if i not in explore]
    baseline = explore + rest[: budget - n]
    learned = explore + (
        sorted(rest, key=lambda i: float(np.dot(pool[i]['features'], weights)), reverse=True)[: budget - n]
        if weights is not None
        else rest[: budget - n]
    )
    return dict(control=baseline, learned=learned, exploration=explore, ranker_ready=weights is not None)


def record_score(rows):
    valid = [r for r in rows if r.get('valid')]
    n = len(rows)
    return dict(
        games=n,
        valid=len(valid),
        triples=sum(r['stars'] == 3 for r in valid),
        mean_stars=sum(r.get('stars', 0) for r in valid) / n if n else None,
        mean_damage=sum(r.get('destruction', 0) for r in valid) / n if n else None,
        best=list(max(map(rank, valid))[:2]) if valid else [0, 0],
    )


def setup_for(native, base):
    setup, _ = multi3.prepare(native, 'bases/' + base + '.json')
    env = multi3.LaloEnv(native, setup)
    env.full_horizon = True
    return (
        env,
        Layout(env, diagnostic_full=True),
        digest(dict(setup=setup, cards=env.cards, mode='native_full_horizon')),
    )


def generate(store, base, env, layout, setup, size, seed):
    rng = random.Random(seed)
    history = list(store.experiences(base, setup))
    known = {x[0] for x in history}
    executed = {
        digest(phase_search.effective(x[4]['actions'], env.cards))
        for x in history
        if x[4].get('valid') and x[4].get('actions')
    }
    parents = sorted(
        (x for x in history if x[4].get('valid') and x[4].get('actions')), key=lambda x: rank(x[4]), reverse=True
    )[:12]
    macros = [
        dict(x[4], entry=tuple(x[4]['entry']))
        for x in parents
        if x[3]['kind'] == 'macro' and not x[3].get('plan') and x[4].get('entry')
    ]
    pool = []
    seen = set()

    def offer(candidate):
        try:
            ident = digest([base, setup, candidate_key(env, candidate)])
        except (KeyError, IndexError, ValueError, TypeError):
            return
        if ident in seen or ident in known:
            return
        if (
            candidate['kind'] == 'script'
            and digest(phase_search.effective(candidate['actions'], env.cards)) in executed
        ):
            return
        try:
            features = feature(env, layout, candidate)
        except (KeyError, IndexError, ValueError, TypeError):
            return
        candidate.update(id=ident, features=features)
        seen.add(ident)
        pool.append(candidate)

    # A small number of historical teachers enter the same simulation budget.
    if size >= 2:
        old = sorted(
            (
                (i, x)
                for i, x in store.legacy(base)
                if not x.get('rejected') and x.get('actions') and x.get('valid') is not False
            ),
            key=lambda z: (z[1]['stars'], z[1]['destruction'], -z[1]['tick']),
            reverse=True,
        )
        for i, row in old:
            offer(dict(kind='script', operator='historical_seed', actions=row['actions'], parent=i))
            if len(pool) >= max(2, size // 8):
                break
    for attempt in range(size * 15):
        if len(pool) >= size:
            break
        style = rng.choice(('itzu', 'selinho'))
        params = multi3.candidates(
            style, len(layout.openings), SimpleNamespace(seed=rng.randrange(2**30), batch=1), 0, []
        )[0][1]
        # candidates(batch=1) always chooses opening zero; cover all lines.
        params['opening'] = rng.randrange(len(layout.openings))
        mode = attempt % 4
        if mode == 1:
            concept = rng.choice(strategic_search.CONCEPTS)
            try:
                plan = strategic_search.geometry(layout, concept, rng.randrange(96))
            except (ValueError, IndexError):
                continue
            params.update(rng.choice(({},) + attack_search.FORMATIONS))
            params.update(opening=0, entry_slot=plan['entry_slot'])
            offer(dict(kind='macro', operator='concept:' + concept, params=params, plan=plan))
        elif mode == 2 and macros:
            try:
                params = next(
                    attack_search.refine_candidates(macros, 1, rng, len(layout.openings), layout.edges, set())
                )
            except (ValueError, RuntimeError, StopIteration, KeyError, TypeError):
                continue
            offer(dict(kind='macro', operator='genome_mutation', params=params))
        elif mode == 3 and parents:
            parent = rng.choice(parents)
            # Existing phase operator; target requires measured remaining buildings.
            operator = rng.choice(
                ('position', 'timing', 'target') if 'remaining' in parent[4] else ('position', 'timing')
            )
            change = phase_search.mutate(
                env, parent[4], rng, rng.choice(phase_search.PHASES), operator, rng.choice((1, 2))
            )
            if change:
                actions, edit = change
                offer(
                    dict(
                        kind='script',
                        operator='phase:' + operator,
                        actions=actions,
                        parent=parent[0],
                        mutation=edit,
                        parent_score=list(rank(parent[4])[:2]),
                    )
                )
        else:
            params.update(rng.choice(({},) + attack_search.FORMATIONS))
            offer(dict(kind='macro', operator='fresh', params=params))
    return pool


def execute(env, layout, candidate, seed):
    start = monotonic()
    if candidate['kind'] == 'script':
        trace = {}
        frames = []

        def observe(active, action):
            state = active.battle.state
            if not frames or action is None or active.battle.tick - frames[-1]['tick'] >= 313:
                frames.append(
                    dict(
                        tick=active.battle.tick,
                        stars=state['stars'],
                        destruction=state['destruction'],
                        own_units=sum(x.get('team') == 0 for x in state.get('actors', [])),
                        enemy_units=sum(x.get('team') == 1 for x in state.get('actors', [])),
                    )
                )

        row = replay_search.execute(env, candidate['actions'], trace=trace, observer=observe)
        row.update(execution_trace=trace, frames=frames)
    elif candidate.get('plan'):
        row = strategic_search.single_rollout(env, layout, candidate['params'], candidate['plan'], seed)
    else:
        row = strength.fight(env, layout, seed, candidate['params'])
    row = dict(row)
    row['valid'] = bool(row.get('valid', not row.get('rejected')) and not row.get('rejected'))
    row['privileged'] = True
    row['elapsed_wall_s'] = monotonic() - start
    return row


def batch(store, native, base, cycle, args, deadline):
    env, layout, setup = setup_for(native, base)
    store.setup(setup, base, env.setup)
    plan, done = store.batch(cycle, base)
    if done:
        return plan['report']
    if plan is None:
        seed = args.seed + cycle * 100003 + int(base[-2:]) * 1009
        pool = generate(store, base, env, layout, setup, args.pool, seed)
        weights = fit_ranker(store.ranker_inputs())
        arms = choose_arms(pool, args.budget, weights, seed)
        prior = max((rank(row)[:2] for *_, row in store.experiences(base, setup)), default=(-1, 0))
        plan = dict(setup=setup, pool=pool, arms=arms, seed=seed, prior_best=list(prior))
        store.save_batch(cycle, base, plan)
    if plan['setup'] != setup:
        raise ValueError('Setup changed on resume')
    arms = plan['arms']
    pool = plan['pool']
    indices = list(dict.fromkeys(arms['control'] + arms['learned']))
    for index in indices:
        candidate = pool[index]
        if store.get(candidate['id']) is not None:
            continue
        if monotonic() >= deadline:
            return None
        row = execute(env, layout, candidate, plan['seed'] + index)
        store.add(candidate['id'], base, setup, candidate, row)
        print(base, cycle, candidate['operator'], row.get('stars'), row.get('destruction'), row['valid'], flush=True)
    rows = {index: store.get(pool[index]['id']) for index in indices}
    report = {k: record_score([rows[index] for index in arms[k]]) for k in ('control', 'learned')}
    operators = {}
    for operator in sorted({pool[index]['operator'] for index in indices}):
        group = [rows[index] for index in indices if pool[index]['operator'] == operator]
        operators[operator] = dict(
            record_score(group), archive_improvements=sum(rank(row)[:2] > tuple(plan['prior_best']) for row in group)
        )
    failures = Counter(
        flag
        for row in rows.values()
        if row.get('valid') and row.get('stars', 0) < 3
        for flag in row.get('diagnostic', {}).get('flags', [])
    )
    report.update(
        prior_best=plan['prior_best'],
        failure_flags=dict(failures),
        unique_executed=len(
            {
                digest(phase_search.effective(row['actions'], env.cards))
                for row in rows.values()
                if row.get('valid') and row.get('actions')
            }
        ),
        phase_improvements=sum(
            bool(pool[index].get('parent_score')) and rank(rows[index])[:2] > tuple(pool[index]['parent_score'])
            for index in indices
        ),
        ranker_ready=arms['ranker_ready'],
        common_exploration=len(arms['exploration']),
        physical_simulations=len(indices),
        overlap=len(set(arms['control']) & set(arms['learned'])),
        simulator_s=sum(row['elapsed_wall_s'] for row in rows.values()),
        operators=operators,
    )
    plan['report'] = report
    store.save_batch(cycle, base, plan, done=True)
    return report


def atomic_torch(path, content):
    tmp = path.with_suffix('.partial')
    torch.save(content, tmp)
    os.replace(tmp, path)


def teacher_candidates(records, cards, limit):
    """Best outcome first, diverse deployment families next, unique effective scripts."""
    rows = sorted(
        (x for x in records if x[4].get('valid') and x[4].get('actions')), key=lambda x: rank(x[4]), reverse=True
    )
    if not rows:
        return []
    best = rows[0][4]
    seen = set()
    families = set()
    diverse = []
    similar = []
    for item in rows:
        row = item[4]
        if row['stars'] != best['stars'] or row['destruction'] < best['destruction'] - 8:
            continue
        commands = phase_search.effective(row['actions'], cards)
        if commands in seen:
            continue
        seen.add(commands)
        # Compare actual first deployments of important groups, not parameters.
        family = []
        for name in ('Archer Queen', 'Dragon Duke', 'Balloon Squad'):
            cell = next((cell for _, card, cell in commands if cards[card]['name'] == name), None)
            family.append(None if cell is None else (cell % 50 // 10, cell // 50 // 10))
        family = tuple(family)
        if family in families:
            similar.append(item)
        else:
            diverse.append(item)
            families.add(family)
    return (diverse + similar)[:limit]


def train_policy(store, native, args, cycle, deadline):
    checkpoint = args.out / f'policy_bc_{cycle:05}.pt'
    if checkpoint.exists():
        return torch.load(checkpoint, map_location='cpu', weights_only=True)
    previous = args.out / f'policy_{cycle - 1:05}.pt'
    if not previous.exists():
        previous = args.out / 'policy_initial.pt'
    groups = {}
    for item in store.experiences():
        if item[4].get('valid') and item[4].get('actions'):
            groups.setdefault(item[1], []).append(item)
    episodes = {}
    teacher_ids = []
    model = None
    sample_count = 0
    wait_count = 0
    torch.manual_seed(args.seed + cycle)
    names = sorted(groups)
    selfplay = (
        set((names[cycle % len(names) :] + names[: cycle % len(names)])[:3])
        if names and not getattr(args, 'ppo_games', 0)
        else set()
    )
    for base in names:
        if monotonic() >= deadline:
            return None
        env, _, actual_setup = setup_for(native, base)
        public = multi3.LaloEnv(native, lookahead.public_setup(native, base, training=True))
        public.full_horizon = True
        if model is None:
            model = policy.new_model(public.cards)
            if previous.exists():
                model.load_state_dict(torch.load(previous, map_location='cpu', weights_only=True)['weights'])
        view = policy.View(None, public)
        eligible = [x for x in groups[base] if x[2] == actual_setup]
        chosen = teacher_candidates(eligible, env.cards, args.teachers)
        for ident, _, setup, candidate, row in chosen:
            if monotonic() >= deadline:
                return None
            lesson = store.lesson(ident)
            if lesson is None:
                frames = policy.replay_lesson(env, public, row, args.seed)
                if frames:
                    lesson = store.lesson(ident, dict(static=policy.static_input(public), decisions=frames))
            if lesson:
                if lesson['static'] != policy.static_input(public):
                    raise ValueError('Cached public teacher setup mismatch')
                frames = lesson['decisions']
                if not frames:
                    continue
                episodes.setdefault(base, []).append((view, frames))
                teacher_ids.append(ident)
                sample_count += len(frames)
                wait_count += sum(public.cards[r['card']]['kind'] == 'wait' for r in frames)
        if previous.exists() and base in selfplay and monotonic() < deadline:
            candidate = dict(kind='policy', operator='public_policy', cycle=cycle)
            rollout_id = digest([base, actual_setup, 'policy-v2', args.seed, cycle])
            if store.get(rollout_id) is None:
                generated = policy.rollout(env, public, model, args.seed + cycle, temperature=0.7)
                generated['privileged'] = True
                store.add(rollout_id, base, actual_setup, candidate, generated)
    if model is None or not sample_count:
        raise ValueError('No replay-confirmed public training samples available')
    if monotonic() >= deadline:
        return None
    loss = policy.train(model, [], args.seed + cycle, steps=args.policy_steps, episodes=episodes)
    state = dict(
        weights=model.state_dict(),
        settings=model.settings,
        cycle=cycle,
        teacher_ids=teacher_ids,
        samples=sample_count,
        teacher_bases=len(episodes),
        wait_fraction=wait_count / sample_count,
        loss=loss,
    )
    atomic_torch(checkpoint, state)
    return state


def reinforce_policy(store, native, args, cycle, imitation, deadline):
    checkpoint = args.out / f'policy_{cycle:05}.pt'
    if checkpoint.exists():
        return torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = policy.LaloNet(**imitation['settings'])
    model.load_state_dict(imitation['weights'])
    if args.ppo_games == 0:
        atomic_torch(checkpoint, imitation)
        return imitation
    critic = ppo.critic_head()
    prev = args.out / f'policy_{cycle - 1:05}.pt'
    if not prev.exists():
        prev = args.out / 'policy_initial.pt'
    if prev.exists():
        previous = torch.load(prev, map_location='cpu', weights_only=True)
        if 'critic' in previous:
            critic.load_state_dict(previous['critic'])
    names = list(lookahead.TRAINING_BASES)
    episodes = []
    games = []
    for i in range(args.ppo_games):
        if monotonic() >= deadline:
            return None
        base = names[((cycle - 1) * args.ppo_games + i) % len(names)]
        env, _, setup = setup_for(native, base)
        public = multi3.LaloEnv(native, lookahead.public_setup(native, base, training=True))
        public.full_horizon = True
        seed = args.seed + cycle * 100003 + i * 101
        ident = digest([base, setup, 'ppo-v3', args.seed, cycle, i])
        trajectory = store.policy_rollout(ident)
        if trajectory is None:
            game, trajectory = ppo.collect(env, public, model, critic, seed)
            store.policy_rollout(
                ident, base, setup, dict(kind='policy', operator='ppo', cycle=cycle, seed=seed), game, trajectory
            )
        else:
            game = store.get(ident)
        if trajectory['static'] != policy.static_input(public):
            raise ValueError('PPO public setup mismatch')
        episodes.append((policy.View(None, public), trajectory))
        games.append(game)
    if monotonic() >= deadline:
        return None
    stats = ppo.update(model, critic, episodes, args.seed + cycle, steps=args.ppo_steps)
    stats.update(
        games=len(games),
        valid=sum(bool(g['valid']) for g in games),
        mean_damage=mean(rank(g)[1] for g in games),
        mean_stars=mean(max(0, rank(g)[0]) for g in games),
        mean_reward=mean(trajectory['reward'] for _, trajectory in episodes),
    )
    state = dict(imitation, weights=model.state_dict(), critic=critic.state_dict(), ppo=stats)
    atomic_torch(checkpoint, state)
    return state


def policy_champion(store):
    """Select for deployment only, not for teacher labels; retain earlier best."""
    reports = store.reports()
    if not reports:
        return None
    options = [
        (r['cycle'], mode, r['metrics'][mode])
        for r in reports
        for mode in ('standalone', 'imitation_only')
        if mode in r['metrics']
    ]
    return max(options, key=lambda option: quality(option[2]))


def inherit_policy(source, out):
    reports = json.loads((source / 'report.json').read_text())
    if not reports:
        raise ValueError('Source has no completed policy rounds')
    winner = max(reports, key=lambda report: quality(report['metrics']['standalone']))
    info = dict(cycle=winner['cycle'], metrics=winner['metrics']['standalone'])
    checkpoint = source / f"policy_{winner['cycle']:05}.pt"
    if (source / 'best_policy.json').is_file() and (source / 'policy_best.pt').is_file():
        info = json.loads((source / 'best_policy.json').read_text())
        checkpoint = source / 'policy_best.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    atomic_torch(out / 'policy_initial.pt', state)
    return info


def validate(store, native, args, cycle, state, deadline, imitation=None):
    model = policy.LaloNet(**state['settings'])
    model.load_state_dict(state['weights'])
    model.eval()
    result = {}
    strategic_weights = strategy.fit(store, fit_ranker) if getattr(args, 'strategy_budget', 0) else None
    baseline = None
    if imitation is not None and state.get('ppo'):
        baseline = policy.LaloNet(**imitation['settings'])
        baseline.load_state_dict(imitation['weights'])
        baseline.eval()
    for base in lookahead.VALIDATION_BASES:
        env, layout, setup = setup_for(native, base)
        public = multi3.LaloEnv(native, lookahead.public_setup(native, base, validation=True))
        public.full_horizon = True
        modes = {}
        seed = 400001 + int(base[-2:]) * 100
        for mode in ('standalone', 'public_budgeted', 'offline_oracle') + (
            ('imitation_only',) if baseline is not None else ()
        ):
            old = store.evaluation(cycle, base, mode)
            if old is not None:
                modes[mode] = old
                continue
            if monotonic() >= deadline:
                return None
            if mode in ('standalone', 'imitation_only'):
                row = policy.rollout(env, public, model if mode == 'standalone' else baseline, seed)
                value = dict(row, simulations=1)
            elif mode == 'public_budgeted':
                # Choose ONLY on the reconstructed public hypothesis. Actual
                # layout never participates in candidate selection.
                candidates = []
                for i in range(args.search_budget):
                    if monotonic() >= deadline:
                        return None
                    slot = f'hypothesis:{i}'
                    found = store.evaluation(cycle, base, slot)
                    if found is None:
                        found = store.evaluation(
                            cycle, base, slot, policy.rollout(public, public, model, seed + i, temperature=0.7)
                        )
                    candidates.append(found)
                chosen = max(candidates, key=rank)
                actual = (
                    replay_search.execute(env, chosen['actions'])
                    if chosen['valid']
                    else dict(valid=False, stars=0, destruction=0)
                )
                value = dict(
                    actual,
                    simulations=args.search_budget + int(chosen['valid']),
                    hypothesis_score=list(rank(chosen)[:2]),
                )
            else:
                # Fixed, larger privileged portfolio: no validation experience
                # feeds the ranker or teacher archive. Not a real-game policy.
                rng = random.Random(seed)
                rows = []
                concepts = strategy.concept_schedule(seed)
                for i in range(args.offline_budget):
                    if monotonic() >= deadline:
                        return None
                    concept, style = next(concepts) if i % 3 == 1 else (None, ('itzu', 'selinho')[i % 2])
                    params = multi3.candidates(
                        style, len(layout.openings), SimpleNamespace(seed=rng.randrange(2**30), batch=1), 0, []
                    )[0][1]
                    params['opening'] = rng.randrange(len(layout.openings))
                    params.update(rng.choice(({},) + attack_search.FORMATIONS))
                    candidate = dict(kind='macro', params=params)
                    if concept is not None:
                        plan = strategic_search.geometry(layout, concept, i)
                        candidate.update(plan=plan)
                    elif i % 3 == 2:
                        best = max(rows, key=rank)
                        if best.get('valid') and best.get('actions'):
                            change = phase_search.mutate(
                                env, best, rng, rng.choice(phase_search.PHASES), rng.choice(('timing', 'position')), 1
                            )
                            if change:
                                candidate = dict(kind='script', actions=change[0])
                    slot = f'oracle:{i}'
                    cached = store.evaluation(0, base, slot)
                    if cached is None:
                        cached = store.evaluation(0, base, slot, execute(env, layout, candidate, seed + i))
                    rows.append(cached)
                value = dict(max(rows, key=rank), simulations=len(rows), fixed_reference=True)
            modes[mode] = store.evaluation(cycle, base, mode, value)
        if getattr(args, 'strategy_budget', 0):
            strategic = strategy.validate_base(
                store, env, public, base, setup, cycle, args, deadline, feature, strategic_weights, rank
            )
            if strategic is None:
                return None
            modes.update(strategic)
        result[base] = {
            mode: dict(
                score=[max(0, rank(row)[0]), rank(row)[1]],
                valid=row['valid'],
                simulations=row['simulations'],
                action_counts=dict(Counter(env.cards[card]['name'] for card, _ in row.get('actions', []))),
                reason=row.get('reason'),
                **{k: row[k] for k in ('candidate', 'operator', 'style') if k in row},
            )
            for mode, row in modes.items()
        }
    return result


def compact_report(reports):
    if not reports:
        return {}
    latest = reports[-1]
    paired = [r for r in reports if 'imitation_only' in r['metrics']]
    ranker = {}
    for arm in ('control', 'learned'):
        stats = [r['ranker_comparison'][arm] for r in reports if r['ranker_comparison'][arm]['games']]
        count = sum(x['games'] for x in stats)
        ranker[arm] = dict(
            games=count,
            triples=sum(x['triples'] for x in stats),
            mean_damage=sum(x['games'] * x['mean_damage'] for x in stats) / count if count else None,
        )
    result = dict(
        rounds=len(reports),
        latest=latest['metrics'],
        best_training=latest['best_training'],
        training_triple_bases=sum(v[0] == 3 for v in latest['best_training'].values()),
        ranker=ranker,
        recent=[dict(cycle=r['cycle'], metrics=r['metrics']) for r in reports[-8:]],
    )
    strategic = [r for r in reports if 'strategy_search' in r['metrics']]
    if strategic:
        keys = ('strategy_standalone', 'strategy_search_control', 'strategy_search')
        keys += tuple(
            k
            for k in ('strategy_random_standalone', 'strategy_mixed_control')
            if all(k in r['metrics'] for r in strategic)
        )
        result['strategic_comparison'] = {
            k: dict(
                mean_damage=mean(r['metrics'][k]['mean_damage'] for r in strategic),
                mean_stars=mean(r['metrics'][k]['mean_stars'] for r in strategic),
                triples=sum(r['metrics'][k]['triples'] for r in strategic),
            )
            for k in keys
        }
        pairs = [(r['metrics']['strategy_search'], r['metrics']['strategy_search_control']) for r in strategic]
        result['strategic_comparison']['paired_search'] = dict(
            rounds=len(pairs),
            wins=sum(quality(a) > quality(b) for a, b in pairs),
            losses=sum(quality(a) < quality(b) for a, b in pairs),
            ties=sum(quality(a) == quality(b) for a, b in pairs),
        )
    if paired:
        # Comparison of equal evaluation conditions, not equal training cost.
        pairs = [(r['metrics']['standalone'], r['metrics']['imitation_only']) for r in paired]
        result['ppo_comparison'] = dict(
            rounds=len(pairs),
            mean_damage_before=mean(b['mean_damage'] for _, b in pairs),
            mean_damage_after=mean(a['mean_damage'] for a, _ in pairs),
            mean_stars_before=mean(b['mean_stars'] for _, b in pairs),
            mean_stars_after=mean(a['mean_stars'] for a, _ in pairs),
            wins=sum(quality(a) > quality(b) for a, b in pairs),
            losses=sum(quality(a) < quality(b) for a, b in pairs),
            ties=sum(quality(a) == quality(b) for a, b in pairs),
            training_games=sum(r['policy']['ppo']['games'] for r in paired),
        )
    return result


def write_atomically(path, value, **options):
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(value, **options))
    os.replace(partial, path)


def quality(metrics):
    return metrics['mean_stars'], metrics['mean_damage']


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--history', type=Path, default=Path('results/training/strength'))
    parser.add_argument('--minutes', type=float, default=60)
    parser.add_argument('--budget', type=int, default=6)
    parser.add_argument('--pool', type=int, default=18)
    parser.add_argument('--search-budget', type=int, default=2)
    parser.add_argument('--offline-budget', type=int, default=16)
    parser.add_argument('--teachers', type=int, default=3, help='Maximum distinct teachers per training base')
    parser.add_argument(
        '--strategy-budget', type=int, default=4, help='Public-reactive strategy training games per base; zero disables'
    )
    parser.add_argument(
        '--ppo-games', type=int, default=0, help='On-policy training rollouts per round; zero disables PPO'
    )
    parser.add_argument('--ppo-steps', type=int, default=32)
    parser.add_argument('--policy-steps', type=int, default=96)
    parser.add_argument('--seed', type=int, default=2401)
    parser.add_argument(
        '--from-run', type=Path, help='Inherit training archive and best standalone checkpoint from a completed run'
    )
    parser.add_argument(
        '--patience', type=int, default=8, help='Stop after this many complete rounds without new records'
    )
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if (
        args.minutes <= 0
        or not 0 <= args.strategy_budget <= args.pool
        or args.ppo_games < 0
        or args.ppo_steps < 1
        or min(args.budget, args.search_budget, args.teachers, args.policy_steps, args.patience) < 1
        or args.pool < args.budget * 2
        or args.search_budget > args.pool
        or args.offline_budget <= args.search_budget
    ):
        parser.error('Invalid budgets')
    if args.resume and not (args.out / 'experience.sqlite').is_file():
        parser.error('No checkpoint to resume')
    if args.from_run and args.from_run.resolve() == args.out.resolve():
        parser.error('Source and destination must differ')
    args.engine = revision(ENGINE_DIR)
    args.project = revision(multi3.REPO)
    if not args.engine or not args.project:
        parser.error('Require known engine and project revisions')
    return args


def run_config(args):
    """Settings that must be identical when a run is resumed."""
    return dict(
        schema=SCHEMA,
        concept_schedule=2,
        engine=args.engine,
        project=args.project,
        seed=args.seed,
        budget=args.budget,
        pool=args.pool,
        search_budget=args.search_budget,
        offline_budget=args.offline_budget,
        teachers=args.teachers,
        policy_steps=args.policy_steps,
        patience=args.patience,
        ppo_games=args.ppo_games,
        ppo_steps=args.ppo_steps,
        strategy_budget=args.strategy_budget,
        bases={name: [f'Base{number:02}' for number in numbers] for name, numbers in GROUPS.items()},
        source=str(args.from_run.resolve()) if args.from_run else None,
    )


def import_previous_data(store, args, config):
    if args.from_run:
        print('Inherited', store.inherit_training(args.from_run / 'experience.sqlite', config), flush=True)
        if not (args.out / 'policy_initial.pt').exists() or not (args.out / 'initial_policy.json').exists():
            info = inherit_policy(args.from_run, args.out)
            (args.out / 'initial_policy.json').write_text(json.dumps(info, indent=2))
            print('Initial policy', info, flush=True)
    elif not store.reports():
        print('History import', store.import_history(args.history, args.engine), flush=True)


def check_archived_setups(archives, native):
    """Archived results are only comparable if the engine still builds the same battle for each base."""
    for base in lookahead.TRAINING_BASES:
        archived = {path: experience_setups(path, base) for path in archives}
        if not any(archived.values()):
            continue
        _, _, current = setup_for(native, base)
        for path, setups in archived.items():
            if setups - {current}:
                raise PreflightError(
                    f'{path}: the battle setup of {base} has changed. Restore the base, army and defense files '
                    'of that run or start a new run without this archive'
                )


def train_bases(train_base):
    """Report per training base, or None when the time budget ended before the last base."""
    reports = {}
    for base in lookahead.TRAINING_BASES:
        report = train_base(base)
        if report is None:
            return None
        reports[base] = report
    return reports


def validation_metrics(validation):
    return {
        mode: dict(
            mean_stars=mean(modes[mode]['score'][0] for modes in validation.values()),
            mean_damage=mean(modes[mode]['score'][1] for modes in validation.values()),
            triples=sum(modes[mode]['score'] == [3, 100] for modes in validation.values()),
        )
        for mode in next(iter(validation.values()))
    }


def compare_ranker(training):
    ready = [report for report in training.values() if report['ranker_ready']]
    return {
        arm: dict(
            games=sum(report[arm]['games'] for report in ready),
            triples=sum(report[arm]['triples'] for report in ready),
            mean_damage=mean(report[arm]['mean_damage'] for report in ready) if ready else None,
            mean_stars=mean(report[arm]['mean_stars'] for report in ready) if ready else None,
        )
        for arm in ('control', 'learned')
    }


def is_improvement(previous, best_training, metrics):
    """A new training record on any base, or a new validation record of any deployable mode."""
    if not previous:
        return True
    for base, score in best_training.items():
        if tuple(score) > max(tuple(report['best_training'].get(base, [-1, 0])) for report in previous):
            return True
    return any(
        quality(metrics[mode]) > max(quality(report['metrics'][mode]) for report in previous)
        for mode in metrics
        if mode != 'offline_oracle'
    )


def run_round(store, native, args, cycle, deadline):
    """One complete round, or None when the time budget ended. Finished parts are reused on resume."""
    training = train_bases(lambda base: batch(store, native, base, cycle, args, deadline))
    if training is None:
        return None
    strategic_training = {}
    if args.strategy_budget:
        strategic_training = train_bases(
            lambda base: strategy.train_base(
                store, native, base, cycle, args, deadline, setup_for, feature, fit_ranker, record_score
            )
        )
        if strategic_training is None:
            return None
    imitation = train_policy(store, native, args, cycle, deadline)
    if imitation is None:
        return None
    state = reinforce_policy(store, native, args, cycle, imitation, deadline)
    if state is None:
        return None
    validation = validate(store, native, args, cycle, state, deadline, imitation)
    if validation is None:
        return None
    metrics = validation_metrics(validation)
    best_training = {}
    for _, base, _, _, row in store.experiences():
        best_training[base] = max(best_training.get(base, (-1, 0)), rank(row)[:2])
    previous = store.reports()
    improved = is_improvement(previous, best_training, metrics)
    failure_flags = Counter()
    for report in training.values():
        failure_flags.update(report['failure_flags'])
    return dict(
        cycle=cycle,
        training=training,
        strategic_training=strategic_training,
        validation=validation,
        metrics=metrics,
        best_training={base: list(score) for base, score in best_training.items()},
        ranker_comparison=compare_ranker(training),
        observed_failure_flags=dict(failure_flags.most_common()),
        policy=dict(
            samples=state['samples'],
            loss=state['loss'],
            teachers=state['teacher_ids'],
            teacher_bases=state['teacher_bases'],
            wait_fraction=state['wait_fraction'],
            ppo=state.get('ppo'),
        ),
        stagnation_rounds=0 if improved else previous[-1]['stagnation_rounds'] + 1,
    )


def save_strategy_ranker(store, args, cycle):
    weights = strategy.fit(store, fit_ranker)
    if weights is not None:
        write_atomically(
            args.out / f'strategy_ranker_{cycle:05}.json',
            dict(cycle=cycle, weights=weights.tolist(), pool=args.pool, search_budget=args.search_budget),
        )


def save_best_strategy(store, args):
    winners = [
        (report['cycle'], mode, report['metrics'][mode])
        for report in store.reports()
        for mode in ('strategy_standalone', 'strategy_search')
    ]
    cycle, mode, metrics = max(winners, key=lambda winner: quality(winner[2]))
    ranker = args.out / f'strategy_ranker_{cycle:05}.json'
    if ranker.exists():
        value = dict(json.loads(ranker.read_text()), mode=mode, metrics=metrics)
        write_atomically(args.out / 'best_strategy.json', value, indent=2)


def save_best_policy(store, args):
    cycle, mode, metrics = policy_champion(store)
    initial = args.out / 'initial_policy.json'
    if initial.exists():
        inherited = json.loads(initial.read_text())['metrics']
        if quality(inherited) > quality(metrics):
            cycle, mode, metrics = 0, 'inherited', inherited
    if mode == 'inherited':
        checkpoint = 'policy_initial.pt'
    elif mode == 'imitation_only':
        checkpoint = f'policy_bc_{cycle:05}.pt'
    else:
        checkpoint = f'policy_{cycle:05}.pt'
    atomic_torch(args.out / 'policy_best.pt', torch.load(args.out / checkpoint, map_location='cpu', weights_only=True))
    write_atomically(args.out / 'best_policy.json', dict(cycle=cycle, mode=mode, metrics=metrics), indent=2)


def save_progress(store, args):
    counts = dict(
        experiences=store.db.execute('SELECT COUNT(*) FROM experience').fetchone()[0],
        historical=store.db.execute('SELECT COUNT(*) FROM legacy').fetchone()[0],
        completed_rounds=len(store.reports()),
        completed_batches=store.db.execute('SELECT COUNT(*) FROM batches WHERE done=1').fetchone()[0],
    )
    write_atomically(args.out / 'progress.json', counts, indent=2)
    return counts


def print_round(report):
    summary = {name: report[name] for name in ('metrics', 'ranker_comparison', 'stagnation_rounds')}
    summary['policy'] = {name: value for name, value in report['policy'].items() if name != 'teachers'}
    print('ROUND', report['cycle'], json.dumps(summary), flush=True)


def train(args, config, dataset, native, deadline):
    args.out.mkdir(parents=True, exist_ok=args.resume)
    store = Store(args.out / 'experience.sqlite', config, dataset)
    try:
        import_previous_data(store, args, config)
        torch.set_num_threads(1)
        while monotonic() < deadline:
            cycle = len(store.reports()) + 1
            report = run_round(store, native, args, cycle, deadline)
            if report is None:
                break
            if args.strategy_budget:
                save_strategy_ranker(store, args, cycle)
            store.report(cycle, report)
            if args.strategy_budget:
                save_best_strategy(store, args)
            save_best_policy(store, args)
            write_atomically(args.out / 'report.json', store.reports(), indent=2)
            write_atomically(args.out / 'summary.json', compact_report(store.reports()), indent=2)
            print_round(report)
            if report['stagnation_rounds'] >= args.patience:
                print(
                    f"Stagnation: {report['stagnation_rounds']} completed rounds without training archive "
                    'or validation improvement; stop.',
                    flush=True,
                )
                break
    finally:
        counts = save_progress(store, args)
        store.close()
        print('PROGRESS', json.dumps(counts), flush=True)


def main():
    args = parse_arguments()
    deadline = monotonic() + args.minutes * 60
    config = run_config(args)
    try:
        dataset, archives = check_run(args, config)
        with multi3.Engine(1) as native:
            check_archived_setups(archives, native)
            train(args, config, dataset, native, deadline)
    except PreflightError as error:
        raise SystemExit(f'Preflight failed, nothing was changed. {error}') from error
    print('Checkpoint saved; resume with same parameters and --resume (new time budget).', flush=True)


if __name__ == '__main__':
    main()
