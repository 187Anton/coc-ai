"""Public-only high-level strategy selection using the existing reactive controller.

The model selects whole attack concepts, not hidden states or individual clicks.
Training rewards come from actual outcomes; validation is never a training label.
"""

from copy import copy
import random
import math
from time import monotonic
from types import SimpleNamespace
import numpy as np

import multi3
import attack_search
import strategic_search
import lookahead
from lalo_tactics import Layout
from observe_plans import reactive
from engine_probe import digest
from base_map import center


def public_env(native, base, training):
    env = multi3.LaloEnv(native, lookahead.public_setup(native, base, training=training, validation=not training))
    env.full_horizon = True
    return env, Layout(env)


def relative_features(layout, candidate):
    """Interactions between a proposed opening and this visible village.

    Static building counts alone are identical for every candidate on one
    base; these route-relative distances make base-dependent ranking possible.
    """
    plan = candidate.get('plan') or layout.openings[candidate['params']['opening']]
    defenses = [b for b in layout.base.buildings if layout.defense(b)]
    hall = next((center(b) for b in layout.base.buildings if b['name'] == 'Town Hall'), layout.base.center)
    out = []
    for name in ('duke', 'queen', 'quake'):
        point = plan[name]
        distances = [math.dist(point, center(b)) for b in defenses]
        out.extend(
            [
                math.dist(point, hall) / 50,
                min(distances, default=50) / 50,
                sum(d <= 5 for d in distances) / 10,
                sum(d <= 10 for d in distances) / 20,
                sum(d <= 10 and b['name'] == 'Air Defense' for b, d in zip(defenses, distances)) / 4,
            ]
        )
    out.extend(
        [
            math.dist(plan['duke'], plan['queen']) / 50,
            math.dist(plan['queen'], plan.get('queen_aim', plan['quake'])) / 50,
        ]
    )
    return out


def concept_schedule(seed):
    """Keep 6 different objectives per 18 plans, swap styles in the next block."""
    rng = random.Random(f"concepts:{seed}")
    while True:
        concepts = list(strategic_search.CONCEPTS)
        rng.shuffle(concepts)
        for offset in (0, 1):
            for index, concept in enumerate(concepts):
                yield concept, ('itzu', 'selinho')[(index + offset) % 2]


def candidates(public, layout, base, setup, seed, count, feature, known=()):
    rng = random.Random(seed)
    seen = set(known)
    pool = []
    schedule = concept_schedule(seed)
    for i in range(count * 16):
        # Two generic plans and one explicit objective. Avoid coupling the
        # concept to the same style for every layout and training round.
        slot = len(pool) % 3
        concept, style = next(schedule) if slot == 1 else (None, 'itzu' if slot == 0 else 'selinho')
        params = multi3.candidates(
            style, len(layout.openings), SimpleNamespace(seed=rng.randrange(2**30), batch=1), 0, []
        )[0][1]
        params['opening'] = rng.randrange(len(layout.openings))
        params.update(rng.choice(({},) + attack_search.FORMATIONS))
        candidate = dict(kind='macro', operator='fresh', params=params)
        if concept is not None:
            try:
                plan = strategic_search.geometry(layout, concept, rng.randrange(96))
            except (ValueError, IndexError):
                continue
            params.update(opening=0, entry_slot=plan['entry_slot'])
            candidate.update(operator='concept:' + concept, plan=plan)
        ident = 'public-' + digest([base, setup, attack_search.key(params), candidate.get('plan')])
        if ident in seen:
            continue
        seen.add(ident)
        features = feature(public, layout, candidate) + relative_features(layout, candidate)
        # Keep distinct label domain: full-information offline results are not
        # labels for a public-reactive policy.
        candidate.update(id=ident, kind='public_macro', public_features=features)
        pool.append(candidate)
        if len(pool) == count:
            return pool
    raise RuntimeError('Strategic candidate pool exhausted')


def order(pool, weights, seed):
    indices = list(range(len(pool)))
    random.Random(seed).shuffle(indices)
    if weights is None:
        return indices
    return sorted(indices, key=lambda i: float(np.dot(pool[i]['public_features'], weights)), reverse=True)


def mixed_control(pool, shuffled, budget):
    """Keep the blind draw, but ensure both proposal families are represented."""
    chosen = shuffled[:budget]
    if len(chosen) >= 2:
        family = pool[chosen[0]]['operator'] == 'fresh'
        if all((pool[i]['operator'] == 'fresh') == family for i in chosen):
            for i in shuffled[budget:]:
                if (pool[i]['operator'] == 'fresh') != family:
                    chosen[-1] = i
                    break
    return chosen


def fit(store, fit_ranker):
    return fit_ranker(
        (ident, base, setup, dict(features=candidate['public_features']), row)
        for ident, base, setup, candidate, row in store.strategic_ranker_inputs()
    )


def play(actual, public, layout, candidate):
    local = copy(layout)
    if candidate.get('plan'):
        local.openings = [candidate['plan']]
    result = reactive(actual, public, local, candidate['params'], visible_combat=True)
    valid = not result['skipped'] and not result['rejected']
    return dict(result, actions=result['planned'] if valid else [], valid=valid, privileged=True)


def train_base(store, native, base, cycle, args, deadline, setup_for, feature, fit_ranker, record_score):
    actual, _, setup = setup_for(native, base)
    public, layout = public_env(native, base, True)
    key = 'strategy:' + base
    plan, done = store.batch(cycle, key)
    if done:
        return plan['report']
    if plan is None:
        known = {index for index, b, h, _, _ in store.strategic_ranker_inputs() if b == base and h == setup}
        seed = args.seed + cycle * 100003 + int(base[-2:]) * 1039
        pool = candidates(public, layout, base, setup, seed, args.pool, feature, known)
        weights = fit(store, fit_ranker)
        random_order = order(pool, None, seed)
        ranked = order(pool, weights, seed)
        # Fixed 50% independent exploration; exploit the remaining slots.
        explore = random_order[: max(1, args.strategy_budget // 2)]
        chosen = (explore + [index for index in ranked if index not in explore])[: args.strategy_budget]
        plan = dict(setup=setup, pool=pool, chosen=chosen, ranker_ready=weights is not None)
        store.save_batch(cycle, key, plan)
    if plan['setup'] != setup:
        raise ValueError('Strategic setup changed on resume')
    results = []
    for index in plan['chosen']:
        candidate = plan['pool'][index]
        row = store.get(candidate['id'])
        if row is None:
            if monotonic() >= deadline:
                return None
            row = play(actual, public, layout, candidate)
            store.add(candidate['id'], base, setup, candidate, row)
        results.append(row)
    report = dict(record_score(results), ranker_ready=plan['ranker_ready'])
    plan['report'] = report
    store.save_batch(cycle, key, plan, done=True)
    return report


def validate_base(store, actual, public, base, setup, cycle, args, deadline, feature, weights, rank):
    layout = Layout(public)
    seed = 600001 + int(base[-2:]) * 101
    # Fixed unseen pool for comparable repeated validation. Model is fitted
    # only on training rows. Never select by actual validation outcome.
    pool = candidates(public, layout, base, setup, seed, args.pool, feature)
    ranked = order(pool, weights, seed)
    random_order = order(pool, None, seed)
    result = {}
    for mode, indices, simulate in (
        ('strategy_standalone', ranked[:1], False),
        ('strategy_random_standalone', random_order[:1], False),
        ('strategy_search_control', random_order[: args.search_budget], True),
        ('strategy_mixed_control', mixed_control(pool, random_order, args.search_budget), True),
        ('strategy_search', ranked[: args.search_budget], True),
    ):
        old = store.evaluation(cycle, base, mode)
        if old is not None:
            result[mode] = old
            continue
        if monotonic() >= deadline:
            return None
        if simulate:
            predictions = []
            for i in indices:
                slot = 'strategy_hypothesis:' + pool[i]['id']
                pred = store.evaluation(0, base, slot)
                if pred is None:
                    if monotonic() >= deadline:
                        return None
                    pred = store.evaluation(0, base, slot, play(public, public, layout, pool[i]))
                predictions.append((i, pred))
            i, pred = max(predictions, key=lambda x: rank(x[1]))
        else:
            i = indices[0]
            pred = None
        if monotonic() >= deadline:
            return None
        slot = 'strategy_actual:' + pool[i]['id']
        # Cache only the fixed candidate's actual score; never expose it to
        # the selection procedure above, including on resume.
        actual_result = store.evaluation(0, base, slot)
        if actual_result is None:
            actual_result = store.evaluation(0, base, slot, play(actual, public, layout, pool[i]))
        value = dict(
            actual_result,
            simulations=(len(indices) if simulate else 0) + 1,
            candidate=pool[i]['id'],
            operator=pool[i]['operator'],
            style=pool[i]['params']['style'],
            hypothesis_score=list(rank(pred)[:2]) if pred else None,
            ranker_ready=weights is not None,
        )
        result[mode] = store.evaluation(cycle, base, mode, value)
    return result
