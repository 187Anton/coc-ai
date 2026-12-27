"""Privileged offline action-level refinement of verified training simulations.

Keep the original complete action list as an elite. Test local timing/position
edits against the native simulator, including edits guided by remaining buildings.
No public planning, training on held-out layouts, or changes to the game rules.
"""

import argparse
import json
import random
from pathlib import Path
from statistics import mean
from math import dist

import numpy as np

import multi3
import strength_probe as strength
from base_map import center
from engine_probe import revision, ENGINE_DIR
from lalo_env import MAP_SIZE, TROOP_KINDS, WAIT_TICKS, PLACE_TICKS
from lalo_tactics import EXTRA, Layout
from tactical import FREEZE_RADIUS, HASTE_RADIUS


def signature(actions):
    return tuple(tuple(map(int, a)) for a in actions)


def orders(actions, cards):
    """Action indices and actual start ticks, excluding waits."""
    tick = 0
    for i, (card, cell) in enumerate(actions):
        if cards[card]['kind'] != 'wait':
            yield i, tick, card, cell
            tick += PLACE_TICKS
        else:
            tick += cards[card]['source']


def retime(actions, cards, index, shift):
    """Move one command within adjacent waits; preserve all other command ticks.

    shift is in ticks, must be a nonzero multiple of the short-wait length.
    No command is moved across another command.
    """
    if shift == 0 or shift % WAIT_TICKS[0] or cards[actions[index][0]]['kind'] == 'wait':
        return None
    lo, hi = index, index + 1
    while lo > 0 and cards[actions[lo - 1][0]]['kind'] == 'wait':
        lo -= 1
    while hi < len(actions) and cards[actions[hi][0]]['kind'] == 'wait':
        hi += 1
    left = sum(cards[a[0]]['source'] for a in actions[lo:index]) + shift
    right = sum(cards[a[0]]['source'] for a in actions[index + 1 : hi]) - shift
    if min(left, right) < 0:
        return None

    def waits(duration):
        long, short = divmod(duration, WAIT_TICKS[1])
        return [(1, 0)] * long + [(0, 0)] * (short // WAIT_TICKS[0])

    return (*actions[:lo], *waits(left), actions[index], *waits(right), *actions[hi:])


def nearest_allowed(env, card, cell):
    """Closest permitted flat cell index for a (possibly fractional) cell coordinate.

    Cell coordinates are map coordinates minus 0.5, because the engine deploys at
    the centre of a cell. Use nearest_to_point for building centres and unit positions.
    """
    if env.cards[card]['kind'] not in TROOP_KINDS:
        x, y = (min(MAP_SIZE - 1, max(0, round(v))) for v in cell)
        return y * MAP_SIZE + x
    # The static placement mask is the same one used when executing commands.
    allowed = env.cell_mask(card).nonzero()[0]
    return int(
        min(allowed, key=lambda index: ((index % MAP_SIZE - cell[0]) ** 2 + (index // MAP_SIZE - cell[1]) ** 2, index))
    )


def nearest_to_point(env, card, point):
    """Closest permitted flat cell index for a position in map coordinates."""
    return nearest_allowed(env, card, (point[0] - 0.5, point[1] - 0.5))


def execute(env, actions, *, rewrite=None, trace=None, observer=None):
    """Full deterministic replay. Infeasible edited scripts cannot become elites."""
    env.reset()
    try:
        for index, (card, cell) in enumerate(actions):
            if env.done:
                break
            if rewrite is not None:
                cell = rewrite(index, card, cell)
            if not env.card_mask()[card] or not env.cell_mask(card)[cell]:
                return dict(valid=False, invalid_card=env.cards[card]['name'], invalid_tick=env.battle.tick)
            tick = env.battle.tick
            if observer is not None:
                observer(env, (card, cell))
            env.step((card, cell), observe=False)
            if trace is not None and env.cards[card]['kind'] != 'wait':
                trace.setdefault('native_rejections', []).extend(
                    dict(tick=tick, card=env.cards[card]['name'], command=cmd)
                    for cmd in env.battle.state.get('rejected', [])
                )
        while not env.done:
            if observer is not None:
                observer(env, (1, 0))
            env.step((1, 0), observe=False)
        if observer is not None:
            observer(env, None)
        state = env.battle.state
        remaining = [
            dict(
                id=b['id'],
                name=b['name'],
                position=center(b),
                hp=env._health(state, native),
                defense=b['name'] in EXTRA or bool(env.air_cover[i].any() or env.ground_cover[i].any()),
            )
            for i, (b, native) in enumerate(zip(env.buildings, env.native_ids))
            if env._health(state, native) > 0
        ]
        # Only actual executed actions, including any terminal waits.
        actual = list(env.actions)
        moves = [
            [tick, env.cards[c]['name'], cell % MAP_SIZE, cell // MAP_SIZE]
            for _, tick, c, cell in orders(actual, env.cards)
        ]
        return dict(
            valid=not env.rejected,
            stars=state['stars'],
            destruction=state['destruction'],
            tick=env.battle.tick,
            actions=actual,
            moves=moves,
            rejected=list(env.rejected),
            remaining=remaining,
            unused_cards=[
                i
                for i, c in enumerate(env.cards)
                if c['kind'] not in ('wait', 'hero_ability') and env.battle.orders.remaining[c['kind'], c['source']] > 0
            ],
        )
    finally:
        if trace is not None:
            trace['executed_actions'] = list(env.actions)
            trace['observed_score'] = {k: env.battle.state[k] for k in ('stars', 'destruction', 'tick')}
            trace['termination'] = dict(
                env_done=env.done, battle_finished=env.battle.finished(), configured_end_tick=env.battle.end_tick
            )
        env.close()


def disk_scores(points, radius):
    """Weighted coverage over legal spell-grid centers (geometric estimate)."""
    scores = np.zeros(MAP_SIZE * MAP_SIZE, dtype=float)
    grid = np.arange(scores.size)
    x, y = grid % MAP_SIZE + 0.5, grid // MAP_SIZE + 0.5
    for px, py, weight in points:
        scores += weight * ((x - px) ** 2 + (y - py) ** 2 <= radius**2)
    return scores


def spell_alternatives(scores, original, limit=4):
    """Only strictly better estimated coverage; retain separated alternatives."""
    preferred = sorted(
        range(len(scores)),
        key=lambda cell: (
            -scores[cell],
            (cell % MAP_SIZE - original % MAP_SIZE) ** 2 + (cell // MAP_SIZE - original // MAP_SIZE) ** 2,
            cell,
        ),
    )
    selected = []
    for cell in preferred:
        if scores[cell] <= scores[original] + 1e-9:
            break
        if all(dist((cell % MAP_SIZE, cell // MAP_SIZE), (old % MAP_SIZE, old // MAP_SIZE)) >= 2 for old in selected):
            selected.append(cell)
        if len(selected) >= limit:
            break
    return selected


def combat_spell_scores(env, layout, card):
    """Estimate cast coverage from the actual pre-command private replay state."""
    name = env.cards[card]['name']
    state = env.battle.state
    balloons = [
        (a['x'], a['y']) for a in state['actors'] if a['team'] == 0 and a['hp'] > 0 and a['data_id'] == strength.BALLOON
    ]
    if not balloons:
        return None
    if name == 'Haste':
        return disk_scores([(*p, 1.0) for p in balloons], HASTE_RADIUS)
    if name != 'Freeze':
        return None
    threats = []
    for b, native in zip(env.buildings, env.native_ids):
        threat = layout.base.air_threat(b)
        if not threat or env._health(state, native) <= 0:
            continue
        p = center(b)
        profile = layout.base.profiles.get(b['id'], {})
        exposed = sum(profile.get('min', 0) <= dist(p, pos) <= profile.get('range', 0) for pos in balloons)
        if exposed:
            threats.append((*p, threat * exposed / len(balloons)))
    return disk_scores(threats, FREEZE_RADIUS) if threats else None


def combat_rewrite(env, layout, actions, rng, trial):
    """Re-evaluate chosen casts against the live replay, not stale parent frames."""
    # Cycle single-cast and coordinated multi-cast experiments.
    mode = ('single', 'freeze', 'haste', 'both')[trial % 4]
    eligible = [
        i
        for i, _, c, _ in orders(actions, env.cards)
        if env.cards[c]['name'] in ('Freeze', 'Haste')
        and (mode in ('single', 'both') or env.cards[c]['name'].lower() == mode)
    ]
    if mode == 'single' and eligible:
        eligible = [rng.choice(eligible)]
    selected = set(eligible)
    changes = []

    def rewrite(index, card, cell):
        if index not in selected:
            return cell
        scores = combat_spell_scores(env, layout, card)
        if scores is None:
            return cell
        opts = spell_alternatives(scores, cell)
        if not opts:
            return cell
        target = opts[0] if trial % 2 == 0 else rng.choice(opts)
        changes.append(
            dict(
                index=index,
                tick=env.battle.tick,
                card=env.cards[card]['name'],
                from_cell=cell,
                to_cell=target,
                estimated_before=float(scores[cell]),
                estimated_after=float(scores[target]),
            )
        )
        return target

    return rewrite, changes, mode


def finish_rank(row):
    """Use measured partial damage as a tie-break only, never above stars/percent."""
    remaining = row['remaining']
    return (
        row['stars'],
        row['destruction'],
        -sum(b['hp'] for b in remaining if b['defense']),
        -sum(b['hp'] for b in remaining),
        -len(row['rejected']),
        -row['tick'],
    )


def finishing_proposals(env, parent):
    """Local coordinated edits for near-triples, guided by private residuals."""
    actions = signature(parent['actions'])
    commands = list(orders(actions, env.cards))
    balloons = [c for c in commands if env.cards[c[2]]['name'] == 'Balloon Squad']
    cleanup = [c for c in commands if env.cards[c[2]]['name'] in ('Minion', 'Archer')]
    freeze = [c for c in commands if env.cards[c[2]]['name'] == 'Freeze']
    remaining = sorted(parent['remaining'], key=lambda b: (not b['defense'], b['hp'], b['id']))
    defenses = [b for b in remaining if b['defense']]
    # Coordinate two different residual targets before exhausting variants of
    # one target. The original timing and troop budget are retained.
    if len(defenses) >= 2 and len(balloons) >= 2:
        for targets in ((defenses[0], defenses[1]), (defenses[1], defenses[0])):
            changed = list(actions)
            for (index, _, card, _), target in zip(balloons[-2:], targets):
                changed[index] = (card, nearest_to_point(env, card, target['position']))
            if tuple(changed) != actions:
                yield (
                    tuple(changed),
                    dict(
                        kind='finish_two_targets',
                        targets=[t['name'] for t in targets],
                        indices=[c[0] for c in balloons[-2:]],
                    ),
                )
    if defenses and cleanup and balloons:
        junk = next((b for b in remaining if not b['defense']), None)
        if junk:
            changed = list(actions)
            bi, _, bc, _ = balloons[-1]
            ci, _, cc, _ = cleanup[-1]
            changed[bi] = (bc, nearest_to_point(env, bc, defenses[0]['position']))
            changed[ci] = (cc, nearest_to_point(env, cc, junk['position']))
            if tuple(changed) != actions:
                yield (
                    tuple(changed),
                    dict(kind='finish_defense_cleanup', targets=[defenses[0]['name'], junk['name']], indices=[bi, ci]),
                )
    for target in remaining[:4]:
        x, y = target['position']
        pool = balloons[-4:] if target['defense'] else cleanup[-4:]
        if not pool:
            continue
        # If a card was never used, add it at a late decision boundary, not
        # after the native battle has finished. The simulator validates it.
        for card in parent.get('unused_cards', []):
            name = env.cards[card]['name']
            if (target['defense'] and name not in ('Balloon Squad', 'Freeze', 'Earthquake', 'Inferno Dragon')) or (
                not target['defense'] and name not in ('Minion', 'Archer')
            ):
                continue
            for index, _, _, _ in pool[-2:]:
                new = nearest_to_point(env, card, (x, y))
                yield (
                    (*actions[:index], (card, new), *actions[index:]),
                    dict(kind='finish_unused_card', card=name, target=target['name'], index=index),
                )
        # Try coordinated direct reinforcements before enumerating small offsets.
        if len(pool) >= 2:
            changed = list(actions)
            for index, _, card, _ in pool[-2:]:
                changed[index] = (card, nearest_to_point(env, card, (x, y)))
            if tuple(changed) != actions:
                yield tuple(changed), dict(kind='finish_pair', target=target['name'], indices=[c[0] for c in pool[-2:]])
        if target['defense']:
            for fi, _, fc, _ in reversed(freeze[-2:]):
                bi, _, bc, _ = pool[-1]
                changed = list(actions)
                changed[fi] = (fc, nearest_to_point(env, fc, (x, y)))
                changed[bi] = (bc, nearest_to_point(env, bc, (x, y)))
                if tuple(changed) != actions:
                    yield tuple(changed), dict(kind='finish_freeze_pair', target=target['name'], indices=[fi, bi])
        # Nearby legal alternatives can lead to different native target choices.
        for dx, dy in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):
            for index, _, card, cell in reversed(pool):
                new = nearest_to_point(env, card, (x + dx, y + dy))
                if new != cell:
                    changed = list(actions)
                    changed[index] = (card, new)
                    yield (
                        tuple(changed),
                        dict(
                            kind='finish_position',
                            card=env.cards[card]['name'],
                            target=target['name'],
                            index=index,
                            to_cell=new,
                        ),
                    )
        # Shift the last reserve within its adjacent waits, retaining every
        # other command time, when enough room exists.
        for index, _, card, _ in reversed(pool[-2:]):
            for delta in (-4, 4, -8, 8):
                moved = retime(actions, env.cards, index, delta * WAIT_TICKS[0])
                if moved is not None:
                    yield (
                        moved,
                        dict(
                            kind='finish_timing',
                            card=env.cards[card]['name'],
                            target=target['name'],
                            index=index,
                            shift_ticks=delta * WAIT_TICKS[0],
                        ),
                    )


def root_family(row):
    """Coarse training family: hero opening and main entry deployment cells."""
    names = ('Dragon Duke', 'Archer Queen', 'Ice Hound')
    return tuple(next((tuple(a[2:4]) for a in row['moves'] if a[1] == name), None) for name in names)


def initial_parents(rows, count, *, diverse=False):
    """Distinct near-successes, optionally prioritize different attack families."""
    seen, best, deferred, families = set(), [], [], set()
    for r in sorted(rows, key=multi3.rank, reverse=True):
        if r['rejected'] or not r.get('privileged'):
            continue
        key = tuple(tuple(a) for a in r['moves'])
        if key in seen:
            continue
        seen.add(key)
        family = root_family(r)
        if diverse and family in families:
            deferred.append(r)
            continue
        families.add(family)
        best.append(r)
        if len(best) == count:
            break
    return (best + deferred)[:count]


def proposals(env, parent, rng, *, finish=False):
    """Local perturbations, biased toward late residual targets and spell timing."""
    actions = signature(parent['actions'])
    commands = list(orders(actions, env.cards))
    cleanup = [c for c in commands if env.cards[c[2]]['name'] in ('Minion', 'Archer')]
    balloons = [c for c in commands if env.cards[c[2]]['name'] == 'Balloon Squad']
    spells = [c for c in commands if env.cards[c[2]]['kind'] in ('spell', 'hero_ability')]
    if finish:
        yield from finishing_proposals(env, parent)
    # First propose target-specific edits of the last few appropriate deployments.
    remaining = sorted(parent['remaining'], key=lambda b: (not b['defense'], b['hp'], b['id']))
    for target in remaining[:8]:
        pool = balloons[-4:] if target['defense'] else cleanup[-4:]
        for index, _, card, cell in pool:
            new = nearest_to_point(env, card, target['position'])
            if new != cell:
                changed = list(actions)
                changed[index] = (card, new)
                yield (
                    tuple(changed),
                    dict(kind='residual_target', card=env.cards[card]['name'], target=target['name'], index=index),
                )
    # Improve a specific spell/ability or reposition individual deployments.
    # Infinite stream; caller sets number of simulations and duplicate cap.
    candidates = [c for c in commands if env.cards[c[2]]['kind'] != 'wait']
    while True:
        pool = rng.choice([p for p in (spells, spells, balloons[-8:], cleanup, candidates) if p])
        index, _, card, cell = rng.choice(pool)
        name = env.cards[card]['name']
        if rng.random() < 0.55 or env.cards[card]['kind'] == 'hero_ability':
            shift = rng.choice((-8, -4, -2, -1, 1, 2, 4, 8)) * WAIT_TICKS[0]
            changed = retime(actions, env.cards, index, shift)
            if changed is not None:
                yield changed, dict(kind='timing', card=name, index=index, shift_ticks=shift)
            else:
                yield actions, dict(kind='unchanged')
        else:
            dx, dy = rng.randint(-4, 4), rng.randint(-4, 4)
            new = nearest_allowed(env, card, (cell % MAP_SIZE + dx, cell // MAP_SIZE + dy))
            changed = list(actions)
            changed[index] = (card, new)
            yield tuple(changed), dict(kind='position', card=name, index=index, from_cell=cell, to_cell=new)


def search(engine, name, args):
    if name not in strength.DEVELOPMENT:
        raise ValueError('Privileged replay search is restricted to training bases')
    continuation = getattr(args, 'continue_from', None)
    finish = getattr(args, 'finish', False)
    combat = getattr(args, 'combat', False)
    ranking = finish_rank if finish else multi3.rank
    setup, _ = multi3.prepare(engine, 'bases/' + name + '.json')
    env = multi3.LaloEnv(engine, setup)
    env.full_horizon = getattr(args, 'full_horizon', False)
    combat_layout = Layout(env, diagnostic_full=True) if combat else None
    folder = args.out / name
    folder.mkdir(parents=True)
    rng = random.Random(args.seed)
    archive, trials, seen = [], [], set()
    balanced = getattr(args, 'balanced', False)
    if continuation:
        from teacher_corpus import lineage

        previous = continuation / name
        originals = json.loads((previous / 'parents.json').read_text())
        trials = json.loads((previous / 'trials.json').read_text())
        if any(r.get('source') != 'replay_search' or r.get('privileged') is not True for r in [*originals, *trials]):
            raise ValueError(f'{previous}: expected private replay_search results')
        _, root_of, _ = lineage(originals, trials)
        seen_moves = set()
        for r in [*originals, *trials]:
            if not r.get('valid'):
                continue
            sig = signature(r['actions'])
            seen.add(sig)
            move_key = tuple(tuple(a) for a in r['moves'])
            if move_key in seen_moves:
                continue
            seen_moves.add(move_key)
            archive.append(dict(r, root_seed=root_of[r['seed']]))
        # Reconfirm previous near-successes in the current native engine and
        # materialize the newly measured unused-card field for their proposals.
        for r in sorted(archive, key=ranking, reverse=True)[: args.parents]:
            replay = execute(env, signature(r['actions']))
            if not replay['valid'] or any(replay[k] != r[k] for k in ('stars', 'destruction', 'tick')):
                raise RuntimeError(f'{name} continuation replay mismatch: {r["seed"]}')
            r.update(remaining=replay['remaining'], unused_cards=replay['unused_cards'])
        originals = [dict(r, root_seed=r['seed']) for r in originals]
    else:
        source = args.run / name / 'games.json'
        rows = json.loads(source.read_text())
        if not rows or any(not r.get('privileged') or r.get('source') != 'attack_search' for r in rows):
            raise ValueError(f'{source}: expected private attack_search results')
        for r in initial_parents(rows, args.parents, diverse=balanced):
            replay = execute(env, signature(r['actions']))
            if not replay['valid'] or any(replay[k] != r[k] for k in ('stars', 'destruction', 'tick')):
                raise RuntimeError(f'{name} source replay mismatch: {r["seed"]}')
            replay.update(
                seed=r['seed'],
                parent_seed=None,
                root_seed=r['seed'],
                source='replay_search',
                privileged=True,
                mutation=None,
            )
            seen.add(signature(replay['actions']))
            archive.append(replay)
        originals = list(archive)
    previous_trials = len(trials)
    if not archive:
        raise ValueError(f'{name}: no valid initial parents')
    baseline = max(archive, key=ranking)
    baseline_score = (baseline['stars'], baseline['destruction'])
    move_keys = {tuple(tuple(a) for a in r['moves']) for r in archive}
    print(name, 'baseline', baseline_score, 'remaining', baseline['remaining'], flush=True)
    multi3.write_json(folder / 'parents.json', originals)
    # Keep several competing parents and preserve the original best at all times.
    streams = {}
    roots = [r['seed'] for r in originals]
    for n in range(args.budget):
        elite = sorted(archive, key=ranking, reverse=True)[: args.parents]
        parent = elite[n % len(elite)]
        if balanced and n % 2 == 0:
            # Keep exploring separate original approaches, without abandoning
            # the previous successful global-elite optimization on odd trials.
            root = roots[(n // 2) % len(roots)]
            members = sorted((r for r in archive if r['root_seed'] == root), key=ranking, reverse=True)[:2]
            parent = members[(n // (2 * len(roots))) % len(members)]
        if combat and n % 3 != 2:
            actions = signature(parent['actions'])
            rewrite, changes, mode = combat_rewrite(env, combat_layout, actions, rng, n)
            result = execute(env, actions, rewrite=rewrite)
            change = dict(kind='combat_spells', mode=mode, casts=changes)
        else:
            targeted = finish and n % 3 != 2
            stream = streams.setdefault((parent['seed'], targeted), proposals(env, parent, rng, finish=targeted))
            for _ in range(500):
                actions, change = next(stream)
                if actions not in seen:
                    seen.add(actions)
                    break
            else:
                raise RuntimeError('No unseen local edit found')
            result = execute(env, actions)
        # Unique negative IDs distinguish new trials from source attack IDs.
        result.update(
            seed=-(previous_trials + n + 1),
            parent_seed=parent['seed'],
            root_seed=parent['root_seed'],
            source='replay_search',
            privileged=True,
            mutation=change,
        )
        trials.append(result)
        if result['valid']:
            actual = signature(result['actions'])
            move_key = tuple(tuple(a) for a in result['moves'])
            if move_key not in move_keys:
                archive.append(result)
                move_keys.add(move_key)
            seen.add(actual)
        best = max(archive, key=ranking)
        print(
            name,
            n + 1,
            change,
            result.get('stars'),
            result.get('destruction'),
            'best',
            multi3.rank(best)[:2],
            flush=True,
        )
        if (n + 1) % 12 == 0:
            multi3.write_json(folder / 'trials.json', trials)
    multi3.write_json(folder / 'trials.json', trials)
    best = max(archive, key=ranking)
    multi3.save_best(folder, env, best)
    verified, distinct = [], set()
    verified_by_root = {}
    verify_cap = getattr(args, 'verify_per_root', None)
    for r in sorted(archive, key=ranking, reverse=True):
        if (r['stars'], r['destruction']) != (3, 100):
            continue
        sig = tuple(tuple(a) for a in r['moves'])
        if sig in distinct:
            continue
        distinct.add(sig)
        if verify_cap is not None and verified_by_root.get(r['root_seed'], 0) >= verify_cap:
            continue
        dest = folder / 'verified_triples' / str(r['seed'])
        dest.mkdir(parents=True)
        multi3.save_best(dest, env, r)
        verified.append(r['seed'])
        verified_by_root[r['root_seed']] = verified_by_root.get(r['root_seed'], 0) + 1
    new_trials = trials[previous_trials:]
    valid = [r for r in new_trials if r['valid']]
    result = dict(
        baseline=baseline_score,
        best=multi3.rank(best)[:2],
        best_seed=best['seed'],
        trials=len(new_trials),
        previous_trials=previous_trials,
        total_trials=len(trials),
        valid=len(valid),
        invalid=len(new_trials) - len(valid),
        finish=finish,
        improved_over_baseline=sum(multi3.rank(r)[:2] > baseline_score for r in valid),
        improved_partial_hp=sum(
            finish_rank(r) > finish_rank(baseline)
            and multi3.rank(r)[:2] == baseline_score
            and finish_rank(r)[2:4] > finish_rank(baseline)[2:4]
            for r in valid
        ),
        mean_damage=mean(r['destruction'] for r in valid) if valid else None,
        verified_triple_seeds=verified,
        verified_distinct_triples=len(verified),
        root_count=len(roots),
        successful_roots=len(verified_by_root),
        observed_triples=sum((r['stars'], r['destruction']) == (3, 100) for r in valid),
        distinct_triple_candidates=len(distinct),
        verify_per_root=verify_cap,
        balanced=balanced,
        baseline_remaining=baseline['remaining'],
        best_remaining=best['remaining'],
    )
    if combat:
        tactical_trials = [r for r in new_trials if r['mutation']['kind'] == 'combat_spells']
        known = {r['seed']: r for r in [*originals, *trials]}

        def combat_summary(rows):
            changed = [r for r in rows if r['mutation']['casts']]
            valid = [r for r in changed if r['valid']]
            return dict(
                attempts=len(rows),
                changed=len(changed),
                valid=len(valid),
                distinct_changed_orders=len({tuple(tuple(a) for a in r['moves']) for r in valid}),
                better_than_parent=sum(multi3.rank(r)[:2] > multi3.rank(known[r['parent_seed']])[:2] for r in valid),
                worse_than_parent=sum(multi3.rank(r)[:2] < multi3.rank(known[r['parent_seed']])[:2] for r in valid),
                equal_to_parent=sum(multi3.rank(r)[:2] == multi3.rank(known[r['parent_seed']])[:2] for r in valid),
            )

        result['combat'] = combat_summary(tactical_trials)
        result['combat']['by_mode'] = {
            mode: combat_summary([r for r in tactical_trials if r['mutation']['mode'] == mode])
            for mode in ('single', 'freeze', 'haste', 'both')
        }
    multi3.write_json(folder / 'summary.json', result)
    print(name, 'replay search summary', result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path)
    source.add_argument(
        '--continue-from', type=Path, help='Continue a completed private replay search without losing its lineage'
    )
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bases', nargs='+', choices=strength.DEVELOPMENT, default=['Base07', 'Base10'])
    parser.add_argument('--parents', type=int, default=4)
    parser.add_argument('--budget', type=int, default=120)
    parser.add_argument('--seed', type=int, default=401)
    parser.add_argument(
        '--finish', action='store_true', help='Use partial remaining HP and coordinated finishing edits'
    )
    parser.add_argument(
        '--combat', action='store_true', help='Optimize Freeze/Haste placements from actual pre-cast replay states'
    )
    parser.add_argument(
        '--balanced', action='store_true', help='Allocate half the attempts to distinct starting families'
    )
    parser.add_argument(
        '--verify-per-root',
        type=int,
        help='Limit expensive verification replays per original parent; default verifies all',
    )
    args = parser.parse_args()
    if (
        min(args.parents, args.budget) < 1
        or len(set(args.bases)) != len(args.bases)
        or (args.verify_per_root is not None and args.verify_per_root < 1)
    ):
        parser.error('Positive budgets and unique bases required')
    input_run = args.continue_from or args.run
    manifest = json.loads((input_run / 'summary.json').read_text())
    current_engine = revision(ENGINE_DIR)
    if (
        not current_engine
        or manifest.get('status') != 'completed'
        or manifest.get('privileged') is not True
        or manifest.get('split') != 'training'
        or manifest.get('engine') != current_engine
    ):
        parser.error('Require a completed private training attack search from the current engine revision')
    args.full_horizon = manifest.get('evaluation') == 'native_full_horizon'
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(
        evaluation='native_full_horizon' if args.full_horizon else 'heuristic_early_stop',
        status='running',
        privileged=True,
        split='training',
        engine=current_engine,
        project=revision(multi3.REPO),
        source_run=str(input_run),
        continuation=bool(args.continue_from),
        combat=args.combat,
        bases={},
    )
    multi3.write_json(args.out / 'summary.json', result)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as engine:
            for name in args.bases:
                result['bases'][name] = search(engine, name, args)
                multi3.write_json(args.out / 'summary.json', result)
        result['status'] = 'completed'
    except BaseException as e:
        result.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', result)


if __name__ == '__main__':
    main()
