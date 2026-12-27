"""Private matched-parent survival intervention; reserve original protection cards.

Replays the original prefix, then uses live native actor HP to spend reserved
Tome/Freeze cards. Other actions keep their order and requested time; the
16-tick wait grid can cause bounded timing drift. No hidden state exports to
public policy and no new inventory.
"""

import argparse
from collections import Counter
import json
from math import dist
from pathlib import Path
from statistics import mean
from time import perf_counter

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import multi3
import replay_search
import phase_search
from base_map import BaseMap, center
from engine_probe import revision
from lalo_env import ABILITY_NAME, PLACE_TICKS, WAIT_TICKS
from lalo_tactics import cone
from lookahead import TRAINING_BASES
from tactical import FREEZE_RADIUS, WARDEN_RADIUS

ARMS = (
    ('tome_early', True, 0, 0.85),
    ('tome_late', True, 0, 0.60),
    ('freeze_early', False, 2, 0.85),
    ('freeze_late', False, 2, 0.60),
    ('combined_early', True, 2, 0.85),
    ('combined_late', True, 2, 0.60),
)
TOME = ABILITY_NAME.format('Grand Warden')
FREEZE = 'Freeze'


def load(path):
    return json.loads(path.read_text())


def reserve(orders, cards, loss, tome, freezes):
    """Use only already-scheduled support cards, and only after Warden deployment."""
    ward = next((t for _, t, c, _ in orders if cards[c]['name'] == 'Grand Warden'), None)
    if ward is None:
        return []
    abilities = [x for x in orders if cards[x[2]]['name'] == TOME and ward < x[1] < loss]
    spells = [x for x in orders if cards[x[2]]['name'] == FREEZE and ward < x[1] < loss]
    return sorted((abilities[:1] if tome else []) + (spells[-freezes:] if freezes else []))


def due(tick, target):
    return tick >= target - WAIT_TICKS[0] // 2


def protect(env, base, reserved, threshold, last_cast):
    state = env.battle.state
    own = [a for a in state['actors'] if a['team'] == 0 and a['hp'] > 0]
    ward = next((a for a in own if a['data_id'] == env._hero_type('Grand Warden')), None)
    if not ward:
        return None
    wp = (ward['x'], ward['y'])
    loons = [a for a in own if a['data_id'] == 4_000_005 and dist((a['x'], a['y']), wp) <= WARDEN_RADIUS]
    if not loons:
        return None
    ratio = lambda a: a['hp'] / max(1, a['max_hp'])
    if ratio(ward) > threshold and sum(ratio(a) <= threshold for a in loons) < max(2, len(loons) * 0.5):
        return None
    tick = env.battle.tick
    mask = env.card_mask()
    # Geometric exposure from CURRENT live defenders, not a future parent frame.
    points = []
    for native, b in zip(env.native_ids, env.buildings):
        if env._health(state, native) <= 0:
            continue
        air = base.air_threat(b)
        if air <= 0:
            continue
        pos = center(b)
        profile = base.profiles.get(b['id'], {})

        def exposed(a):
            at = (a['x'], a['y'])
            if b['name'] in ('Air Sweeper', 'Firespitter') and (b.get('defense') or {}).get('initial'):
                return cone(b, at, base.profiles)
            return profile.get('min', 0) <= dist(pos, at) <= profile.get('range', 0)

        weight = 3 * exposed(ward) + sum(exposed(a) for a in loons)
        if weight:
            points.append((*pos, weight * air))
    if not points:
        return None
    for card, n in reserved.items():
        if n and mask[card] and env.cards[card]['name'] == TOME:
            return card, 0
    if tick - last_cast.get(TOME, -10000) < 313 or tick - last_cast.get(FREEZE, -10000) < 250:
        return None  # avoid immediate overlapping protection; not a native duration claim
    for card, n in reserved.items():
        if n and mask[card] and env.cards[card]['name'] == FREEZE:
            scores = replay_search.disk_scores(points, FREEZE_RADIUS)
            return card, int(scores.argmax())
    return None


class SurvivalTrace:
    def __init__(self):
        self.last_warden = None
        self.loss = None
        self.last_balloon = None
        self.peak = 0

    def __call__(self, env, action=None):
        tick = env.battle.tick
        own = [a for a in env.battle.state['actors'] if a['team'] == 0 and a['hp'] > 0]
        if any(a['data_id'] == env._hero_type('Grand Warden') for a in own):
            self.last_warden = tick
        elif self.last_warden is not None and self.loss is None:
            self.loss = tick
        count = sum(a['data_id'] == 4_000_005 for a in own)
        if count:
            self.last_balloon = tick
        self.peak = max(self.peak, count)

    def result(self):
        return dict(
            warden_last_alive_tick=self.last_warden,
            warden_loss_sample_tick=self.loss,
            last_balloon_tick=self.last_balloon,
            peak_balloons=self.peak,
        )


def branch(env, parent, loss, tome, freezes, threshold):
    original = replay_search.signature(parent['actions'])
    commands = list(replay_search.orders(original, env.cards))
    removed = reserve(commands, env.cards, loss, tome, freezes)
    names = [env.cards[x[2]]['name'] for x in removed]
    if not removed or (tome and TOME not in names) or (freezes and FREEZE not in names):
        return dict(valid=False, skipped='missing planned protection resource')
    first = removed[0][0]
    indices = {x[0] for x in removed}
    tail = [x for x in commands if x[0] >= first and x[0] not in indices]
    held = Counter(x[2] for x in removed)
    # A card becomes eligible for re-use only at its original scheduled time.
    pending = list(removed)
    available = Counter()
    last_cast = {}
    events = []
    drift = []
    i = 0
    env.reset()
    base = BaseMap(env.setup['scene'])
    start = perf_counter()
    survival = SurvivalTrace()
    try:

        def step(card, cell):
            if not env.card_mask()[card] or not env.cell_mask(card)[cell]:
                return False
            if env.cards[card]['name'] in (TOME, FREEZE):
                last_cast[env.cards[card]['name']] = env.battle.tick
            survival(env)
            env.step((card, cell))
            return not env.rejected

        def failed(reason):
            return dict(
                valid=False,
                reason=reason,
                tick=env.battle.tick,
                actions=list(env.actions),
                events=events,
                rejected=list(env.rejected),
                removed=removed,
                drift=drift,
                stars=env.battle.state['stars'],
                destruction=env.battle.state['destruction'],
            )

        for card, cell in original[:first]:
            if env.done or not step(card, cell):
                return failed('prefix not legal')
        if env.battle.tick != removed[0][1]:
            return failed('prefix tick mismatch')
        while not env.done:
            tick = env.battle.tick
            while pending and pending[0][1] <= tick:
                _, _, card, _ = pending.pop(0)
                available[card] += 1
            nxt = tail[i] if i < len(tail) else None
            if nxt and due(tick, nxt[1]):
                _, target, card, cell = nxt
                if abs(tick - target) > WAIT_TICKS[0]:
                    return failed('fixed-command timing drift exceeds 16 ticks')
                drift.append(tick - target)
                if not step(card, cell):
                    return failed('fixed command no longer legal')
                i += 1
                continue
            choice = protect(env, base, available, threshold, last_cast) if any(available.values()) else None
            if choice and (not nxt or tick + PLACE_TICKS <= nxt[1] + WAIT_TICKS[0] // 2):
                card, cell = choice
                if not step(card, cell):
                    return failed('adaptive cast rejected')
                available[card] -= 1
                held[card] -= 1
                events.append(dict(tick=tick, card=env.cards[card]['name'], cell=cell))
                continue
            # Sample frequently while a reserved resource exists. Do not shift
            # an ordinary command by a long wait when its target is near.
            gap = nxt[1] - tick if nxt else WAIT_TICKS[1]
            wait = 0 if any(held.values()) or gap < WAIT_TICKS[1] else 1
            if not step(wait, 0):
                return failed('wait rejected')
        survival(env)
        state = env.battle.state
        if i < len(tail) and state['stars'] != 3:
            return failed('unexecuted fixed commands')
        actions = list(env.actions)
        moves = [
            [t, env.cards[c]['name'], cell % 50, cell // 50]
            for _, t, c, cell in replay_search.orders(actions, env.cards)
        ]
        return dict(
            valid=True,
            privileged=True,
            stars=state['stars'],
            destruction=state['destruction'],
            tick=env.battle.tick,
            actions=actions,
            moves=moves,
            rejected=list(env.rejected),
            removed=removed,
            events=events,
            unused_reserved={env.cards[c]['name']: n for c, n in held.items() if n},
            max_fixed_drift=max(map(abs, drift), default=0),
            survival=survival.result(),
            elapsed_s=perf_counter() - start,
        )
    finally:
        env.close()


def run_base(env, records, folder, parents, engine):
    folder.mkdir()
    archive = []
    trials = []
    seen = set()
    cache = {}
    selected = []
    diverse = []
    redundant = []
    families = set()
    for rec in records:
        loss = rec['warden_loss_tick']
        if loss is None or rec['collapse_tick'] is None or loss > rec['collapse_tick']:
            continue
        source = Path(rec['run'])
        manifest = load(source / 'summary.json')
        if phase_search.validate_source(source) != engine or manifest.get('evaluation') != 'native_full_horizon':
            raise ValueError('Incompatible source')
        key = str(source)
        if key not in cache:
            cache[key] = {x['seed']: x for x in load(source / folder.name / 'games.json')}
        parent = cache[key][rec['seed']]
        if (
            parent.get('privileged') is not True
            or parent['rejected']
            or tuple(rec['score']) != (parent['stars'], parent['destruction'], parent['tick'])
        ):
            raise ValueError('Audit parent mismatch')
        family = (parent['params'].get('opening'), parent['params'].get('style'), tuple(parent['entry']))
        (diverse if family not in families else redundant).append((rec, source, parent))
        families.add(family)
    for rec, source, parent in (diverse + redundant)[:parents]:
        loss = rec['warden_loss_tick']
        survival = SurvivalTrace()
        reference = replay_search.execute(env, parent['actions'], observer=survival)
        if not reference['valid'] or any(reference[k] != parent[k] for k in ('stars', 'destruction', 'tick', 'moves')):
            raise RuntimeError('Parent native replay mismatch')
        reference.update(privileged=True, candidate_id=f'reference:{len(selected)}', survival=survival.result())
        archive.append(reference)
        selected.append(dict(rec, reference=reference))
        seen.add(phase_search.effective(reference['actions'], env.cards))
        for arm, tome, freezes, threshold in ARMS:
            result = branch(env, parent, loss, tome, freezes, threshold)
            result.update(
                arm=arm,
                parent_run=str(source),
                parent_seed=parent['seed'],
                parent_score=rec['score'],
                privileged=True,
                candidate_id=f'branch:{len(trials)}',
            )
            if result.get('valid'):
                sig = phase_search.effective(result['actions'], env.cards)
                result['duplicate_executed'] = sig in seen
                seen.add(sig)
                result['delta'] = {k: result[k] - reference[k] for k in ('stars', 'destruction', 'tick')}
                result['survival_delta'] = {
                    k: result['survival'][k] - reference['survival'][k]
                    if result['survival'][k] is not None and reference['survival'][k] is not None
                    else None
                    for k in result['survival']
                }
                archive.append(result)
            trials.append(result)
            print(
                folder.name,
                arm,
                parent['seed'],
                [result.get('stars'), result.get('destruction')],
                result.get('reason', result.get('skipped', '')),
                flush=True,
            )
    if not archive:
        raise ValueError('No matching Warden loss parents')
    multi3.write_json(folder / 'parents.json', selected)
    multi3.write_json(folder / 'trials.json', trials)
    best = max(archive, key=multi3.rank)
    multi3.save_best(folder, env, best)
    confirmed = set()
    for row in archive:
        sig = phase_search.effective(row['actions'], env.cards)
        if (row['stars'], row['destruction']) == (3, 100) and sig not in confirmed:
            confirmed.add(sig)
            dest = folder / 'verified_triples' / str(len(confirmed))
            dest.mkdir(parents=True)
            multi3.save_best(dest, env, row)
    stats = {}
    for arm, *_ in ARMS:
        rows = [x for x in trials if x['arm'] == arm]
        valid = [x for x in rows if x.get('valid')]
        stats[arm] = dict(
            attempted=len(rows),
            valid=len(valid),
            skipped=sum('skipped' in x for x in rows),
            wins=sum((x['stars'], x['destruction']) > tuple(x['parent_score'][:2]) for x in valid),
            mean_delta=mean(x['delta']['destruction'] for x in valid) if valid else None,
            mean_warden_last_alive_delta=mean(
                x['survival_delta']['warden_last_alive_tick']
                for x in valid
                if x['survival_delta']['warden_last_alive_tick'] is not None
            )
            if any(x['survival_delta']['warden_last_alive_tick'] is not None for x in valid)
            else None,
            best=max(([x['stars'], x['destruction']] for x in valid), default=None),
        )
    return dict(
        parents=len(selected),
        attempted=len(trials),
        valid=sum(bool(x.get('valid')) for x in trials),
        baseline=max(list(x['reference'][k] for k in ('stars', 'destruction')) for x in selected),
        best=[best['stars'], best['destruction']],
        verified_triples=len(confirmed),
        arms=stats,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audit', type=Path, required=True)
    ap.add_argument('--bases', nargs='+', choices=TRAINING_BASES, required=True)
    ap.add_argument('--parents', type=int, default=3)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    engine = revision(phase_search.ENGINE_DIR)
    audit = load(args.audit)
    if not engine or audit['engine'] != engine or args.parents < 1 or len(set(args.bases)) != len(args.bases):
        ap.error('Invalid audit or budget')
    args.out.mkdir(parents=True)
    report = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine,
        project=revision(multi3.REPO),
        evaluation='native_full_horizon',
        source_audit=str(args.audit),
        bases={},
    )
    multi3.write_json(args.out / 'summary.json', report)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as native:
            for name in args.bases:
                setup, _ = multi3.prepare(native, 'bases/' + name + '.json')
                env = multi3.LaloEnv(native, setup)
                env.full_horizon = True
                result = run_base(env, audit['bases'][name]['elite_records'], args.out / name, args.parents, engine)
                report['bases'][name] = result
                print(name, json.dumps(result), flush=True)
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as e:
        report.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
