"""Pair verified private teacher actions with pre-action screen-proxy observations.

This is not pixel recognition or an evaluation of a learned policy. Input is
whitelisted from EngineStateProvider(public), public layout and previous own
commands. Teacher labels can be privileged; no hidden engine state is input.
"""

import argparse
from collections import Counter, deque
import gzip
import json
from pathlib import Path

import multi3
import lookahead
import strength_probe as strength
from game_state import EngineStateProvider
from engine_probe import revision, ENGINE_DIR
from lalo_env import TROOP_KINDS, CELLS


def write_line(file, obj):
    file.write(json.dumps(obj, separators=(',', ':'), allow_nan=False) + '\n')


def frame_input(state, history, public):
    """Strict schema, with no native IDs/target/HP, actual masks or future labels."""
    if state.privileged or state.army.remaining is None or state.spells is not None:
        raise ValueError('Require public observation with visible army inventory')
    units = []
    for u in state.units:
        if u.visible is not True or u.team not in (0, 1) or u.hp == 0:
            continue
        if not -100000 < u.id < 0 or u.hp is not None or u.max_hp is not None or u.target_id is not None:
            raise ValueError('Unsafe unit observation')
        units.append(
            dict(
                track=u.id,
                type=u.data_id,
                team=u.team,
                x=u.x,
                y=u.y,
                hp_bar=u.hp_fraction,
                vx=round(u.vx, 2) if u.vx is not None else None,
                vy=round(u.vy, 2) if u.vy is not None else None,
            )
        )
    buildings = []
    for b in state.buildings:
        if b.visible is not True or b.kind not in ('building', 'wall'):
            continue
        if not 0 < b.id < 100000 or b.hp not in (None, 0) or b.max_hp is not None:
            raise ValueError('Unsafe building observation')
        # Do not export native damage/range/mode estimates or exact levels.
        buildings.append(
            dict(
                track=b.id,
                name=b.name,
                kind=b.kind,
                x=b.x,
                y=b.y,
                hp_bar=b.hp_fraction,
                destroyed=True if b.hp == 0 else (False if b.hp_fraction is not None else None),
            )
        )
    alive = {u['type'] for u in units if u['team'] == 0}
    counts = []
    allowed = []
    for c in public.cards:
        if c['kind'] == 'wait':
            counts.append(None)
            allowed.append(True)
            continue
        count = state.army.count(c['kind'], c['source'])
        counts.append(count)
        allowed.append(count > 0 and (c['kind'] != 'hero_ability' or public._hero_type(c['source']) in alive))
    return dict(
        tick=state.tick,
        stars=state.stars,
        destruction=state.destruction,
        units=units,
        buildings=buildings,
        remaining_cards=counts,
        card_mask=allowed,
        recent_own_actions=list(history),
    )


def static_input(public):
    """Public hypothesis supplies deployment geometry, not the actual setup."""
    if not public.setup.get('public_hypothesis'):
        raise ValueError('Require reconstructed public layout')
    if any(b['name'] == 'Hidden Tesla' or b['kind'] == 'trap' for b in public.buildings):
        raise ValueError('Hidden building in public deployment geometry')
    visible_layout = [
        dict(name=b['name'], kind=b['kind'], x=b['x'], y=b['y'], width=b.get('width') or 1, height=b.get('height') or 1)
        for b in public.setup['scene']['objects']
        if b['kind'] in ('building', 'wall')
        and b.get('blocksDeployment') is True
        and not b.get('hidden')
        and 'tesla' not in b['name'].casefold()
    ]
    return dict(
        visible_layout=visible_layout,
        cards=[
            dict(
                name=c['name'],
                kind=c['kind'],
                count=c['count'],
                wait_ticks=c['source'] if c['kind'] == 'wait' else None,
            )
            for c in public.cards
        ],
        deployable_cells=[int(i) for i in public.deploy_cells.nonzero()[0]],
    )


def replay_episode(actual, public, example, target, *, visible_combat=False):
    if actual.cards != public.cards:
        raise ValueError('Different teacher and public action spaces')
    if example.get('privileged') is not True or example.get('source') != 'verified_replay_teacher':
        raise ValueError('Expected privileged verified teacher label')
    static = static_input(public)
    partial = target.with_suffix('.partial')
    history = deque(maxlen=12)
    counts = Counter()
    labels = Counter()
    seen_enemies = False
    revealed = set()
    try:
        actual.capture_visible_combat = visible_combat
        actual.reset()
        provider = EngineStateProvider(actual.battle, visible_combat=visible_combat)
        with gzip.open(partial, 'xt', compresslevel=3) as file:
            write_line(file, dict(schema=1, observation_source='public_engine_proxy', static_input=static))
            for action in example['actions']:
                if actual.done:
                    raise RuntimeError('Teacher action list extends past battle end')
                card, cell = map(int, action)
                if not 0 <= card < len(actual.cards) or not 0 <= cell < CELLS:
                    raise ValueError('Teacher action outside action space')
                obs = provider.observe()
                frame = frame_input(obs, history, public)
                seen_enemies |= any(u['team'] == 1 for u in frame['units'])
                revealed.update(b['track'] for b in frame['buildings'] if b['name'] == 'Hidden Tesla')
                kind = public.cards[card]['kind']
                # Actual validity is used only to replay the teacher, never as
                # an input feature or as a replacement for the public mask.
                if not actual.card_mask()[card] or not actual.cell_mask(card)[cell]:
                    raise RuntimeError('Teacher action no longer executable')
                counts['decisions'] += 1
                eligible = frame['card_mask'][card] and (kind not in TROOP_KINDS or public.deploy_cells[cell])
                if eligible:
                    label = dict(card=card, cell=cell if kind not in ('wait', 'hero_ability') else None)
                    write_line(file, dict(input=frame, label=label))
                    counts['exported'] += 1
                    labels[kind] += 1
                else:
                    counts['excluded_public_mask'] += 1
                if kind != 'wait':
                    history.append(dict(tick=obs.tick, card=card, cell=cell if kind != 'hero_ability' else None))
                actual.step((card, cell), observe=False)
            result = dict(
                tick=actual.battle.tick,
                stars=actual.battle.state['stars'],
                destruction=actual.battle.state['destruction'],
            )
            if (
                not actual.done
                or actual.rejected
                or any(result[k] != example[k] for k in ('tick', 'stars', 'destruction'))
            ):
                raise RuntimeError(f'Teacher replay mismatch: {result}')
        partial.rename(target)
        return dict(
            **result,
            **{k: counts[k] for k in ('decisions', 'exported', 'excluded_public_mask')},
            labels=dict(labels),
            seen_enemies=seen_enemies,
            revealed_teslas=len(revealed),
        )
    finally:
        actual.close()
        if partial.exists():
            partial.unlink()


def load_examples(corpus, engine_version):
    summary = json.loads((corpus / 'summary.json').read_text())
    if (
        summary.get('privileged') is not True
        or summary.get('split') != 'training'
        or not engine_version
        or summary.get('engine') != engine_version
    ):
        raise ValueError('Require private training corpus from same engine revision')
    examples = [json.loads(line) for line in (corpus / 'examples.jsonl').read_text().splitlines() if line.strip()]
    if not examples or len(examples) != summary['selected']:
        raise ValueError('Empty or mismatched corpus')
    if any(
        e.get('base') not in strength.DEVELOPMENT
        or e.get('privileged') is not True
        or (e.get('stars'), e.get('destruction')) != (3, 100)
        or e.get('source') != 'verified_replay_teacher'
        for e in examples
    ):
        raise ValueError('Require only verified training triples')
    return examples


def export(engine, examples, out, manifest, *, visible_combat=False):
    if visible_combat and not (
        getattr(engine.pool, 'actor_visuals_available', False)
        and getattr(engine.pool, 'projectile_frames_available', False)
    ):
        raise ValueError('Visible-combat export requires actor visuals and projectile frames')
    cache = {}
    totals = Counter()
    labels = Counter()
    for i, example in enumerate(examples):
        base = example['base']
        if base not in strength.DEVELOPMENT:
            raise ValueError('Non-training base')
        if base not in cache:
            setup, _ = multi3.prepare(engine, 'bases/' + base + '.json')
            cache[base] = (
                multi3.LaloEnv(engine, setup),
                multi3.LaloEnv(engine, lookahead.public_setup(engine, base, training=True)),
            )
        actual, public = cache[base]
        filename = f'episode_{i:04d}.jsonl.gz'
        result = replay_episode(actual, public, example, out / filename, visible_combat=visible_combat)
        # Provenance and final score are separate from model inputs; splitting
        # should group by base and original family, never random frame rows.
        record = dict(
            file=filename,
            base=base,
            run=example['run'],
            seed=example['seed'],
            family=example['family'],
            root_seed=example['root_seed'],
            result=result,
        )
        manifest['episodes'].append(record)
        totals.update({k: result[k] for k in ('decisions', 'exported', 'excluded_public_mask', 'revealed_teslas')})
        labels.update(result['labels'])
        manifest.update(totals=dict(totals), label_counts=dict(labels))
        multi3.write_json(out / 'summary.json', manifest)
        print(base, filename, result, flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--visible-combat', action='store_true')
    args = parser.parse_args()
    version = revision(ENGINE_DIR)
    examples = load_examples(args.corpus, version)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        status='running',
        split='training',
        engine=version,
        project=revision(multi3.REPO),
        corpus=str(args.corpus),
        observation_source='public_engine_proxy',
        label_source='privileged_verified_teacher',
        visible_combat=args.visible_combat,
        episodes=[],
    )
    multi3.write_json(args.out / 'summary.json', manifest)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as engine:
            export(engine, examples, args.out, manifest, visible_combat=args.visible_combat)
        manifest['status'] = 'completed'
    except BaseException as e:
        manifest.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', manifest)
    print('public teacher observations summary', dict(manifest, episodes=len(manifest['episodes'])), flush=True)


if __name__ == '__main__':
    main()
