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
from public_frame import frame_input, static_input
from engine_probe import revision, ENGINE_DIR
from lalo_env import TROOP_KINDS, CELLS


def write_line(file, obj):
    file.write(json.dumps(obj, separators=(',', ':'), allow_nan=False) + '\n')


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
