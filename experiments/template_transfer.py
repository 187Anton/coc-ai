"""Private template transfer: verified simulator and user-recorded human attacks.

Transfer coordinated main-army sequences onto an existing target opening.
No held-out layout is loaded. Source human coordinates are recorded labels,
not assumed to be three-star simulator scores.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from math import dist
import json
from pathlib import Path
from statistics import mean

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import elite_refine
import multi3
import macro_search
import phase_search
import replay_search
import strategic_search
from engine_probe import revision
from replay_benchmark import score
from lalo_env import MAP_SIZE, PLACE_TICKS, WAIT_TICKS
from human_replay import EDITOR_OFFSET, ENGINE_KIND, find_source_id
from engine_live import ticks


def transform(point, turn):
    """Eight orientations, around the center of the engine's cell grid."""
    x, y = point
    if turn >= 4:
        x = MAP_SIZE - 1 - x
    for _ in range(turn % 4):
        x, y = MAP_SIZE - 1 - y, x
    return x, y


def human_commands(env, doc):
    """Quantize recorded times to reachable action slots; preserve order."""
    commands = []
    now = 0
    catalogue = env.engine.library.catalogue()
    for raw in sorted(doc['actions'], key=lambda x: x['time']):
        kind = ENGINE_KIND.get(raw['kind'], raw['kind'])
        source = find_source_id(env.setup['army'], catalogue, raw['kind'], raw['name'])
        card = env.card_index[kind, source]
        intended = ticks(raw['time'])
        wait = max(0, (intended - now + WAIT_TICKS[0] // 2) // WAIT_TICKS[0]) * WAIT_TICKS[0]
        now += wait
        xy = (0, 0) if kind == 'hero_ability' else (raw['x'] + EDITOR_OFFSET, raw['y'] + EDITOR_OFFSET)
        commands.append((now, card, xy))
        now += PLACE_TICKS
    return commands


def flatten(env, actions):
    return [(t, c, (cell % MAP_SIZE, cell // MAP_SIZE)) for t, c, cell in phase_search.effective(actions, env.cards)]


def tail_of(env, commands):
    first = next((i for i, (_, c, _) in enumerate(commands) if env.cards[c]['name'] == 'Ice Hound'), None)
    return commands[first:] if first is not None else []


def pack(env, commands):
    if any(n > env.cards[c]['count'] for c, n in Counter(c for _, c, _ in commands).items()):
        return None
    return phase_search.compile_actions(commands)


def reconcile_tail(env, prefix, suffix):
    """Omit only a conflicting spell/ability already spent by the target opening."""
    used = Counter(c for _, c, _ in prefix)
    original = Counter(c for _, c, _ in suffix)
    conflicts = {
        c: n + used[c] - env.cards[c]['count'] for c, n in original.items() if n + used[c] > env.cards[c]['count']
    }
    if any(
        n > used[c] or original[c] > env.cards[c]['count'] or env.cards[c]['kind'] not in ('spell', 'hero_ability')
        for c, n in conflicts.items()
    ):
        return None
    if not conflicts:
        return suffix, [], 0
    kept = []
    dropped = []
    drift = 0
    now = prefix[-1][0] + PLACE_TICKS if prefix else 0
    for desired, c, cell in suffix:
        if conflicts.get(c, 0) > 0:
            dropped.append(dict(tick=desired, card=env.cards[c]['name']))
            conflicts[c] -= 1
            continue
        t = now + max(0, (desired - now + WAIT_TICKS[0] // 2) // WAIT_TICKS[0]) * WAIT_TICKS[0]
        drift = max(drift, abs(t - desired))
        kept.append((t, c, cell))
        now = t + PLACE_TICKS
    return kept, dropped, drift


def transfer(env, parent, donor, turn, aligned):
    """Rigid transplant, or preserve target opening and align donor Hound."""
    prefix = macro_search.prefix_of(env, parent)
    tail = tail_of(env, donor)
    if prefix is None or not tail:
        return None
    # Alignment is based on the actual successful target Hound cell.
    origin = transform(tail[0][2], turn)
    offset = tuple(a - b for a, b in zip(prefix['entry'], origin)) if aligned else (0, 0)
    # Do not translate arbitrarily far: that no longer preserves the route.
    if aligned and dist(offset, (0, 0)) > 8:
        return None
    prefix_cmds = list(phase_search.effective(prefix['actions'], env.cards))
    shift = prefix['tick'] - tail[0][0]
    suffix = []
    deviations = []
    for t, c, xy in tail:
        kind = env.cards[c]['kind']
        if kind == 'hero_ability':
            cell = 0
        else:
            x, y = transform(xy, turn)
            requested = (x + offset[0], y + offset[1])
            cell = replay_search.nearest_allowed(env, c, requested)
            if not env.cell_mask(c)[cell]:
                return None
            deviations.append(dist(requested, (cell % MAP_SIZE, cell // MAP_SIZE)))
        suffix.append((t + shift, c, cell))
    repaired = reconcile_tail(env, prefix_cmds, suffix)
    if repaired is None:
        return None
    suffix, dropped, drift = repaired
    commands = prefix_cmds + suffix
    # Compare Warden/first balloon relation to donor after rigid transform.
    # Snap-to-legal-cell may move a unit, but cannot split Warden far away.
    source = []
    for t, c, xy in tail:
        x, y = transform(xy, turn)
        cell = min(49, max(0, round(y))) * 50 + min(49, max(0, round(x)))
        source.append((t, c, cell))
    if not phase_search.warden_guard(source, suffix, env.cards):
        return None
    actions = pack(env, commands)
    if actions is None:
        return None
    return actions, dict(
        turn=turn,
        aligned=aligned,
        offset=offset,
        max_snap=max(deviations, default=0),
        mean_snap=mean(deviations) if deviations else 0,
        opening_conflicts_omitted=dropped,
        max_retime_ticks=drift,
    )


def simulator_donors(source, limit):
    folder = source / 'Base08'
    rows = [elite_refine.load(folder / 'best.json')]
    for row in elite_refine.load(folder / 'refinement.json'):
        if row.get('score_equal') and row.get('live', {}).get('valid'):
            rows.append(dict(row['live'], candidate_id=row['candidate_id'], privileged=True))
    eligible = sorted(
        (x for x in rows if x.get('valid') and x.get('privileged') is True and score(x)[:2] == [3, 100]),
        key=replay_search.finish_rank,
        reverse=True,
    )
    chosen = []
    families = set()
    keys = set()
    for diverse in (True, False):
        for row in eligible:
            key = tuple(tuple(x) for x in row['moves'])
            family = strategic_search.coarse_family(row)
            if key in keys or (diverse and family in families):
                continue
            chosen.append(row)
            keys.add(key)
            families.add(family)
            if len(chosen) >= limit:
                return chosen
    return chosen


def run_base(env, folder, macro, strategic, donors, args):
    # All simulator donor card inventories must match exactly.
    if env.cards != elite_refine.load(strategic / 'Base08' / 'setup.json')['cards']:
        raise ValueError('Donor card inventory mismatch')
    baseline = elite_refine.load(macro / 'best.json')
    reference = replay_search.execute(env, baseline['actions'])
    if not reference['valid'] or score(reference) != score(baseline):
        raise RuntimeError('Target reference mismatch')
    refs = elite_refine.load(macro / 'references.json')
    parents = macro_search.select_prefixes(env, [baseline] + [x['live'] for x in refs], args.prefixes)
    if not parents:
        raise RuntimeError('No verified target opening')
    templates = []
    for row in donors:
        templates.append(
            dict(
                id='Base08:' + row['candidate_id'],
                kind='simulator',
                source_score=score(row),
                commands=flatten(env, row['actions']),
            )
        )
    for name in ('anton_video_attack.json', 'base03.json'):
        doc = json.loads((multi3.REPO / 'data' / 'attacks' / name).read_text())
        templates.append(dict(id=name, kind='human', source_score=None, commands=human_commands(env, doc)))
    if not templates:
        raise RuntimeError('No donor templates')
    multi3.write_json(folder / 'templates.json', templates)
    seen = {phase_search.effective(baseline['actions'], env.cards)}
    seen.update(phase_search.effective(x['live']['actions'], env.cards) for x in refs)
    seen.update(
        phase_search.effective(x['live']['actions'], env.cards)
        for x in elite_refine.load(macro / 'trials.json')
        if x['live'].get('valid')
    )
    for excluded in args.exclude:
        base = folder.name
        path = excluded / base
        if elite_refine.load(path / 'setup.json') != elite_refine.load(macro / 'setup.json'):
            raise ValueError('Excluded setup mismatch')
        for row in elite_refine.load(path / 'trials.json'):
            for candidate in (row, row.get('live', {})):
                if candidate.get('actions'):
                    seen.add(phase_search.effective(candidate['actions'], env.cards))
    jobs = []
    duplicates = 0
    rejected = 0
    for i, (parent, _) in enumerate(parents):
        for donor in templates:
            for turn in range(8):
                # Full oriented suffix and nearby aligned suffix are separate
                # candidate families. All preserve the exact target opening.
                for aligned in (False, True):
                    candidate = transfer(env, parent, donor['commands'], turn, aligned)
                    if candidate is None:
                        rejected += 1
                        continue
                    actions, edit = candidate
                    key = phase_search.effective(actions, env.cards)
                    if key in seen:
                        duplicates += 1
                        continue
                    seen.add(key)
                    jobs.append(
                        dict(
                            id=f'transfer:{len(jobs)}',
                            parent=parent['candidate_id'],
                            parent_score=score(parent),
                            donor=donor['id'],
                            kind=donor['kind'],
                            actions=actions,
                            edit=edit,
                            privileged=True,
                            counterfactual=phase_search.changes(parent['actions'], actions, env.cards),
                        )
                    )
    multi3.write_json(folder / 'proposals.json', jobs)

    def run(job):
        live = replay_search.execute(copy(env), job['actions'])
        job['live'] = live
        if live['valid']:
            job['executed_all'] = phase_search.effective(job['actions'], env.cards) == phase_search.effective(
                live['actions'], env.cards
            )
            job['delta'] = [a - b for a, b in zip(score(live), job['parent_score'])]
        return job

    with ThreadPoolExecutor(max_workers=args.workers) as pool, (folder / 'trials.jsonl').open('x') as log:
        for i, job in enumerate(pool.map(run, jobs)):
            log.write(json.dumps(job) + '\n')
            log.flush()
            if (i + 1) % 12 == 0 or i + 1 == len(jobs):
                print(folder.name, 'progress', i + 1, len(jobs), flush=True)
    valid = [j for j in jobs if j['live']['valid']]
    archive = [baseline]
    verified = set()
    for j in sorted(valid, key=lambda j: replay_search.finish_rank(j['live']), reverse=True):
        if len(verified) >= args.verify and j['live']['stars'] < 3:
            break
        key = phase_search.effective(j['live']['actions'], env.cards)
        if key in verified:
            continue
        verified.add(key)
        live = replay_search.execute(env, j['live']['actions'])
        if (
            not live['valid']
            or score(live) != score(j['live'])
            or phase_search.effective(live['actions'], env.cards) != key
        ):
            raise RuntimeError('Template transfer replay mismatch')
        j['verified'] = True
        archive.append(dict(live, privileged=True, candidate_id=j['id']))
    best = max(archive, key=replay_search.finish_rank)
    multi3.save_best(folder, env, best)
    multi3.write_json(folder / 'trials.json', jobs)
    report = dict(
        baseline=score(baseline),
        best=score(best),
        best_id=best['candidate_id'],
        proposed=len(jobs),
        valid=len(valid),
        truncated_valid=sum(not j['executed_all'] for j in valid),
        precheck_rejected=rejected,
        duplicates_skipped=duplicates,
        verified=len(verified),
        verified_triples=sum(j.get('verified', False) and j['live']['stars'] == 3 for j in valid),
        sources={
            kind: dict(
                attempted=sum(j['kind'] == kind for j in jobs),
                valid=sum(j['kind'] == kind for j in valid),
                mean_damage=mean(j['live']['destruction'] for j in valid if j['kind'] == kind)
                if any(j['kind'] == kind for j in valid)
                else None,
                best=max((score(j['live'])[:2] for j in valid if j['kind'] == kind), default=None),
            )
            for kind in ('human', 'simulator')
        },
    )
    report['donors'] = {
        template['id']: dict(
            attempted=sum(j['donor'] == template['id'] for j in jobs),
            valid=sum(j['donor'] == template['id'] for j in valid),
            best=max((score(j['live'])[:2] for j in valid if j['donor'] == template['id']), default=None),
        )
        for template in templates
    }
    report['unique_executed'] = len({phase_search.effective(j['live']['actions'], env.cards) for j in valid})
    print(folder.name, json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Full horizon macro run')
    parser.add_argument(
        '--teachers', type=Path, required=True, help='Completed strategic run containing Base08 triples'
    )
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--exclude', type=Path, nargs='*', default=[])
    parser.add_argument('--bases', nargs='+', choices=('Base11', 'Base15'), default=['Base15', 'Base11'])
    parser.add_argument('--prefixes', type=int, default=1)
    parser.add_argument('--donors', type=int, default=3)
    parser.add_argument('--verify', type=int, default=6)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.prefixes, args.donors, args.verify, args.workers) < 1 or len(set(args.bases)) != len(args.bases):
        parser.error('Positive budgets and distinct bases required')
    engine = phase_search.validate_source(args.run)
    if (
        phase_search.validate_source(args.teachers) != engine
        or elite_refine.load(args.run / 'summary.json').get('evaluation') != 'native_full_horizon'
    ):
        raise ValueError('Require matching private sources')
    for path in args.exclude:
        if (
            phase_search.validate_source(path) != engine
            or elite_refine.load(path / 'summary.json').get('evaluation') != 'native_full_horizon'
        ):
            raise ValueError('Require matching full-horizon exclusion')
    donors = simulator_donors(args.teachers, args.donors)
    if not donors:
        raise ValueError('No verified Base08 triples')
    args.out.mkdir(parents=True)
    report = dict(
        status='running',
        privileged=True,
        split='training',
        engine=engine,
        project=revision(multi3.REPO),
        evaluation='native_full_horizon',
        source_run=str(args.run),
        teachers=str(args.teachers),
        bases={},
    )
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(args.workers) as native:
            for name in args.bases:
                folder = args.out / name
                folder.mkdir()
                setup, _ = multi3.prepare(native, 'bases/' + name + '.json')
                env = multi3.LaloEnv(native, setup)
                private = dict(setup=setup, cards=env.cards, engine=engine)
                if json.loads(json.dumps(private)) != elite_refine.load(args.run / name / 'setup.json'):
                    raise ValueError('Setup mismatch')
                env.full_horizon = True
                multi3.write_json(folder / 'setup.json', private)
                report['bases'][name] = run_base(env, folder, args.run / name, args.teachers, donors, args)
                multi3.write_json(args.out / 'summary.json', report)
        report['status'] = 'completed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        multi3.write_json(args.out / 'summary.json', report)


if __name__ == '__main__':
    main()
