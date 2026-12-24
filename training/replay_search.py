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

import multi3 as m
import strength_probe as strength
from base_map import center
from engine_probe import revision, ENGINE_DIR
from lalo_env import MAP_SIZE, TROOP_KINDS, WAIT_TICKS, PLACE_TICKS
from lalo_tactics import EXTRA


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
    while lo > 0 and cards[actions[lo-1][0]]['kind'] == 'wait':
        lo -= 1
    while hi < len(actions) and cards[actions[hi][0]]['kind'] == 'wait':
        hi += 1
    left = sum(cards[a[0]]['source'] for a in actions[lo:index]) + shift
    right = sum(cards[a[0]]['source'] for a in actions[index+1:hi]) - shift
    if min(left, right) < 0:
        return None
    def waits(duration):
        long, short = divmod(duration, WAIT_TICKS[1])
        return [(1, 0)]*long + [(0, 0)]*(short//WAIT_TICKS[0])
    return (*actions[:lo], *waits(left), actions[index], *waits(right), *actions[hi:])


def nearest_allowed(env, card, point):
    if env.cards[card]['kind'] not in TROOP_KINDS:
        x,y = (min(MAP_SIZE-1, max(0, round(v))) for v in point)
        return y*MAP_SIZE+x
    # The static placement mask is the same one used when executing commands.
    allowed = env.cell_mask(card).nonzero()[0]
    return int(min(allowed, key=lambda cell: ((cell%MAP_SIZE-point[0])**2 + (cell//MAP_SIZE-point[1])**2, cell)))


def execute(env, actions):
    """Full deterministic replay. Infeasible edited scripts cannot become elites."""
    env.reset()
    try:
        for card, cell in actions:
            if env.done:
                break
            if not env.card_mask()[card] or not env.cell_mask(card)[cell]:
                return dict(valid=False, invalid_card=env.cards[card]['name'], invalid_tick=env.battle.tick)
            env.step((card, cell))
        while not env.done:
            env.step((1, 0))
        state = env.battle.state
        remaining = [dict(id=b['id'], name=b['name'], position=center(b), hp=env._health(state, native),
                          defense=b['name'] in EXTRA or bool(env.air_cover[i].any() or env.ground_cover[i].any()))
                     for i,(b,native) in enumerate(zip(env.buildings, env.native_ids)) if env._health(state, native) > 0]
        # Only actual executed actions, including any terminal waits.
        actual = list(env.actions)
        moves = [[tick, env.cards[c]['name'], cell%MAP_SIZE, cell//MAP_SIZE]
                 for _,tick,c,cell in orders(actual, env.cards)]
        return dict(valid=not env.rejected, stars=state['stars'], destruction=state['destruction'], tick=env.battle.tick,
                    actions=actual, moves=moves, rejected=list(env.rejected), remaining=remaining)
    finally:
        env.close()


def root_family(row):
    """Coarse training family: hero opening and main entry deployment cells."""
    names = ('Dragon Duke', 'Archer Queen', 'Ice Hound')
    return tuple(next((tuple(a[2:4]) for a in row['moves'] if a[1] == name), None)
                 for name in names)


def initial_parents(rows, count, *, diverse=False):
    """Distinct near-successes, optionally prioritize different attack families."""
    seen, best, deferred, families = set(), [], [], set()
    for r in sorted(rows, key=m.rank, reverse=True):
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


def proposals(env, parent, rng):
    """Local perturbations, biased toward late residual targets and spell timing."""
    actions = signature(parent['actions'])
    commands = list(orders(actions, env.cards))
    cleanup = [c for c in commands if env.cards[c[2]]['name'] in ('Minion','Archer')]
    balloons = [c for c in commands if env.cards[c[2]]['name'] == 'Balloon Squad']
    spells = [c for c in commands if env.cards[c[2]]['kind'] in ('spell','hero_ability')]
    # First propose target-specific edits of the last few appropriate deployments.
    remaining = sorted(parent['remaining'], key=lambda b: (not b['defense'], b['hp'], b['id']))
    for target in remaining[:8]:
        pool = balloons[-4:] if target['defense'] else cleanup[-4:]
        for index, _, card, cell in pool:
            new = nearest_allowed(env, card, target['position'])
            if new != cell:
                changed = list(actions)
                changed[index] = (card, new)
                yield tuple(changed), dict(kind='residual_target', card=env.cards[card]['name'], target=target['name'], index=index)
    # Improve a specific spell/ability or reposition individual deployments.
    # Infinite stream; caller sets number of simulations and duplicate cap.
    candidates = [c for c in commands if env.cards[c[2]]['kind'] != 'wait']
    while True:
        pool = rng.choice([p for p in (spells, spells, balloons[-8:], cleanup, candidates) if p])
        index, _, card, cell = rng.choice(pool)
        name = env.cards[card]['name']
        if rng.random() < .55 or env.cards[card]['kind'] == 'hero_ability':
            shift = rng.choice((-8,-4,-2,-1,1,2,4,8))*WAIT_TICKS[0]
            changed = retime(actions, env.cards, index, shift)
            if changed is not None:
                yield changed, dict(kind='timing', card=name, index=index, shift_ticks=shift)
            else:
                yield actions, dict(kind='unchanged')
        else:
            dx,dy = rng.randint(-4,4),rng.randint(-4,4)
            new = nearest_allowed(env, card, (cell%MAP_SIZE+dx,cell//MAP_SIZE+dy))
            changed = list(actions)
            changed[index] = (card,new)
            yield tuple(changed), dict(kind='position', card=name, index=index, from_cell=cell, to_cell=new)


def search(engine, name, args):
    if name not in strength.DEVELOPMENT:
        raise ValueError('Privileged replay search is restricted to training bases')
    source = args.run/name/'games.json'
    rows = json.loads(source.read_text())
    if not rows or any(not r.get('privileged') or r.get('source') != 'attack_search' for r in rows):
        raise ValueError(f'{source}: expected private attack_search results')
    setup,_ = m.prepare(engine, 'bases/'+name+'.json')
    env = m.LaloEnv(engine, setup)
    folder = args.out/name
    folder.mkdir(parents=True)
    rng = random.Random(args.seed)
    archive, trials, seen = [], [], set()
    balanced = getattr(args, 'balanced', False)
    for r in initial_parents(rows,args.parents,diverse=balanced):
        replay = execute(env, signature(r['actions']))
        if not replay['valid'] or any(replay[k] != r[k] for k in ('stars','destruction','tick')):
            raise RuntimeError(f'{name} source replay mismatch: {r["seed"]}')
        replay.update(seed=r['seed'], parent_seed=None, root_seed=r['seed'], source='replay_search', privileged=True, mutation=None)
        seen.add(signature(replay['actions']))
        archive.append(replay)
    if not archive:
        raise ValueError(f'{name}: no valid initial parents')
    baseline = max(archive,key=m.rank)
    baseline_score = (baseline['stars'],baseline['destruction'])
    move_keys = {tuple(tuple(a) for a in r['moves']) for r in archive}
    print(name,'baseline',baseline_score,'remaining',baseline['remaining'],flush=True)
    m.write_json(folder/'parents.json',archive)
    # Keep several competing parents and preserve the original best at all times.
    streams = {r['seed']:proposals(env,r,rng) for r in archive}
    roots = [r['seed'] for r in archive]
    for n in range(args.budget):
        elite = sorted(archive,key=m.rank,reverse=True)[:args.parents]
        parent = elite[n%len(elite)]
        if balanced and n % 2 == 0:
            # Keep exploring separate original approaches, without abandoning
            # the previous successful global-elite optimization on odd trials.
            root = roots[(n//2)%len(roots)]
            members = sorted((r for r in archive if r['root_seed']==root),key=m.rank,reverse=True)[:2]
            parent = members[(n//(2*len(roots)))%len(members)]
        stream = streams.setdefault(parent['seed'],proposals(env,parent,rng))
        for _ in range(500):
            actions, change = next(stream)
            if actions not in seen:
                seen.add(actions)
                break
        else:
            raise RuntimeError('No unseen local edit found')
        result = execute(env,actions)
        # Unique negative IDs distinguish new trials from source attack IDs.
        result.update(seed=-(n+1), parent_seed=parent['seed'], root_seed=parent['root_seed'], source='replay_search', privileged=True, mutation=change)
        trials.append(result)
        if result['valid']:
            actual = signature(result['actions'])
            move_key = tuple(tuple(a) for a in result['moves'])
            if move_key not in move_keys:
                archive.append(result)
                move_keys.add(move_key)
            seen.add(actual)
        best = max(archive,key=m.rank)
        print(name,n+1,change,result.get('stars'),result.get('destruction'), 'best',m.rank(best)[:2],flush=True)
        if (n+1)%12 == 0:
            m.write_json(folder/'trials.json',trials)
    m.write_json(folder/'trials.json',trials)
    best = max(archive,key=m.rank)
    m.save_best(folder,env,best)
    verified, distinct = [],set()
    verified_by_root = {}
    verify_cap = getattr(args, 'verify_per_root', None)
    for r in sorted(archive,key=m.rank,reverse=True):
        if (r['stars'],r['destruction']) != (3,100):
            continue
        sig = tuple(tuple(a) for a in r['moves'])
        if sig in distinct:
            continue
        distinct.add(sig)
        if verify_cap is not None and verified_by_root.get(r['root_seed'], 0) >= verify_cap:
            continue
        dest = folder/'verified_triples'/str(r['seed'])
        dest.mkdir(parents=True)
        m.save_best(dest,env,r)
        verified.append(r['seed'])
        verified_by_root[r['root_seed']] = verified_by_root.get(r['root_seed'], 0)+1
    valid = [r for r in trials if r['valid']]
    result = dict(baseline=baseline_score,best=m.rank(best)[:2],best_seed=best['seed'],
                  trials=len(trials),valid=len(valid),invalid=len(trials)-len(valid),
                  improved_over_baseline=sum(m.rank(r)[:2]>baseline_score for r in valid),
                  mean_damage=mean(r['destruction'] for r in valid) if valid else None,
                  verified_triple_seeds=verified,verified_distinct_triples=len(verified),
                  root_count=len(roots),successful_roots=len(verified_by_root),
                  observed_triples=sum((r['stars'],r['destruction'])==(3,100) for r in valid),
                  distinct_triple_candidates=len(distinct), verify_per_root=verify_cap, balanced=balanced,
                  baseline_remaining=baseline['remaining'],best_remaining=best['remaining'])
    m.write_json(folder/'summary.json',result)
    print(name,'replay search summary',result,flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--bases',nargs='+',choices=strength.DEVELOPMENT,default=['Base07','Base10'])
    parser.add_argument('--parents',type=int,default=4)
    parser.add_argument('--budget',type=int,default=120)
    parser.add_argument('--seed',type=int,default=401)
    parser.add_argument('--balanced',action='store_true',help='Allocate half the attempts to distinct starting families')
    parser.add_argument('--verify-per-root',type=int,help='Limit expensive verification replays per original parent; default verifies all')
    args = parser.parse_args()
    if min(args.parents,args.budget)<1 or len(set(args.bases))!=len(args.bases) or (args.verify_per_root is not None and args.verify_per_root<1):
        parser.error('Positive budgets and unique bases required')
    manifest=json.loads((args.run/'summary.json').read_text())
    current_engine=revision(ENGINE_DIR)
    if not current_engine or manifest.get('status')!='completed' or manifest.get('privileged') is not True or manifest.get('split')!='training' or manifest.get('engine')!=current_engine:
        parser.error('Require a completed private training attack search from the current engine revision')
    args.out.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',privileged=True,split='training',engine=current_engine,project=revision(m.REPO),source_run=str(args.run),bases={})
    m.write_json(args.out/'summary.json',result)
    try:
        m.torch.set_num_threads(1)
        with m.Engine(1) as engine:
            for name in args.bases:
                result['bases'][name]=search(engine,name,args)
                m.write_json(args.out/'summary.json',result)
        result['status']='completed'
    except BaseException as e:
        result.update(status='failed',error=f'{type(e).__name__}: {e}')
        raise
    finally:
        m.write_json(args.out/'summary.json',result)


if __name__=='__main__':
    main()
