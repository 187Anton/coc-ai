"""Private batch parity on new proposed commands, including invalid controls.

The raw batch result is not a legality certificate. Never admit batch-only
results into a teacher archive based on this diagnostic.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter as clock

import multi3
import phase_search
import replay_search
from replay_benchmark import document, score
from engine_probe import digest, revision
from localization import MessageError
from clash_sim import SimulationError


def fresh_candidates(env, roots, known, seed, per_group):
    rng = random.Random(seed)
    seen = set(known) | {phase_search.effective(x['actions'],env.cards) for x in roots}
    jobs, shortages = [], []
    for phase, operator, count, n in product(phase_search.PHASES,phase_search.OPERATORS,(1,2),range(per_group)):
        root = roots[(len(jobs)+len(shortages))%len(roots)]
        for _ in range(500):
            proposal = phase_search.mutate(env,root,rng,phase,operator,count)
            if proposal is None:
                continue
            actions, mutation = proposal
            key = phase_search.effective(actions,env.cards)
            if key in seen:
                continue
            seen.add(key)
            jobs.append(dict(kind='fresh',parent_seed=root['seed'],mutation=mutation,actions=actions))
            break
        else:
            shortages.append(dict(phase=phase,operator=operator,count=count,rep=n,root=root['seed']))
    return jobs,shortages


def controls(env, root):
    commands = list(phase_search.effective(root['actions'],env.cards))
    cards = env.cards
    hero = next(i for i,(_,c,_) in enumerate(commands) if cards[c]['kind']=='hero')
    _,hc,hp = commands[hero]
    ability = next(i for i,(_,c,_) in enumerate(commands)
                   if cards[c]['kind']=='hero_ability' and cards[c]['source']==cards[hc]['source'])
    def job(name, script):
        actions = phase_search.compile_actions(script)
        if actions is None:
            raise ValueError(f'Cannot compile diagnostic control: {name}')
        return dict(kind=name,parent_seed=root['seed'],actions=actions)
    def replace(name,index,card,cell):
        changed=list(commands)
        changed[index]=(commands[index][0],card,cell)
        return job(name,changed)
    def swap(name,i,j):
        changed=list(commands)
        changed[i]=(commands[i][0],*commands[j][1:])
        changed[j]=(commands[j][0],*commands[i][1:])
        return job(name,changed)
    illegal = int((~env.cell_mask(hc)).nonzero()[0][0])
    # Negative controls for different classes of failure. Late ability is
    # exploratory: the hero may still be alive, or the fight may end early.
    jobs = [replace('illegal_placement',hero,hc,illegal),
            swap('ability_before_deploy',hero,ability),
            replace('inventory_overdraw',len(commands)-1,hc,hp)]
    if ability != len(commands)-1:
        jobs.append(swap('late_ability',ability,len(commands)-1))
    return jobs


def apparent_success(row):
    """Native transport/result status, deliberately NOT validity."""
    return row.get('status') == 0 and row.get('pendingCommands') == 0


def compare(job, live, batch, compile_error, cards, native_error=None):
    requested = phase_search.effective(job['actions'],cards)
    executed = phase_search.effective(live['execution_trace']['executed_actions'],cards)
    accepted = bool(batch is not None and apparent_success(batch))
    comparable = live['result']['valid'] and accepted
    same = score(live['result'])[:2] == score(batch,True)[:2] if comparable else None
    return dict(job,live=live,batch=batch,compile_error=compile_error,native_error=native_error,
                requested_count=len(requested),executed_count=len(executed),
                executed_all=requested==executed, batch_apparent_success=accepted,
                live_valid=live['result']['valid'],score_equal=same,
                false_accept=accepted and not live['result']['valid'])


def evaluate(engine,env,jobs,workers):
    # Compile and score full *proposed* commands first, not the live-truncated
    # suffix or an endpoint already learned from the reference simulation.
    docs, slots, errors = [], [], {}
    start=clock()
    for i,job in enumerate(jobs):
        try:
            docs.append(document(env,job['actions']))
            slots.append(i)
        except MessageError as exc:
            errors[i]=str(exc)
    compile_s=clock()-start
    start=clock()
    native_errors={}
    retried=False
    try:
        batch=engine.pool.run_many(docs) if docs else []
        if len(batch)!=len(slots):
            raise RuntimeError('Batch response count differs from submitted documents')
        by_slot=dict(zip(slots,batch))
    except SimulationError as exc:
        # Only explicit native request rejection is a candidate outcome;
        # transport crashes/timeouts are experiment failures, not labels.
        if not str(exc).startswith('The engine rejected the request (status '):
            raise
        retried=True
        by_slot={}
        for i,doc in zip(slots,docs):
            try:
                by_slot[i]=engine.pool.run(doc)
            except SimulationError as error:
                if not str(error).startswith('The engine rejected the request (status '):
                    raise
                native_errors[i]=str(error)
    batch_s=clock()-start
    def run(job):
        trace={}
        row=replay_search.execute(copy(env),job['actions'],trace=trace)
        return dict(result=row,execution_trace=trace)
    start=clock()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        live=list(pool.map(run,jobs))
    live_s=clock()-start
    rows=[compare(job,result,by_slot.get(i),errors.get(i),env.cards,native_errors.get(i))
          for i,(job,result) in enumerate(zip(jobs,live))]
    return rows,dict(compile_s=compile_s,batch_s=batch_s,live_s=live_s,
                     submitted=len(docs),candidates=len(jobs),batch_retried=retried)


def metrics(rows):
    comparable=[x for x in rows if x['score_equal'] is not None]
    valid=[x for x in rows if x['live_valid']]
    return dict(cases=len(rows),live_valid=len(valid),live_invalid=len(rows)-len(valid),
                compiler_rejected=sum(x['compile_error'] is not None for x in rows),
                native_rejected=sum(x['native_error'] is not None for x in rows),
                batch_apparent_success=sum(x['batch_apparent_success'] for x in rows),
                comparable=len(comparable),equal_scores=sum(x['score_equal'] for x in comparable),
                mismatched_scores=sum(not x['score_equal'] for x in comparable),
                valid_not_scored=sum(not x['batch_apparent_success'] for x in valid),
                false_accepts=sum(x['false_accept'] for x in rows),
                truncated_valid=sum(not x['executed_all'] for x in valid))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help='Original replay search')
    parser.add_argument('--exclude',type=Path,required=True,help='Completed phase search, exclude previously proposed commands')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--bases',nargs='+',choices=phase_search.BASES,default=list(phase_search.BASES))
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--per-group',type=int,default=2)
    parser.add_argument('--seed',type=int,default=517)
    args=parser.parse_args()
    if min(args.workers,args.per_group)<1 or len(set(args.bases))!=len(args.bases):
        parser.error('Positive workers/per-group and distinct bases required')
    engine_rev=phase_search.validate_source(args.run)
    phase_search.validate_source(args.exclude)
    manifest=json.loads((args.exclude/'summary.json').read_text())
    args.out.mkdir(parents=True)
    report=dict(status='running',privileged=True,split='training',engine=engine_rev,
                project=revision(multi3.REPO),source_run=str(args.run),excluded_run=str(args.exclude),
                seed=args.seed,workers=args.workers,per_group=args.per_group,bases={})
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(args.workers) as native:
            for name in args.bases:
                setup,_=multi3.prepare(native,'bases/'+name+'.json')
                env=multi3.LaloEnv(native,setup)
                setup_hash=digest(dict(setup=setup,cards=env.cards,engine=engine_rev))
                source=manifest['bases'][name]
                if source['setup_hash']!=setup_hash:
                    raise ValueError('Excluded run has a different setup')
                roots=phase_search.load_roots(env,args.run/name/'parents.json')
                known=set()
                historical=json.loads((args.run/name/'trials.json').read_text())
                for row in historical:
                    if row.get('actions'):
                        known.add(phase_search.effective(row['actions'],env.cards))
                    if row.get('proposed_actions'):
                        known.add(phase_search.effective(row['proposed_actions'],env.cards))
                for arm in source['arms']:
                    for line in (args.exclude/name/arm/'trials.jsonl').read_text().splitlines():
                        row=json.loads(line)
                        known.add(phase_search.effective(row['proposed_actions'],env.cards))
                        if row.get('actions'):
                            known.add(phase_search.effective(row['actions'],env.cards))
                fresh,shortages=fresh_candidates(env,roots,known,args.seed,args.per_group)
                negative=controls(env,roots[0])
                # Keep timing for fresh scripts separate from negative controls.
                fresh_rows,timing=evaluate(native,env,fresh,args.workers)
                control_rows,control_timing=evaluate(native,env,negative,args.workers)
                rows=fresh_rows+control_rows
                with (args.out/(name+'.jsonl')).open('x') as log:
                    for row in rows:
                        log.write(json.dumps(row)+'\n')
                stats=dict(setup_hash=setup_hash,excluded_keys=len(known),fresh=metrics(fresh_rows),controls=metrics(control_rows),
                           timing=timing,control_timing=control_timing,shortages=shortages)
                report['bases'][name]=stats
                multi3.write_json(args.out/'summary.json',report)
                print(name,json.dumps(stats),flush=True)
        report['status']='completed'
        report['admission_policy']='live_verification_required'
    except BaseException as e:
        report.update(status='failed',error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out/'summary.json',report)


if __name__=='__main__':
    main()
