"""Measure full private Lalo replays vs native batch; do not change evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
from pathlib import Path
from time import perf_counter as clock

from engine_probe import Battle, revision
from phase_search import BASES, effective, validate_source
import multi3
import replay_search


def document(env, actions, end_tick=None):
    """Compile the actual timed commands using the same native LiveOrders."""
    b=Battle(env.engine,env.setup)
    for tick,card,cell in effective(actions,env.cards):
        spec=env.cards[card]
        b.tick=tick
        if spec['kind']=='hero_ability':
            b.ability(spec['source'])
        else:
            b.deploy(spec['kind'],spec['source'],cell%50,cell//50)
        b.queued.clear()
    if end_tick is not None:
        b.document['end_tick']=end_tick
    return b.document


def score(row, native=False):
    return [row['stars'],row['destruction'],row['finalTick' if native else 'tick']]


def benchmark(engine, jobs, workers, repeat):
    rows=[]
    for rep in range(repeat):
        t=clock()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            live=list(pool.map(lambda job:replay_search.execute(copy(job[0]),replay_search.signature(job[1]['actions'])),jobs))
        live_s=clock()-t
        if any(not a['valid'] or score(a)!=score(job[1]) for a,job in zip(live,jobs)):
            raise RuntimeError('Live source replay does not match stored result')
        t=clock()
        exact=[document(env,a['actions'],a['tick']) for (env,_),a in zip(jobs,live)]
        natural=[dict(doc,end_tick=env.setup['document']['end_tick']) for doc,(env,_) in zip(exact,jobs)]
        compile_s=clock()-t
        for mode,docs in (('exact_endpoint',exact),('natural_limit',natural)):
            t=clock()
            batch=engine.pool.run_many(docs)
            batch_s=clock()-t
            comparisons=[]
            for (env,parent),a,b in zip(jobs,live,batch):
                comparisons.append(dict(base=parent['base'],seed=parent['seed'],
                    live=score(a),batch=score(b,True),score_equal=score(a)[:2]==score(b,True)[:2],
                    tick_equal=score(a)[2]==score(b,True)[2],native_stats={k:v for k,v in b.items()
                    if isinstance(v,(int,float,bool))}))
            rows.append(dict(workers=workers,repeat=rep,mode=mode,games=len(jobs),
                live_s=live_s,compile_s=compile_s,batch_s=batch_s,
                speedup=live_s/(compile_s+batch_s),all_scores_equal=all(x['score_equal'] for x in comparisons),
                all_ticks_equal=all(x['tick_equal'] for x in comparisons),comparisons=comparisons))
            print({k:v for k,v in rows[-1].items() if k!='comparisons'},flush=True)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bases',nargs='+',choices=BASES,default=list(BASES))
    p.add_argument('--workers',nargs='+',type=int,default=[1,2])
    p.add_argument('--repeat',type=int,default=2)
    args=p.parse_args()
    if args.repeat<1 or min(args.workers)<1 or len(set(args.bases))!=len(args.bases):
        p.error('Positive repeats/workers and distinct bases required')
    engine_rev=validate_source(args.run)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as f:
        json.dump({'status':'running'},f)
    report=dict(status='running',engine=engine_rev,project=revision(multi3.REPO),privileged=True,split='training',runs=[])
    try:
        multi3.torch.set_num_threads(1)
        for count in args.workers:
            with multi3.Engine(count) as engine:
                jobs=[]
                for name in args.bases:
                    setup,_=multi3.prepare(engine,'bases/'+name+'.json')
                    env=multi3.LaloEnv(engine,setup)
                    roots=json.loads((args.run/name/'parents.json').read_text())
                    if len(roots)!=4 or any(x.get('privileged') is not True or x.get('source')!='replay_search' or x.get('parent_seed') is not None for x in roots):
                        raise ValueError('Expected four original private parents')
                    jobs.extend((env,dict(x,base=name)) for x in roots)
                report['runs'].extend(benchmark(engine,jobs,count,args.repeat))
                multi3.write_json(args.out,report)
        report['status']='completed'
        report['native_parity']=all(x['all_scores_equal'] and x['all_ticks_equal'] for x in report['runs'])
    except BaseException as e:
        report.update(status='failed',error=f'{type(e).__name__}: {e}')
        raise
    finally:
        multi3.write_json(args.out,report)


if __name__=='__main__':
    main()
