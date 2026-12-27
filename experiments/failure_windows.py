"""Read saved full-horizon private attacks and localize terminal symptoms.

No new native simulations and no claim that a symptom identifies its cause.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
from lookahead import TRAINING_BASES


def load(path):
    return json.loads(path.read_text())


def symptom(row):
    diag = row['diagnostic']
    final = diag['final']
    frames = sorted(row['frames'], key=lambda f: f['tick'])
    if not frames or frames[-1] != final:
        raise ValueError(f"Missing terminal frame for seed {row['seed']}")
    opening = diag.get('opening')
    positive = [i for i,f in enumerate(frames) if f['balloons'] > 0]
    peak = max((f['balloons'] for f in frames), default=0)
    last_squad = max((m[0] for m in row['moves'] if m[1]=='Balloon Squad'), default=None)
    collapse = None
    if positive and not final['balloons'] and last_squad is not None:
        # Last sampled positive -> first subsequent zero AFTER final squad card.
        # Not a precise death timestamp, nor a statement about other units.
        collapse = next((f for f in frames[positive[-1]+1:]
                         if not f['balloons'] and f['tick'] > last_squad), None)
    warden_loss = next((f for f in frames if f.get('warden_deployed') and not f['warden_alive']), None)
    timed_out = 'time_limit' in diag['flags']
    if row['stars']==3 and row['destruction']==100:
        category='triple'
    elif final['living_defenses']==0:
        category='no_defenses_cleanup'
    elif collapse is not None:
        category='balloons_lost_defenses_remain'
    elif final['balloons'] and timed_out:
        category='balloons_alive_timeout'
    else:
        category='other'
    return dict(category=category, flags=diag['flags'], final_defenses=final['living_defenses'],
                final_balloons=final['balloons'], final_air_threat=final['air_threat_remaining'],
                final_troops_left=final['troop_cards_left'],
                final_spells_left=final['spell_cards_left'], peak_balloons=peak,
                opening_damage=opening['destruction'] if opening else None,
                opening_threat=opening['air_threat_remaining'] if opening else None,
                opening_hall_hp=opening['hall_hp_fraction'] if opening else None,
                collapse_tick=collapse['tick'] if collapse else None,
                last_positive_tick=frames[positive[-1]]['tick'] if collapse else None,
                collapse_defenses=collapse['living_defenses'] if collapse else None,
                collapse_air_threat=collapse['air_threat_remaining'] if collapse else None,
                collapse_damage=collapse['destruction'] if collapse else None,
                collapse_troops_left=collapse['troop_cards_left'] if collapse else None,
                collapse_spells_left=collapse['spell_cards_left'] if collapse else None,
                warden_loss_tick=warden_loss['tick'] if warden_loss else None,
                last_squad_tick=last_squad)


def metrics(rows):
    cats = Counter(r['category'] for r in rows)
    flags = Counter(f for r in rows for f in set(r['flags']))
    def med(k):
        vals = [r[k] for r in rows if r[k] is not None]
        return median(vals) if vals else None
    return dict(count=len(rows), categories=dict(cats), flags=dict(flags),
                medians={k:med(k) for k in ('opening_damage','opening_threat','opening_hall_hp',
                    'peak_balloons','final_defenses','final_air_threat','final_troops_left','final_spells_left',
                    'collapse_tick','collapse_damage','collapse_defenses','collapse_air_threat','collapse_troops_left',
                    'collapse_spells_left','warden_loss_tick')},
                warden_lost_by_collapse=sum(r['warden_loss_tick'] is not None and r['collapse_tick'] is not None
                                           and r['warden_loss_tick'] <= r['collapse_tick'] for r in rows))


def audit(runs, engine, top):
    unique = {b:{} for b in TRAINING_BASES}
    duplicate_tick_differences=Counter()
    for folder in runs:
        manifest = load(folder/'summary.json')
        if (manifest.get('status')!='completed' or manifest.get('privileged') is not True
                or manifest.get('split')!='training' or manifest.get('engine')!=engine
                or manifest.get('evaluation')!='native_full_horizon'):
            raise ValueError(f'Incompatible completed private full-horizon run: {folder}')
        for base in TRAINING_BASES:
            if base not in manifest['bases']:
                continue
            for row in load(folder/base/'games.json'):
                if row.get('source')!='attack_search' or row.get('privileged') is not True:
                    raise ValueError(f'Unexpected record in {folder}/{base}')
                if row['rejected'] or row.get('valid') is False:
                    continue
                key = json.dumps(row['moves'], separators=(',',':'))
                score = (row['stars'], row['destruction'], row['tick'])
                if key in unique[base]:
                    old=unique[base][key]
                    if tuple(old['score'][:2]) != score[:2]:
                        raise ValueError(f'Stars/damage mismatch for identical moves on {base}')
                    if old['score'][2] != score[2]:
                        duplicate_tick_differences[base]+=1
                    continue
                unique[base][key] = dict(symptom(row), run=str(folder), seed=row['seed'], score=score)
    reports, all_elites = {}, []
    for base, records in unique.items():
        if not records:
            continue
        rows = list(records.values())
        failures = [r for r in rows if r['category']!='triple']
        elites = sorted(failures,key=lambda r:(*r['score'][:2],-r['score'][2]),reverse=True)[:top]
        all_elites += elites
        reports[base] = dict(all=metrics(rows), elite_failures=metrics(elites), elite_records=elites)
    totals=metrics(all_elites)
    categories=totals['categories']
    count=totals['count']
    # Transparent provisional routing rule; not a statistical causal inference.
    route='mixed_review_required'
    for cat, next_step in [('balloons_lost_defenses_remain','main_army_survival_counterfactual'),
                           ('no_defenses_cleanup','cleanup_counterfactual'),
                           ('balloons_alive_timeout','deployment_and_time_counterfactual')]:
        if count and categories.get(cat,0)>count/2:
            route=next_step
    return dict(engine=engine, top_per_base=top, bases=reports, combined_elite_failures=totals,
                duplicate_tick_differences=dict(duplicate_tick_differences),
                suggested_next_experiment=route)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='+',type=Path,required=True)
    parser.add_argument('--engine',required=True)
    parser.add_argument('--top',type=int,default=12)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.top<1 or not args.engine.strip():
        parser.error('Positive top and nonempty engine required')
    result=audit(args.runs,args.engine,args.top)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x') as out:
        json.dump(result,out,indent=2)
    for base, stats in result['bases'].items():
        print(base,'unique',stats['all']['count'],'elite failures',json.dumps(stats['elite_failures']))
    print('Combined elite failures',json.dumps(result['combined_elite_failures']))
    print('Duplicate terminal tick differences:',result['duplicate_tick_differences'])
    print('Suggested experiment:',result['suggested_next_experiment'])


if __name__=='__main__':
    main()
