import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
import replay_search as search
import strength_probe as strength
from lalo_tactics import Layout
from test_multi3 import fixture


class ReplaySearchTests(unittest.TestCase):
    def test_timing_preserves_other_commands(self):
        env,_=fixture('Base07')
        card = next(i for i,c in enumerate(env.cards) if c['kind']=='spell')
        actions=((card,10),(1,0),(card,20),(1,0),(card,30),(0,0))
        before=list(search.orders(actions,env.cards))
        for shift in (-32,32):
            moved=search.retime(actions,env.cards,2,shift)
            after=list(search.orders(moved,env.cards))
            self.assertEqual([x[1] for x in after],[before[0][1],before[1][1]+shift,before[2][1]])
            self.assertEqual([x[2:] for x in after],[x[2:] for x in before])
        self.assertIsNone(search.retime(actions,env.cards,2,80))
        self.assertIsNone(search.retime(actions,env.cards,2,6))

    def test_original_replay_and_refinement(self):
        env,_=fixture('Base07')
        layout=Layout(env,diagnostic_full=True)
        params=search.m.candidates('itzu',len(layout.openings),SimpleNamespace(seed=301,batch=1),0,[])[0][1]
        row=strength.fight(env,layout,301,params)
        row['source']='attack_search'
        replay=search.execute(env,search.signature(row['actions']))
        for k in ('stars','destruction','tick'):
            self.assertEqual(row[k],replay[k])
        self.assertTrue(replay['valid'])
        self.assertTrue(replay['remaining'])
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root=Path(temp)
            src=root/'source'/'Base07'
            src.mkdir(parents=True)
            (src/'games.json').write_text(json.dumps([row]))
            args=SimpleNamespace(run=root/'source',out=root/'new',seed=401,parents=1,budget=3)
            result=search.search(env.engine,'Base07',args)
            self.assertEqual(result['trials'],3)
            self.assertGreaterEqual(tuple(result['best']),tuple(result['baseline']))
            self.assertTrue((args.out/'Base07'/'best_replay.json').exists())
            self.assertTrue((args.out/'Base07'/'trials.json').exists())
            with self.assertRaises(ValueError):
                search.search(env.engine,'Base20',args)

    def test_infeasible_edit_is_not_accepted(self):
        env,_=fixture('Base07')
        ability=next(i for i,c in enumerate(env.cards) if c['kind']=='hero_ability')
        result=search.execute(env,[(ability,0)])
        self.assertFalse(result['valid'])
        self.assertIn('invalid_card',result)

    def test_balanced_root_allocation(self):
        env,_=fixture('Base07')
        layout=Layout(env,diagnostic_full=True)
        candidates=search.m.candidates('itzu',len(layout.openings),SimpleNamespace(seed=301,batch=2),0,[])
        rows=[]
        for seed,params in candidates:
            r=strength.fight(env,layout,seed,params)
            r['source']='attack_search'
            rows.append(r)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root=Path(temp); src=root/'source'/'Base07'; src.mkdir(parents=True)
            (src/'games.json').write_text(json.dumps(rows))
            args=SimpleNamespace(run=root/'source',out=root/'new',seed=401,parents=2,budget=4,balanced=True,verify_per_root=3)
            result=search.search(env.engine,'Base07',args)
            trials=json.loads((args.out/'Base07'/'trials.json').read_text())
            self.assertEqual(result['root_count'],2)
            self.assertNotEqual(trials[0]['root_seed'],trials[2]['root_seed'])
            self.assertTrue(result['balanced'])
