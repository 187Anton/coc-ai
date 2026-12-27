import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from support import fixture
import multi3
import phase_search
import replay_search
import strategic_search


class StrategicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        multi3.torch.set_num_threads(1)
        cls.env,cls.layout=fixture('Base08')

    def test_strategic_pairs_distinct_legal_and_matched(self):
        plans=list(strategic_search.pairs(self.layout,8,601))
        self.assertEqual(len(plans),48)
        self.assertEqual(set(x[0] for x in plans),set(strategic_search.CONCEPTS))
        self.assertEqual(len({strategic_search.plan_key(x[3]) for x in plans}),48)
        self.assertEqual(plans,list(strategic_search.pairs(self.layout,8,601)))
        independent=0
        for concept,params,line,plan in plans:
            self.assertEqual(params['entry_slot'],plan['entry_slot'])
            self.assertEqual(line['entry_slot'],plan['entry_slot'])
            self.assertTrue(params['wave_gap'])
            for hero in ('duke','queen'):
                x,y=plan[hero]
                self.assertTrue(self.env.deploy_cells[y*50+x])
            independent+=plan['queen_aim']!=plan['quake']
        self.assertGreater(independent,0)

    def test_private_rollout_uses_geometry_without_altering_layout(self):
        concept,params,_,plan=next(strategic_search.pairs(self.layout,1,601))
        before=list(self.layout.openings)
        row=strategic_search.single_rollout(self.env,self.layout,params,plan,1)
        self.assertEqual(self.layout.openings,before)
        self.assertTrue(row['privileged'])
        self.assertFalse(row['rejected'])
        moves=row['moves']
        duke=next(x for x in moves if x[1]=='Dragon Duke')
        queen=next(x for x in moves if x[1]=='Archer Queen')
        hound=next(x for x in moves if x[1]=='Ice Hound')
        self.assertEqual(tuple(duke[2:]),plan['duke'])
        self.assertEqual(tuple(queen[2:]),plan['queen'])
        self.assertEqual(tuple(hound[2:]),self.layout.edges[params['entry_slot']])
        warden=next(x for x in moves if x[1]=='Grand Warden')
        balloons=[x for x in moves if x[1]=='Balloon Squad']
        self.assertGreaterEqual(warden[0],balloons[1][0])

    def test_exploration_matched_count_and_report(self):
        args=SimpleNamespace(per_concept=1,seed=601,workers=2)
        def fight(env,layout,params,plan,seed):
            return dict(seed=seed,stars=2,destruction=78+seed%2,tick=900,
                        actions=[],moves=[],rejected=[],privileged=True)
        with tempfile.TemporaryDirectory() as dest, patch.object(strategic_search,'single_rollout',side_effect=fight):
            folder=Path(dest)
            rows,stats=strategic_search.exploration(self.env,self.layout,args,folder)
            self.assertEqual(len(rows),12)
            self.assertEqual(stats['paired']['coupled_win'],6)
            self.assertEqual(len((folder/'exploration.jsonl').read_text().splitlines()),12)

    def test_exploitation_verifies_before_admission(self):
        env=self.env
        cell=int(env.deploy_cells.nonzero()[0][0])
        cmds=[(0,2,cell),(70,13,23),(140,6,cell),(210,9,cell)]
        actions=phase_search.compile_actions(cmds)
        parent=dict(candidate_id='parent',valid=True,stars=2,destruction=70,tick=900,
                    actions=actions,moves=[],remaining=[],rejected=[])
        cases={}
        def propose(env,row,rng,phase,operator,count):
            index=phase_search.PHASES.index(phase)
            changed=list(cmds)
            t,c,v=changed[index]
            changed[index]=(t,c,v+1)
            proposed=phase_search.compile_actions(changed)
            cases[proposed]=phase
            return proposed,dict(kind=operator,phase=phase)
        def batch(engine,env,jobs):
            for row in jobs:
                row['batch']=dict(status=0,pendingCommands=0,stars=3 if row['phase']=='opening' else 2,
                                  destruction=100 if row['phase']=='opening' else 80,finalTick=11250)
        def live(env,actions,trace=None):
            if tuple(actions)==parent['actions']:
                return dict(parent)
            phase=cases[tuple(actions)]
            if phase=='opening':
                return dict(valid=False,invalid_card='test',invalid_tick=0)
            return dict(parent,actions=actions,destruction=80)
        args=SimpleNamespace(seed=1,batch_per_phase=1,verify_per_group=1)
        with tempfile.TemporaryDirectory() as dest, patch.object(phase_search,'mutate',side_effect=propose), \
                patch.object(strategic_search,'batch_candidates',side_effect=batch), patch.object(replay_search,'execute',side_effect=live), \
                patch.object(multi3,'save_best'):
            report=strategic_search.exploit(None,env,[('test',parent)],set(),args,Path(dest))
            self.assertEqual(report['verified'],3)
            self.assertEqual(report['invalid_verified'],1)
            self.assertEqual(report['best'],[2,80])
            self.assertEqual(report['verified_triples'],0)
            logged=json.loads((Path(dest)/'refinement.json').read_text())
            self.assertEqual(len(logged),3)
            self.assertFalse(logged[0]['live']['valid'])


if __name__=='__main__':
    unittest.main()
