import random
import tempfile
from pathlib import Path
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from support import fixture
import multi3
import replay_search
import phase_search
import replay_benchmark


class PhaseSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        multi3.torch.set_num_threads(1)
        cls.env,_=fixture('Base08')
        cls.cards=cls.env.cards

    def test_effective_key_and_canonical(self):
        actions=[(0,0)]*4+[(18,9),(1,0),(6,3),(0,0)]
        other=[(1,0),(18,0),(1,0),(6,3)]
        self.assertEqual(phase_search.effective(actions,self.cards),phase_search.effective(other,self.cards))
        self.assertEqual(phase_search.compile_actions(phase_search.effective(actions,self.cards)),tuple(other))
        self.assertIsNone(phase_search.compile_actions([(0,2,3),(5,3,4)]))
        self.assertIsNone(phase_search.compile_actions([(1,2,3)]))

    def test_partition_and_warden(self):
        commands=[(0,2,0),(70,13,23),(140,7,0),(146,6,0),(152,5,0),
                  (158,6,0),(164,6,0),(170,9,0)]
        self.assertEqual(phase_search.partition(commands,self.cards),
                         ['opening','opening','main','main','main','main','cleanup','cleanup'])
        changed=list(commands)
        changed[4]=(152,5,2499)
        self.assertFalse(phase_search.warden_guard(commands,changed,self.cards))

    def test_single_and_coordinated_mutations(self):
        env=self.env
        cell=int(env.deploy_cells.nonzero()[0][0])
        cmds=[(0,2,cell),(70,13,23),(140,7,cell),(210,6,cell),(280,5,cell),
              (350,6,cell),(420,6,cell),(490,9,cell),(560,10,cell)]
        parent=dict(actions=phase_search.compile_actions(cmds),remaining=[dict(position=(24,24))])
        rng=random.Random(3)
        for phase in phase_search.PHASES:
            for count in (1,2):
                result=next(x for x in (phase_search.mutate(env,parent,rng,phase,'position',count)
                    for _ in range(500)) if x)
                actions,meta=result
                self.assertEqual(len(meta['edits']),count)
                self.assertEqual(phase_search.changes(parent['actions'],actions,self.cards)['changed_commands'],count)
                self.assertEqual(meta['phase'],phase)
                self.assertNotEqual(phase_search.effective(actions,self.cards),phase_search.effective(parent['actions'],self.cards))


    def test_budget_and_duplicate_skip(self):
        env=self.env
        cell=int(env.deploy_cells.nonzero()[0][0])
        cmds=[(0,2,cell),(70,13,23),(140,7,cell),(210,6,cell),(280,5,cell),
              (350,6,cell),(420,6,cell),(490,9,cell),(560,10,cell)]
        roots=[]
        for i in range(4):
            script=list(cmds)
            script[1]=(70,13,23+i)
            roots.append(dict(seed=i+1,root_seed=i+1,stars=2,destruction=70,tick=900,
                actions=phase_search.compile_actions(script), moves=[],remaining=[dict(position=(24,24),hp=1,defense=True)],
                rejected=[],valid=True))
        def evaluate(env, actions, trace):
            return dict(valid=True, stars=2,destruction=69,tick=900,actions=actions,
                        moves=[[t,env.cards[c]['name'],v%50,v//50] for t,c,v in phase_search.effective(actions,env.cards)],
                        remaining=roots[0]['remaining'],rejected=[])
        args=SimpleNamespace(seed=403,per_phase=12,max_proposals=500)
        with tempfile.TemporaryDirectory() as dest, patch.object(replay_search,'execute',side_effect=evaluate), \
                patch.object(multi3,'save_best'):
            folder=Path(dest)/'arm'
            report=phase_search.run_arm(env,roots,'phased_coordinated',args,folder,'test')
            rows=[json.loads(line) for line in (folder/'trials.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),report['simulations'])
            self.assertEqual(len(rows),len({x['candidate_hash'] for x in rows}))
            for phase in phase_search.PHASES:
                self.assertEqual(sum(x['allocated_phase']==phase for x in rows)+
                    sum(v for k,v in report['counts'].items() if k.startswith('shortfall:'+phase+':')),12)
            self.assertTrue(any(x['mutation']['coordinated'] for x in rows))
            self.assertTrue(all(x['delta']['destruction']==-1 for x in rows))

    def test_batch_compiles_same_native_commands(self):
        env=self.env
        cell=int(env.deploy_cells.nonzero()[0][0])
        actions=[(2,cell),(1,0),(13,100),(0,0),(18,0)]
        doc=replay_benchmark.document(env,actions,1000)
        self.assertEqual(doc['end_tick'],1000)
        battle=multi3.LaloEnv(env.engine,env.setup)
        battle.reset()
        try:
            for action in actions:
                battle.step(action)
            self.assertEqual(doc['cmd'],battle.battle.document['cmd'])
        finally:
            battle.close()


if __name__=='__main__':
    unittest.main()
