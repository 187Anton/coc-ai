import random
import unittest
from unittest.mock import patch
from collections import Counter

import elite_refine as e
from test_multi3 import fixture


class EliteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e.r.m.torch.set_num_threads(1)
        cls.env,_=fixture('Base15')

    def test_patch_preserves_disjoint_edit_and_rejects_conflict(self):
        base=((0,3,20),(6,4,50),(12,5,80))
        changed=((0,3,25),(6,4,50),(12,5,80))
        current=((0,3,20),(6,4,52),(12,5,80))
        self.assertEqual(e.compatible_patch(base,changed,current),
                         ((0,3,25),(6,4,52),(12,5,80)))
        self.assertIsNone(e.compatible_patch(base,changed,((0,3,26),*current[1:])))
        self.assertIsNone(e.compatible_patch(base,changed,((16,3,20),*current[1:])))
        self.assertIsNone(e.compatible_patch(base,changed,current[:-1]))

    def test_beam_prefers_diverse_unexpanded_and_deduplicates(self):
        env=self.env
        def row(i,damage,entry):
            return dict(candidate_id=str(i),actions=[(13,i)],moves=[[0,'Ice Hound',entry,0]],
                        remaining=[],rejected=[],stars=2,destruction=damage,tick=1000)
        rows=[row(1,93,0),row(2,92,1),row(3,88,10),row(1,93,0)]
        result=e.beam_parents(env,rows,set(),2)
        self.assertEqual([x['candidate_id'] for x in result],['1','3'])
        result=e.beam_parents(env,rows,{e.command_key(env,rows[0])},2)
        self.assertEqual([x['candidate_id'] for x in result],['2','3'])

    def test_local_guided_and_control_balanced(self):
        def proposals(env,parent,trace,category,guided,rng):
            return [(1,[(13,1)],dict(kind='test'))]
        with patch.object(e.q,'proposals',proposals):
            result=list(e.local_proposals(None,None,None,random.Random(1)))
        self.assertEqual(Counter(x[1]['guide'] for x in result),{True:4,False:4})
        self.assertEqual(len({x[1]['category'] for x in result}),4)

    def test_wave_preserves_warden_guard_and_command_times(self):
        env=self.env
        names={c['name']:i for i,c in enumerate(env.cards)}
        cell=int(env.deploy_cells.nonzero()[0][0])
        cmds=tuple((6*i,names[name],cell) for i,name in enumerate(
            ('Ice Hound','Balloon Squad','Balloon Squad','Grand Warden','Balloon Squad')))
        parent=dict(actions=e.p.compile_actions(cmds))
        rows=list(e.wave_proposals(env,parent))
        self.assertTrue(rows)
        for actions,mutation in rows:
            after=e.command_key(env,dict(actions=actions))
            self.assertEqual([x[:2] for x in cmds],[x[:2] for x in after])
            self.assertTrue(e.p.warden_guard(cmds,after,env.cards))
            if mutation['kind']=='split':
                self.assertEqual(after[3],cmds[3])


if __name__=='__main__':
    unittest.main()
