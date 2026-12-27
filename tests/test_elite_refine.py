import random
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from collections import Counter

from support import fixture
import multi3
import phase_search
import replay_search
import route_refine
import strategic_search
import elite_refine


class EliteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        multi3.torch.set_num_threads(1)
        cls.env,_=fixture('Base15')

    def test_patch_preserves_disjoint_edit_and_rejects_conflict(self):
        base=((0,3,20),(6,4,50),(12,5,80))
        changed=((0,3,25),(6,4,50),(12,5,80))
        current=((0,3,20),(6,4,52),(12,5,80))
        self.assertEqual(elite_refine.compatible_patch(base,changed,current),
                         ((0,3,25),(6,4,52),(12,5,80)))
        self.assertIsNone(elite_refine.compatible_patch(base,changed,((0,3,26),*current[1:])))
        self.assertIsNone(elite_refine.compatible_patch(base,changed,((16,3,20),*current[1:])))
        self.assertIsNone(elite_refine.compatible_patch(base,changed,current[:-1]))

    def test_beam_prefers_diverse_unexpanded_and_deduplicates(self):
        env=self.env
        def row(i,damage,entry):
            return dict(candidate_id=str(i),actions=[(13,i)],moves=[[0,'Ice Hound',entry,0]],
                        remaining=[],rejected=[],stars=2,destruction=damage,tick=1000)
        rows=[row(1,93,0),row(2,92,1),row(3,88,10),row(1,93,0)]
        result=elite_refine.beam_parents(env,rows,set(),2)
        self.assertEqual([x['candidate_id'] for x in result],['1','3'])
        result=elite_refine.beam_parents(env,rows,{elite_refine.command_key(env,rows[0])},2)
        self.assertEqual([x['candidate_id'] for x in result],['2','3'])

    def test_local_guided_and_control_balanced(self):
        def proposals(env,parent,trace,category,guided,rng):
            return [(1,[(13,1)],dict(kind='test'))]
        with patch.object(route_refine,'proposals',proposals):
            result=list(elite_refine.local_proposals(None,None,None,random.Random(1)))
        self.assertEqual(Counter(x[1]['guide'] for x in result),{True:4,False:4})
        self.assertEqual(len({x[1]['category'] for x in result}),4)

    def test_wave_preserves_warden_guard_and_command_times(self):
        env=self.env
        names={c['name']:i for i,c in enumerate(env.cards)}
        cell=int(env.deploy_cells.nonzero()[0][0])
        cmds=tuple((6*i,names[name],cell) for i,name in enumerate(
            ('Ice Hound','Balloon Squad','Balloon Squad','Grand Warden','Balloon Squad')))
        parent=dict(actions=phase_search.compile_actions(cmds))
        rows=list(elite_refine.wave_proposals(env,parent))
        self.assertTrue(rows)
        for actions,mutation in rows:
            after=elite_refine.command_key(env,dict(actions=actions))
            self.assertEqual([x[:2] for x in cmds],[x[:2] for x in after])
            self.assertTrue(phase_search.warden_guard(cmds,after,env.cards))
            if mutation['kind']=='split':
                self.assertEqual(after[3],cmds[3])


    def test_batch_mismatch_evaluates_all_and_disables_future_screening(self):
        env=self.env
        parents=[dict(stars=2,destruction=88,tick=1000)]
        args=SimpleNamespace(verify=1,workers=2)
        screening=dict(enabled=True)
        jobs=[dict(id=str(i),parent=0,category='local') for i in range(3)]
        calls=[]
        def batch(native,env,rows):
            rows[0]['batch']=dict(stars=3,destruction=100,finalTick=1000,status=0,pendingCommands=0)
            rows[1]['batch']=dict(stars=2,destruction=90,finalTick=1000,status=0,pendingCommands=0)
            rows[2]['compile_error']='static placement mask'
        def live(env,row,parent):
            calls.append(row['id'])
            row.update(live=dict(valid=True,stars=2,destruction=93,tick=1000),
                       live_verified=True,score_equal=False if row['id']=='0' else None)
        with tempfile.TemporaryDirectory() as d, \
                patch.object(strategic_search,'batch_candidates',batch), \
                patch.object(elite_refine,'evaluate_live',live), \
                patch.object(elite_refine,'diagnose_mismatch',return_value=dict(repeat_matches=True)):
            _,_,mode=elite_refine.evaluate_round(None,env,jobs,parents,args,screening,Path(d)/'first.json')
            self.assertEqual(mode,'fallback_live')
            self.assertFalse(screening['enabled'])
            self.assertEqual(Counter(calls),{'0':1,'1':1,'2':1})
            self.assertTrue(all(j['live_verified'] for j in jobs))
            self.assertFalse(jobs[0]['score_equal'])
            with patch.object(strategic_search,'batch_candidates',side_effect=AssertionError('batch disabled')):
                next_jobs=[dict(id='new',parent=0,category='local')]
                _,_,mode=elite_refine.evaluate_round(None,env,next_jobs,parents,args,screening,Path(d)/'next.json')
            self.assertEqual(mode,'live_only')
            self.assertEqual(calls.count('new'),1)

    def test_nondeterministic_live_replay_still_aborts(self):
        env=self.env
        args=SimpleNamespace(verify=1,workers=1)
        screening=dict(enabled=True)
        jobs=[dict(id='bad',parent=0,category='local')]
        parent=dict(stars=2,destruction=88,tick=1000)
        def batch(native,env,rows):
            rows[0]['batch']=dict(stars=3,destruction=100,finalTick=1000,status=0,pendingCommands=0)
        def live(env,row,parent):
            row.update(live=dict(valid=True,stars=2,destruction=93,tick=1000),
                       live_verified=True,score_equal=False)
        with tempfile.TemporaryDirectory() as d, \
                patch.object(strategic_search,'batch_candidates',batch), \
                patch.object(elite_refine,'evaluate_live',live), \
                patch.object(elite_refine,'diagnose_mismatch',return_value=dict(repeat_matches=False)):
            with self.assertRaisesRegex(RuntimeError,'non-deterministic'):
                elite_refine.evaluate_round(None,env,jobs,[parent],args,screening,Path(d)/'bad.json')

    def test_evaluate_live_records_mismatch_and_execution_counts(self):
        env=self.env
        actions=[(13,100)]
        row=dict(actions=actions,batch=dict(stars=3,destruction=100,finalTick=900,status=0,pendingCommands=0))
        def execute(env,actions,trace):
            trace['executed_actions']=actions
            return dict(valid=True,stars=2,destruction=93,tick=1000,actions=actions)
        with patch.object(replay_search,'execute',execute):
            elite_refine.evaluate_live(env,row,dict(stars=2,destruction=88,tick=1000))
        self.assertTrue(row['live_verified'])
        self.assertTrue(row['executed_all'])
        self.assertFalse(row['score_equal'])
        self.assertEqual(row['delta']['destruction'],5)

if __name__=='__main__':
    unittest.main()
