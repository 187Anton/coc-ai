import random
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from support import fixture
import multi3
import phase_search
import replay_search
import strategic_search
import route_refine
from lalo_env import ABILITY_NAME


def actor(i,x,y,target=1,hp=100,kind=4_000_005):
    return dict(id=i,x=x,y=y,target=target,hp=hp,max_hp=100,data_id=kind,team=0)


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        multi3.torch.set_num_threads(1)
        cls.env,_=fixture('Base08')

    def test_observed_targets_groups_and_losses(self):
        frames=[
            dict(tick=0,destruction=0,alive=[1,2],actors=[actor(1,0,0),actor(2,2,0),actor(3,3,0,kind=28_000_002)]),
            dict(tick=64,destruction=10,alive=[2],actors=[actor(1,1,0,target=2,hp=60),actor(2,8,0)]),
            dict(tick=128,destruction=20,alive=[2],actors=[actor(1,4,0,target=2,hp=40),actor(2,5,0)]),
            dict(tick=192,destruction=30,alive=[2],actors=[actor(1,4,0,target=2,hp=40)])]
        result=route_refine.telemetry(frames,{1:dict(name='Tower'),2:dict(name='Hall')})
        self.assertEqual(len(result['retargets']),1)
        self.assertEqual(result['retargets'][0]['after'],2)
        self.assertEqual(len(result['split_samples']),1)
        self.assertEqual(len(result['merge_samples']),1)
        self.assertEqual(result['tracks']['1']['hp_drop'],60)
        self.assertTrue(any(x['disappeared']==[2] for x in result['loss_windows']))
        self.assertEqual(result['observed_destroyed'][0]['id'],1)
        self.assertEqual(result['last_balloon_tick'],192)

    def test_observer_does_not_change_replay(self):
        env=self.env
        cell=int(env.deploy_cells.nonzero()[0][0])
        actions=[(2,cell),(1,0),(13,100),(0,0),(18,0)]
        a=replay_search.execute(env,actions)
        captured=[]
        b=replay_search.execute(env,actions,observer=lambda e,action:captured.append((e.battle.tick,action)))
        self.assertEqual(a,b)
        self.assertEqual(captured[0],(0,(2,cell)))
        self.assertIsNone(captured[-1][1])
        self.assertEqual(captured[-1][0],b['tick'])

    def test_ability_swap_after_deploy_only(self):
        env=self.env
        by_name={c['name']:i for i,c in enumerate(env.cards)}
        names=['Freeze','Grand Warden','Haste',ABILITY_NAME.format('Grand Warden'),'Overgrowth','Archer Queen']
        cmds=[(i*70,by_name[name],0) for i,name in enumerate(names)]
        self.assertEqual(route_refine.ability_swaps(cmds,env.cards,3),[2,4])

    def test_trajectory_guided_haste_and_local_control(self):
        env=self.env
        by_name={c['name']:i for i,c in enumerate(env.cards)}
        cmds=[(0,by_name['Haste'],20*50+20)]
        parent=dict(actions=phase_search.compile_actions(cmds),remaining=[])
        frame=dict(tick=0,actors=[actor(1,25,25),actor(2,25,24),actor(3,26,25)],alive=[])
        trace=SimpleNamespace(by_tick={0:frame},frames=[frame])
        guided=route_refine.proposals(env,parent,trace,'spell_position',True,random.Random(1))
        control=route_refine.proposals(env,parent,trace,'spell_position',False,random.Random(1))
        self.assertTrue(guided)
        self.assertTrue(control)
        for _,actions,edit in guided+control:
            self.assertNotEqual(edit['from_cell'],edit['to_cell'])
            self.assertLessEqual(max(abs(edit['to_cell']%50-20),abs(edit['to_cell']//50-20)),6)
            self.assertIsNotNone(phase_search.compile_actions(phase_search.effective(actions,env.cards)))


    def test_coordinated_control_edits_two_slots(self):
        env=self.env
        by_name={c['name']:i for i,c in enumerate(env.cards)}
        edge=int(env.deploy_cells.nonzero()[0][0])
        cmds=[(0,by_name['Archer Queen'],edge),(6,by_name['Haste'],1020)]
        parent=dict(actions=phase_search.compile_actions(cmds),remaining=[])
        candidates=route_refine.proposals(env,parent,None,'coordinated',False,random.Random(1))
        self.assertTrue(candidates)
        for _,actions,edit in candidates:
            after=phase_search.effective(actions,env.cards)
            self.assertEqual(len(edit['indices']),2)
            self.assertEqual(sum(a!=b for a,b in zip(cmds,after)),2)

    def test_cross_arm_batch_deduplication(self):
        env=self.env
        actions=[(13,100)]
        jobs=[dict(id='guided:0',actions=actions),dict(id='control:1',actions=actions)]
        def batch(engine,env,rows):
            self.assertEqual(len(rows),1)
            rows[0]['batch']=dict(stars=2,destruction=78)
        with patch.object(strategic_search,'batch_candidates',batch):
            self.assertEqual(route_refine.batch_unique(None,env,jobs),1)
        self.assertEqual(jobs[1]['batch'],jobs[0]['batch'])
        self.assertEqual(jobs[1]['batch_reused_from'],'guided:0')

if __name__=='__main__':
    unittest.main()
