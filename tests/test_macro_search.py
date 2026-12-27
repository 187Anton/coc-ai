import unittest
from unittest.mock import patch
from copy import copy

from support import fixture
import multi3
import phase_search
import replay_search
import macro_search


class MacroTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        multi3.torch.set_num_threads(1)
        cls.env,cls.layout=fixture('Base15')

    def make_row(self,edge,entry,start=160):
        env=self.env
        cards={c['name']:i for i,c in enumerate(env.cards)}
        cmds=[(0,cards['Dragon Duke'],edge),(6,cards['Archer Queen'],edge),
              (12,cards['Earthquake'],1000),(start+18,cards['Ice Hound'],entry),
              (start+24,cards['Balloon Squad'],entry),
              (start+30,cards['Balloon Squad'],entry),
              (start+36,cards['Grand Warden'],entry)]
        return dict(actions=phase_search.compile_actions(cmds),valid=True,privileged=True,stars=2,
                    destruction=85,tick=1000,remaining=[],moves=[],rejected=[],candidate_id='root')

    def test_explicit_horizon_does_not_change_default(self):
        env=copy(self.env)
        try:
            env.reset()
            with patch.object(env,'_nothing_left',return_value=True):
                env.step((0,0))
            self.assertTrue(env.done)
            env.reset()
            env.full_horizon=True
            with patch.object(env,'_nothing_left',return_value=True):
                env.step((0,0))
            self.assertFalse(env.done)
        finally:
            env.close()

    def test_splice_preserves_opening_and_donor_wave(self):
        env=self.env
        cells=env.deploy_cells.nonzero()[0]
        a,b=int(cells[0]),int(cells[-1])
        parent=self.make_row(a,a)
        donor=self.make_row(b,b,192)
        actions=macro_search.splice(env,parent,donor)
        self.assertIsNotNone(actions)
        prefix=macro_search.prefix_of(env,parent)
        tail=macro_search.prefix_of(env,donor)
        result=phase_search.effective(actions,env.cards)
        self.assertEqual(result[:3],phase_search.effective(prefix['actions'],env.cards))
        expected=[(t-tail['tick']+prefix['tick'],c,cell) for t,c,cell in phase_search.effective(donor['actions'],env.cards)
                  if t>=tail['tick']]
        self.assertEqual(result[3:],tuple(expected))

    def test_restore_keeps_actual_prefix_inventory(self):
        env=copy(self.env)
        try:
            edge=int(env.deploy_cells.nonzero()[0][0])
            root=self.make_row(edge,edge)
            prefix=macro_search.prefix_of(env,root)
            macro_search.play_prefix(env,prefix)
            policy=macro_search.restore_controller(env,self.layout,prefix,(edge%50,edge//50),macro_search.PROFILES[0])
            self.assertEqual(policy.used['Archer Queen'],1)
            self.assertEqual(policy.last['Dragon Duke'],0.)
            self.assertEqual(policy.start,prefix['tick']*.016)
            self.assertEqual(policy.used.get('Grand Warden',0),0)
        finally:
            env.close()

    def test_adaptive_branch_smoke_matches_canonical_score(self):
        env=copy(self.env)
        env.full_horizon=True
        edge=int(env.deploy_cells.nonzero()[0][0])
        root=self.make_row(edge,edge)
        prefix=macro_search.prefix_of(env,root)
        row=macro_search.adaptive_branch(env,self.layout,prefix,(edge%50,edge//50),macro_search.PROFILES[0])
        self.assertTrue(row['valid'],row)
        actual=replay_search.execute(env,row['actions'])
        self.assertEqual(macro_search.score(row),macro_search.score(actual))
        planned=phase_search.effective(prefix['actions'],env.cards)
        self.assertEqual(phase_search.effective(row['actions'],env.cards)[:len(planned)],planned)


if __name__=='__main__':
    unittest.main()
