import unittest
from test_multi3 import fixture
import block_probe as b


class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        b.r.m.torch.set_num_threads(1)
        cls.env,_=fixture('Base15')

    def pair(self):
        env=self.env
        cards={c['name']:i for i,c in enumerate(env.cards)}
        edge=int(env.deploy_cells.nonzero()[0][0])
        cmds=[(0,cards['Dragon Duke'],edge),(6,cards['Ice Hound'],edge),
              (12,cards['Balloon Squad'],edge),(18,cards['Grand Warden'],edge),
              (24,cards['Freeze'],1000),(30,cards['Haste'],1100),
              (36+1024,cards['Minion'],edge)]
        donor=list(cmds)
        donor[4]=(24,cards['Haste'],1200)
        donor[5]=(30,cards['Freeze'],1300)
        def row(commands):
            return dict(actions=b.p.compile_actions(commands),valid=True,stars=2,destruction=88,
                        tick=11250,remaining=[],moves=[],rejected=[],candidate_id='root')
        return row(cmds),row(donor),cmds

    def test_positions_only_preserve_slots_and_other_window(self):
        a,d,cmds=self.pair()
        altered,edit=b.transplant(self.env,a,d,(0,12),'position')
        self.assertEqual(edit['changes'],2)
        out=b.p.effective(altered,self.env.cards)
        self.assertEqual([x[:2] for x in out],[x[:2] for x in cmds])
        self.assertEqual(out[0],cmds[0])
        self.assertEqual(out[-1],cmds[-1])
        self.assertEqual(out[4][2],1300)

    def test_joint_preserves_inventory_and_moves_order(self):
        a,d,cmds=self.pair()
        altered,edit=b.transplant(self.env,a,d,(0,12),'joint')
        out=b.p.effective(altered,self.env.cards)
        self.assertEqual(out[4][1],cmds[5][1])
        self.assertEqual(out[4][2],1200)
        self.assertEqual(out[5][2],1300)
        self.assertEqual(out[-1],cmds[-1])

    def test_select_pair_requires_same_prefix(self):
        a,d,_=self.pair()
        trials=[dict(kind='adaptive',parent=0,id='adaptive:0',live=d,profile=dict(name='x'))]
        pairs=b.select_pairs(self.env,[dict(live=a)],trials,1)
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0]['entry_distance'],0)


if __name__=='__main__':
    unittest.main()
