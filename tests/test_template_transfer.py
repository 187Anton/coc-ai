import json
import unittest

from support import fixture
import multi3
import phase_search
import template_transfer


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        multi3.torch.set_num_threads(1)
        cls.env,_=fixture('Base15')

    def test_orientations_unique_and_distance_preserving(self):
        points={template_transfer.transform((5,11),i) for i in range(8)}
        self.assertEqual(len(points),8)
        for i in range(8):
            self.assertAlmostEqual(template_transfer.dist(template_transfer.transform((5,11),i),template_transfer.transform((8,15),i)),5)

    def test_human_templates_compile_with_installed_army(self):
        for name in ('anton_video_attack.json','base03.json'):
            doc=json.loads((multi3.REPO/'data'/'attacks'/name).read_text())
            commands=template_transfer.human_commands(self.env,doc)
            self.assertEqual(len(commands),len(doc['actions']))
            self.assertTrue(template_transfer.tail_of(self.env,commands))
            self.assertTrue(all(b[0]-a[0]>=template_transfer.PLACE_TICKS for a,b in zip(commands,commands[1:])))

    def test_transfer_preserves_prefix_and_relative_times(self):
        env=self.env
        names={c['name']:i for i,c in enumerate(env.cards)}
        edge=int(env.deploy_cells.nonzero()[0][0])
        cmds=[(0,names['Dragon Duke'],edge),(6,names['Ice Hound'],edge),
              (12,names['Balloon Squad'],edge),(18,names['Grand Warden'],edge),
              (24,names['Haste'],1000)]
        parent=dict(actions=phase_search.compile_actions(cmds))
        donor=template_transfer.flatten(env,parent['actions'])
        actions,edit=template_transfer.transfer(env,parent,donor,0,True)
        actual=phase_search.effective(actions,env.cards)
        self.assertEqual(actual,tuple(cmds))
        self.assertEqual(edit['offset'],(0,0))
        self.assertIsNone(template_transfer.transfer(env,parent,donor,1,True))


    def test_inventory_reconciliation_explicitly_removes_spent_poison(self):
        names={c['name']:i for i,c in enumerate(self.env.cards)}
        poison=names['Poison']
        hound=names['Ice Hound']
        squad=names['Balloon Squad']
        prefix=[(0,poison,1000)]
        suffix=[(6,hound,1),(12,poison,1000),(18,squad,1)]
        kept,dropped,drift=template_transfer.reconcile_tail(self.env,prefix,suffix)
        self.assertEqual(dropped,[dict(tick=12,card='Poison')])
        self.assertEqual([x[1] for x in kept],[hound,squad])
        self.assertIsNotNone(phase_search.compile_actions(prefix+kept))
        self.assertLessEqual(drift,8)
        self.assertIsNone(template_transfer.reconcile_tail(self.env,[(0,hound,1)],suffix))

if __name__=='__main__':
    unittest.main()
