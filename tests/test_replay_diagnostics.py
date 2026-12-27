import io
import unittest
from unittest.mock import patch

from support import fixture
import multi3
import replay_search
import phase_ablation
import candidate_benchmark
import phase_search


class ReplayDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        multi3.torch.set_num_threads(1)
        cls.env,_=fixture('Base08')
        cls.cards=cls.env.cards
        cls.cell=int(cls.env.deploy_cells.nonzero()[0][0])

    def chain(self):
        commands=[(0,2,self.cell),(70,13,23),(140,3,self.cell),
                  (210,6,self.cell),(280,18,0),(350,15,34),
                  (420,9,self.cell)]
        def row(seed,parent,states,edits,score):
            return dict(seed=seed,parent_seed=parent,valid=True,stars=score[0],
                        destruction=score[1],tick=1000,actions=phase_search.compile_actions(states),
                        mutation=dict(kind='position',edits=edits) if edits else None)
        root=row(401,None,commands,[],(2,78))
        first=dict(index=5,card='Overgrowth',before=commands[5],after=(350,15,35))
        commands[5]=first['after']
        child=row(-8,401,commands,[first],(2,82))
        second=dict(index=1,card='Earthquake',before=commands[1],after=(70,13,24))
        third=dict(index=2,card='Queen',before=commands[2],after=(140,3,self.cell+1))
        commands[1],commands[2]=second['after'],third['after']
        triple=row(-40,-8,commands,[second,third],(3,100))
        return [root,child,triple]

    def test_factorial_all_subsets_and_checkpoints(self):
        chain=self.chain()
        self.assertEqual(phase_ablation.lineage(chain[:1],chain[1:]),chain)
        edits,variants=phase_ablation.factorial_plan(chain,self.cards)
        self.assertEqual(len(edits),3)
        self.assertEqual([x['mask'] for x in variants],list(range(8)))
        self.assertEqual([x['mask'] for x in variants if x['expected']],[0,1,7])
        self.assertEqual(len({phase_search.effective(x['actions'],self.cards) for x in variants}),8)
        self.assertEqual(phase_search.effective(variants[7]['actions'],self.cards),phase_search.effective(chain[-1]['actions'],self.cards))

    def test_factorial_rejects_nonmatching_lineage(self):
        chain=self.chain()
        chain[-1]['actions']=chain[0]['actions']
        with self.assertRaises(ValueError):
            phase_ablation.factorial_plan(chain,self.cards)

    def test_factorial_report_and_paired_deltas(self):
        chain=self.chain()
        _,variants=phase_ablation.factorial_plan(chain,self.cards)
        scores={tuple(x['actions']):x['expected'] or chain[0] for x in variants}
        def replay(env,actions,trace):
            return {k:scores[tuple(actions)][k] for k in ('valid','stars','destruction','tick')}
        out=io.StringIO()
        with patch.object(replay_search,'execute',side_effect=replay):
            result=phase_ablation.analyze(self.env,chain,out)
        self.assertTrue(result['reference_match'])
        self.assertEqual(result['cases'],8)
        self.assertEqual(len(result['effects'][0]['paired_effects']),4)
        self.assertEqual(len(out.getvalue().splitlines()),8)

    def test_controls_compile_and_static_invalid_reference(self):
        root=self.chain()[0]
        jobs=candidate_benchmark.controls(self.env,root)
        by_kind={x['kind']:x for x in jobs}
        invalid=by_kind['illegal_placement']['actions']
        self.assertIsNotNone(candidate_benchmark.document(self.env,invalid))
        trace={}
        self.assertFalse(replay_search.execute(self.env,invalid,trace=trace)['valid'])
        for kind in ('ability_before_deploy','inventory_overdraw'):
            with self.assertRaises(candidate_benchmark.MessageError):
                candidate_benchmark.document(self.env,by_kind[kind]['actions'])

    def test_raw_batch_success_is_not_legality(self):
        job=dict(actions=self.chain()[0]['actions'])
        live=dict(result={'valid':False},execution_trace={'executed_actions':[]})
        raw=dict(status=0,pendingCommands=0,stars=2,destruction=78,finalTick=11250)
        row=candidate_benchmark.compare(job,live,raw,None,self.cards)
        self.assertTrue(row['false_accept'])
        self.assertIsNone(row['score_equal'])
        self.assertEqual(candidate_benchmark.metrics([row])['false_accepts'],1)

    def test_fresh_excludes_previous_keys(self):
        roots=self.chain()[:1]
        roots[0]['remaining']=[dict(position=(24,24))]
        jobs,_=candidate_benchmark.fresh_candidates(self.env,roots,set(),123,1)
        keys={phase_search.effective(j['actions'],self.cards) for j in jobs}
        self.assertTrue(keys)
        self.assertEqual(len(keys),len(jobs))
        more,_=candidate_benchmark.fresh_candidates(self.env,roots,keys,123,1)
        self.assertFalse(keys & {phase_search.effective(j['actions'],self.cards) for j in more})


if __name__=='__main__':
    unittest.main()
