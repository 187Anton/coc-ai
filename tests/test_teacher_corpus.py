import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import support  # noqa: F401  (sets the import paths)
import teacher_corpus as corpus
import replay_search as replay


def row(seed, parent=None, *, stars=3, damage=100, entry=10, tick=1000, variant=0):
    return dict(
        seed=seed,
        parent_seed=parent,
        valid=True,
        privileged=True,
        stars=stars,
        destruction=damage,
        tick=tick,
        rejected=[],
        actions=[[2, entry], [3, variant]],
        moves=[
            [0, 'Dragon Duke', 1, 1],
            [6, 'Archer Queen', 2, 2],
            [12, 'Ice Hound', entry, entry],
            [18, 'Balloon Squad', variant, 2],
        ],
    )


class TeacherTests(unittest.TestCase):
    def test_select_diverse_parents(self):
        rows = [row(1, entry=10, variant=1), row(2, entry=10, variant=2), row(3, entry=20, stars=2, damage=90)]
        self.assertEqual([r['seed'] for r in replay.initial_parents(rows, 2)], [1, 2])
        self.assertEqual([r['seed'] for r in replay.initial_parents(rows, 2, diverse=True)], [1, 3])

    def test_legacy_lineage_and_family_limits(self):
        parents = [row(1, stars=2, damage=97), row(2, stars=2, damage=95, entry=20)]
        trials = [row(-1, 1, variant=1), row(-2, -1, variant=2), row(-3, 2, entry=20, variant=3)]
        roots, root_of, seen = corpus.lineage(parents, trials)
        self.assertEqual(root_of[-2], 1)
        self.assertEqual(corpus.first_triple(-2, seen), -1)
        choices = [
            dict(
                r,
                base='Base07',
                run='x',
                family=replay.root_family(roots[root_of[r['seed']]]),
                root_seed=root_of[r['seed']],
                first_triple_seed=corpus.first_triple(r['seed'], seen),
            )
            for r in trials
        ]
        selected, stats = corpus.select(choices, 1, 12)
        self.assertEqual(len(selected), 2)
        self.assertEqual(stats['Base07']['families'], 2)
        self.assertEqual(stats['Base07']['first_triple_lineages'], 2)
        with self.assertRaises(ValueError):
            corpus.lineage(parents, [row(-7, -99)])

    def test_collect_verified_only(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            run = root / 'run'
            base = run / 'Base07'
            base.mkdir(parents=True)
            parent = row(1, stars=2, damage=97)
            child = row(-1, 1, variant=1)
            (base / 'parents.json').write_text(json.dumps([parent]))
            (base / 'trials.json').write_text(json.dumps([child]))
            verified = base / 'verified_triples' / '-1'
            verified.mkdir(parents=True)
            (verified / 'best.json').write_text(json.dumps(child))
            (verified / 'best_replay.json').write_text('{}')
            manifest = dict(
                status='completed',
                privileged=True,
                split='training',
                engine='engine1',
                bases={'Base07': dict(verified_triple_seeds=[-1], verified_distinct_triples=1)},
            )
            (run / 'summary.json').write_text(json.dumps(manifest))
            result = corpus.collect([run], root / 'dataset', 'engine1')
            self.assertEqual(result['selected'], 1)
            item = json.loads((root / 'dataset' / 'examples.jsonl').read_text())
            self.assertTrue(item['privileged'])
            self.assertNotIn('moves', item)
            self.assertEqual(item['root_seed'], 1)
            with self.assertRaises(ValueError):
                list(corpus.candidates(run, 'other'))
            (verified / 'best.json').write_text(json.dumps(dict(child, destruction=99)))
            with self.assertRaises(ValueError):
                list(corpus.candidates(run, 'engine1'))
