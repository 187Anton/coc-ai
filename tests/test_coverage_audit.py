import json
from pathlib import Path
import tempfile
import unittest

import support  # noqa: F401  (sets the import paths)
from coverage_audit import audit


class CoverageTest(unittest.TestCase):
    def test_only_saved_training_replays_of_same_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def run(name, engine='abc', status='completed', split='training'):
                folder = root / name
                folder.mkdir()
                (folder / 'summary.json').write_text(json.dumps(dict(
                    status=status, split=split, privileged=True, engine=engine,
                    evaluation='native_full_horizon', bases={'Base08': {}, 'Base20': {}})))
                return folder
            def save(folder, base, sub, moves, score=(3, 100), replay=True):
                dst = folder / base / sub
                dst.mkdir(parents=True)
                (dst / 'best.json').write_text(json.dumps(dict(privileged=True, valid=True,
                    rejected=[], moves=moves, stars=score[0], destruction=score[1])))
                if replay:
                    (dst / 'best_replay.json').write_text('{}')
            a = run('a')
            b = run('b')
            save(a, 'Base08', 'one', [[1, 2, 3]])
            save(b, 'Base08', 'copy', [[1, 2, 3]])
            save(b, 'Base08', 'different', [[1, 2, 4]])
            save(b, 'Base08', 'missing', [[1, 2, 5]], replay=False)
            save(b, 'Base20', 'reserved', [[1, 2, 3]])
            save(run('old', engine='old'), 'Base08', 'old', [[1, 2, 6]])
            save(run('failed', status='failed'), 'Base08', 'failed', [[1, 2, 7]])
            result = audit(root, 'abc')
            self.assertEqual(result['bases']['Base08']['triple_sequences'], 2)
            self.assertEqual(result['bases']['Base08']['saved_replays'], 3)
            self.assertEqual(result['bases']['Base08']['best_full_horizon'], [3, 100])
            self.assertEqual(result['bases_with_triples'], 1)
            self.assertNotIn('Base20', result['bases'])
            self.assertEqual(len(result['warnings']), 1)
            self.assertNotIn('Base08', result['suggested_new_search_bases'])
