import gzip
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace

from support import fixture
import multi3
import teacher_observations as teacher
import strength_probe as strength
import lookahead
from game_state import EngineStateProvider
from lalo_tactics import Layout
from test_game_state import fixture as state_fixture


class TeacherObservationTests(unittest.TestCase):
    def test_strict_projection_and_hidden_invariance(self):
        battle = state_fixture()
        public = SimpleNamespace(
            cards=[dict(kind='wait', source=16), dict(kind='hero_ability', source='Archer Queen')],
            _hero_type=lambda h: 28000001,
        )
        state = EngineStateProvider(battle, {}).observe()
        a = teacher.frame_input(state, [], public)
        self.assertEqual(len(a['units']), 1)
        self.assertEqual(len(a['buildings']), 1)
        self.assertEqual(a['card_mask'], [True, True])
        battle.setup['scene']['objects'][2]['x'] += 15
        battle.state['actors'][0]['target'] = 123456789
        b = teacher.frame_input(EngineStateProvider(battle, {}).observe(), [], public)
        self.assertEqual(a, b)
        self.assertNotIn('target', a['units'][0])
        self.assertNotIn('max_hp', a['units'][0])
        self.assertNotIn('level', a['buildings'][0])
        with self.assertRaises(ValueError):
            teacher.frame_input(replace(state, privileged=True), [], public)
        with self.assertRaises(ValueError):
            teacher.frame_input(replace(state, units=(replace(state.units[0], target_id=123),)), [], public)

    def test_replay_pre_action_alignment_and_public_layout(self):
        actual, _ = fixture('Base04')
        layout = Layout(actual, diagnostic_full=True)
        params = multi3.candidates('itzu', len(layout.openings), SimpleNamespace(seed=301, batch=1), 0, [])[0][1]
        row = strength.fight(actual, layout, 301, params)
        row.update(source='verified_replay_teacher', privileged=True)
        with redirect_stdout(StringIO()):
            public = multi3.LaloEnv(actual.engine, lookahead.public_setup(actual.engine, 'Base04', training=True))
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'episode.jsonl.gz'
            result = teacher.replay_episode(actual, public, row, target)
            with gzip.open(target, 'rt') as file:
                rows = [json.loads(line) for line in file]
            self.assertEqual(result['decisions'], len(row['actions']))
            self.assertEqual(len(rows) - 1, result['exported'])
            self.assertGreater(result['exported'], 0)
            header = rows[0]
            first = rows[1]
            self.assertEqual(header['observation_source'], 'public_engine_proxy')
            self.assertEqual(first['input']['recent_own_actions'], [])
            self.assertEqual(first['input']['tick'], 0)
            self.assertEqual(first['label']['card'], row['actions'][0][0])
            self.assertTrue(all('target_id' not in u for r in rows[1:] for u in r['input']['units']))
            self.assertTrue(all('Hidden Tesla' != b['name'] for r in rows[1:] for b in r['input']['buildings']))
            self.assertTrue(all('base' not in r['input'] and 'seed' not in r['input'] for r in rows[1:]))
            wrong = Path(temp) / 'bad.jsonl.gz'
            with self.assertRaises(RuntimeError):
                teacher.replay_episode(actual, public, dict(row, tick=row['tick'] + 1), wrong)
            self.assertFalse(wrong.exists())
            self.assertFalse(wrong.with_suffix('.partial').exists())
        with self.assertRaises(ValueError):
            lookahead.public_setup(actual.engine, 'Base20', training=True)
        with self.assertRaises(ValueError):
            lookahead.public_setup(actual.engine, 'Base04', validation=True, training=True)
