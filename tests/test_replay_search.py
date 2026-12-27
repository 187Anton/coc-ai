import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from support import fixture
import multi3
import replay_search as search
import strength_probe as strength
from base_map import cell_of, center
from lalo_tactics import Layout


class ReplaySearchTests(unittest.TestCase):
    def test_timing_preserves_other_commands(self):
        env, _ = fixture('Base07')
        card = next(i for i, c in enumerate(env.cards) if c['kind'] == 'spell')
        actions = ((card, 10), (1, 0), (card, 20), (1, 0), (card, 30), (0, 0))
        before = list(search.orders(actions, env.cards))
        for shift in (-32, 32):
            moved = search.retime(actions, env.cards, 2, shift)
            after = list(search.orders(moved, env.cards))
            self.assertEqual([x[1] for x in after], [before[0][1], before[1][1] + shift, before[2][1]])
            self.assertEqual([x[2:] for x in after], [x[2:] for x in before])
        self.assertIsNone(search.retime(actions, env.cards, 2, 80))
        self.assertIsNone(search.retime(actions, env.cards, 2, 6))

    def test_building_centres_map_to_the_cell_that_contains_them(self):
        env, _ = fixture('Base07')
        spell = next(i for i, c in enumerate(env.cards) if c['kind'] == 'spell')
        self.assertEqual({b['x'] % 2 for b in env.buildings if b['width'] == 3}, {0, 1})
        for building in env.buildings:
            x, y = center(building)
            cell = search.nearest_to_point(env, spell, (x, y))
            # The engine casts at the cell centre. It must not miss the target by more than half a tile.
            self.assertLessEqual(abs(cell % 50 + 0.5 - x), 0.5, building['name'])
            self.assertLessEqual(abs(cell // 50 + 0.5 - y), 0.5, building['name'])
            cast = cell_of((x, y))
            self.assertLessEqual(max(abs(cast[0] + 0.5 - x), abs(cast[1] + 0.5 - y)), 0.5, building['name'])
        squad = next(i for i, c in enumerate(env.cards) if c['kind'] == 'squad')
        allowed = int(env.cell_mask(squad).nonzero()[0][0])
        self.assertEqual(search.nearest_to_point(env, squad, (allowed % 50 + 0.5, allowed // 50 + 0.5)), allowed)

    def test_original_replay_and_refinement(self):
        env, _ = fixture('Base07')
        env.full_horizon = True
        layout = Layout(env, diagnostic_full=True)
        params = multi3.candidates('itzu', len(layout.openings), SimpleNamespace(seed=301, batch=1), 0, [])[0][1]
        row = strength.fight(env, layout, 301, params)
        row['source'] = 'attack_search'
        replay = search.execute(env, search.signature(row['actions']))
        for k in ('stars', 'destruction', 'tick'):
            self.assertEqual(row[k], replay[k])
        self.assertTrue(replay['valid'])
        self.assertTrue(replay['remaining'])
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            src = root / 'source' / 'Base07'
            src.mkdir(parents=True)
            (src / 'games.json').write_text(json.dumps([row]))
            args = SimpleNamespace(
                run=root / 'source', out=root / 'new', seed=401, parents=1, budget=3, full_horizon=True
            )
            with patch.object(
                multi3.LaloEnv, '_nothing_left', side_effect=AssertionError('early stop in full horizon')
            ):
                result = search.search(env.engine, 'Base07', args)
            self.assertEqual(result['trials'], 3)
            self.assertGreaterEqual(tuple(result['best']), tuple(result['baseline']))
            self.assertTrue((args.out / 'Base07' / 'best_replay.json').exists())
            self.assertTrue((args.out / 'Base07' / 'trials.json').exists())
            with self.assertRaises(ValueError):
                search.search(env.engine, 'Base20', args)

    def test_weighted_spell_coverage(self):
        points = [(10.5, 10.5, 3.0), (14.5, 10.5, 4.0), (40.5, 40.5, 1.0)]
        scores = search.disk_scores(points, 3.5)
        original = 10 * 50 + 10
        choices = search.spell_alternatives(scores, original)
        self.assertTrue(choices)
        self.assertEqual(scores[choices[0]], 7.0)
        self.assertTrue(all(scores[c] > scores[original] for c in choices))
        self.assertEqual(search.spell_alternatives(scores, choices[0]), [])

    def test_live_haste_rewrite_preserves_card_and_tick(self):
        import random

        env, _ = fixture('Base07')
        layout = Layout(env, diagnostic_full=True)
        squad = next(i for i, c in enumerate(env.cards) if c['name'] == 'Balloon Squad')
        haste = next(i for i, c in enumerate(env.cards) if c['name'] == 'Haste')
        deploy = int(env.cell_mask(squad).nonzero()[0][0])
        far = max(range(2500), key=lambda c: (c % 50 - deploy % 50) ** 2 + (c // 50 - deploy // 50) ** 2)
        actions = ((squad, deploy), (1, 0), (haste, far))
        rewrite, changes, mode = search.combat_rewrite(env, layout, actions, random.Random(1), 2)
        result = search.execute(env, actions, rewrite=rewrite)
        self.assertEqual(mode, 'haste')
        self.assertTrue(result['valid'])
        self.assertEqual(len(changes), 1)
        self.assertGreater(changes[0]['estimated_after'], changes[0]['estimated_before'])
        original = list(search.orders(actions, env.cards))
        actual = list(search.orders(result['actions'], env.cards))
        self.assertEqual([(i[1], i[2]) for i in original], [(i[1], i[2]) for i in actual])
        self.assertNotEqual(original[-1][3], actual[-1][3])
        exact = search.execute(env, search.signature(result['actions']))
        self.assertEqual(exact['moves'], result['moves'])
        self.assertEqual(exact['tick'], result['tick'])

    def test_infeasible_edit_is_not_accepted(self):
        env, _ = fixture('Base07')
        ability = next(i for i, c in enumerate(env.cards) if c['kind'] == 'hero_ability')
        result = search.execute(env, [(ability, 0)])
        self.assertFalse(result['valid'])
        self.assertIn('invalid_card', result)

    def test_balanced_root_allocation(self):
        env, _ = fixture('Base07')
        layout = Layout(env, diagnostic_full=True)
        candidates = multi3.candidates('itzu', len(layout.openings), SimpleNamespace(seed=301, batch=2), 0, [])
        rows = []
        for seed, params in candidates:
            r = strength.fight(env, layout, seed, params)
            r['source'] = 'attack_search'
            rows.append(r)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            src = root / 'source' / 'Base07'
            src.mkdir(parents=True)
            (src / 'games.json').write_text(json.dumps(rows))
            args = SimpleNamespace(
                run=root / 'source', out=root / 'new', seed=401, parents=2, budget=4, balanced=True, verify_per_root=3
            )
            result = search.search(env.engine, 'Base07', args)
            trials = json.loads((args.out / 'Base07' / 'trials.json').read_text())
            self.assertEqual(result['root_count'], 2)
            self.assertNotEqual(trials[0]['root_seed'], trials[2]['root_seed'])
            self.assertTrue(result['balanced'])

    def test_partial_hp_tiebreak_and_continuation(self):
        low = dict(stars=2, destruction=99, tick=2000, rejected=[], remaining=[dict(hp=0.09, defense=True)])
        high = dict(low, remaining=[dict(hp=0.8, defense=True)], tick=1900)
        self.assertGreater(search.finish_rank(low), search.finish_rank(high))
        self.assertLess(search.finish_rank(low), search.finish_rank(dict(high, destruction=100)))
        env, _ = fixture('Base07')
        layout = Layout(env, diagnostic_full=True)
        p = multi3.candidates('itzu', len(layout.openings), SimpleNamespace(seed=301, batch=1), 0, [])[0][1]
        row = strength.fight(env, layout, 301, p)
        row['source'] = 'attack_search'
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            src = root / 'source' / 'Base07'
            src.mkdir(parents=True)
            (src / 'games.json').write_text(json.dumps([row]))
            first = SimpleNamespace(run=root / 'source', out=root / 'first', seed=401, parents=1, budget=2)
            a = search.search(env.engine, 'Base07', first)
            second = SimpleNamespace(
                continue_from=root / 'first',
                out=root / 'second',
                seed=402,
                parents=1,
                budget=3,
                finish=True,
                combat=True,
            )
            b = search.search(env.engine, 'Base07', second)
            self.assertEqual(tuple(a['best']), tuple(b['baseline']))
            self.assertEqual(b['previous_trials'], 2)
            self.assertEqual(b['total_trials'], 5)
            self.assertEqual(b['combat']['attempts'], 2)
            self.assertGreaterEqual(tuple(b['best']), tuple(a['best']))
            from teacher_corpus import lineage

            folder = second.out / 'Base07'
            _, root_of, seen = lineage(
                json.loads((folder / 'parents.json').read_text()), json.loads((folder / 'trials.json').read_text())
            )
            self.assertEqual(len(seen), 6)
            self.assertEqual(root_of[-5], 301)
