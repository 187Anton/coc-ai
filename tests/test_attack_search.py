import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import json
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
import attack_search as search
import strength_probe as strength
from test_multi3 import fixture
from lalo_tactics import Layout, WARDEN, SQUAD


class SearchTests(unittest.TestCase):
    def test_explicit_sector_and_concentrated_formation(self):
        env, _ = fixture('Base07')
        layout = Layout(env, diagnostic_full=True)
        args = SimpleNamespace(seed=301, batch=1)
        p = search.m.candidates('itzu', len(layout.openings), args, 0, [])[0][1]
        row = strength.fight(env, layout, 301, dict(p, entry_slot=3, **search.FORMATIONS[2]))
        self.assertEqual(row['entry'], layout.edges[3])
        moves = row['moves']
        ward = next(i for i, a in enumerate(moves) if a[1] == WARDEN)
        squads = [i for i,a in enumerate(moves) if a[1] == SQUAD]
        self.assertEqual(len(squads), 16)
        self.assertGreater(ward, squads[1])
        self.assertLess(ward, squads[2])
        self.assertEqual(moves[ward][2:], list(layout.edges[3]))

    def test_coordinated_wave_keeps_warden_with_initial_balloons(self):
        env, _ = fixture('Base07')
        layout = Layout(env, diagnostic_full=True)
        args = SimpleNamespace(seed=301, batch=1)
        p = search.m.candidates('itzu', len(layout.openings), args, 0, [])[0][1]
        for gap in (.55, 1.1):
            row = strength.fight(env, layout, 301, dict(p, entry_slot=3, burst=8, wave_gap=gap))
            moves = row['moves']
            ward = next(i for i, a in enumerate(moves) if a[1] == WARDEN)
            squads = [i for i,a in enumerate(moves) if a[1] == SQUAD]
            self.assertEqual(len(squads), 16)
            self.assertLess(squads[1], ward)
            self.assertLess(ward, squads[2])
            self.assertGreaterEqual((moves[squads[2]][0]-moves[squads[1]][0])*.016, gap)
            self.assertEqual(row['rejected'], [])

    def test_opening_probe_matches_full_replay(self):
        env, _ = fixture('Base07')
        layout = Layout(env, diagnostic_full=True)
        args = SimpleNamespace(seed=301, batch=1)
        p = search.m.candidates('selinho', len(layout.openings), args, 0, [])[0][1]
        p = dict(p, quake_time=5.5, queen_time=3., aim=4.)
        probe = strength.opening_probe(env, layout, p)
        row = strength.fight(env, layout, 501, p)
        self.assertEqual(probe['opening'], row['diagnostic']['opening'])
        self.assertEqual(probe['prefix'], row['actions'][:len(probe['prefix'])])
        self.assertFalse(any(env.cards[a[0]]['name'] == 'Ice Hound' for a in probe['prefix']))
        quakes = [a for a in row['moves'] if a[1] == 'Earthquake']
        self.assertTrue(quakes)
        self.assertGreaterEqual(quakes[0][0]*.016, 5.5)

    def test_scheduled_queen_ability_matches_prefix(self):
        env, _ = fixture('Base07')
        env.full_horizon = True
        layout = Layout(env, diagnostic_full=True)
        args = SimpleNamespace(seed=301, batch=1)
        p = search.m.candidates('selinho', len(layout.openings), args, 0, [])[0][1]
        p = dict(p, queen_fire_delay=4., queen_time=5., delay=8.)
        probe = strength.opening_probe(env, layout, p)
        row = strength.fight(env, layout, 501, p)
        cast = next(a[0] for a in row['moves'] if a[1] == 'Fähigkeit Archer Queen')
        queen = next(a[0] for a in row['moves'] if a[1] == 'Archer Queen')
        hound = next(a[0] for a in row['moves'] if a[1] == 'Ice Hound')
        self.assertGreaterEqual((cast-queen)*.016, 4.)
        self.assertLess((cast-queen)*.016, 4.5)
        self.assertLess(cast, hound)
        self.assertEqual(probe['prefix'], row['actions'][:len(probe['prefix'])])
        self.assertEqual(probe['opening'], row['diagnostic']['opening'])

    def test_search_phases_and_replay(self):
        env, _ = fixture('Base07')
        # Keep the integration fixture small while exercising the entire search.
        original = search.Layout
        def small_layout(*args, **kwargs):
            layout = original(*args, **kwargs)
            layout.edges = layout.edges[:3]
            layout.openings = layout.openings[:3]
            return layout
        with (tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()),
              patch.object(search, 'Layout', small_layout),
              patch.object(search.m.LaloEnv, '_nothing_left', side_effect=AssertionError('early stop in full horizon'))):
            args = SimpleNamespace(out=Path(temp), seed=301, batch=1, entry_elites=1,
                                   formation_elites=1, refine=2, full_horizon=True)
            result = search.search(env.engine, 'Base07', args)
            rows = json.loads((args.out/'Base07/games.json').read_text())
            self.assertEqual(len({search.key(r['params']) for r in rows}), len(rows))
            self.assertEqual(len([r for r in rows if r['phase'] == 'entry_sweep']), 3)
            self.assertEqual(len([r for r in rows if r['phase'] == 'formation']), 6)
            self.assertEqual(result['overall']['games'], len(rows))
            self.assertEqual(result['verified_distinct_triples'], 0)
            self.assertTrue((args.out/'Base07/best_replay.json').exists())
            self.assertTrue(all(r['privileged'] for r in rows))
            wave_args = SimpleNamespace(out=Path(temp)/'wave', seed=501, wave_from=args.out,
                                        wave_parents=2, full_horizon=True)
            result = search.search(env.engine, 'Base07', wave_args)
            self.assertEqual(result['overall']['games'], 6)
            self.assertEqual(set(result['wave_pairs']), {'wave_0.55','wave_1.1'})
            self.assertTrue(all(sum(v.values()) == 2 for v in result['wave_pairs'].values()))
            self.assertTrue((wave_args.out/'Base07/wave_pairs.json').exists())
            opening_args = SimpleNamespace(out=Path(temp)/'opening', seed=601,
                                           opening_from=args.out, opening_keep=2, full_horizon=True)
            result = search.search(env.engine, 'Base07', opening_args)
            info = result['opening_search']
            self.assertEqual(info['selected'], 4)
            self.assertGreater(info['probes'], info['selected'])
            self.assertGreater(info['full_candidates'], 0)
            self.assertTrue((opening_args.out/'Base07/opening_probes.json').exists())
            timing_args = SimpleNamespace(out=Path(temp)/'timing', seed=701,
                                          opening_from=args.out, opening_keep=2,
                                          opening_timing=True, full_horizon=True)
            result = search.search(env.engine, 'Base07', timing_args)
            info = result['opening_search']
            self.assertGreater(info['pairs'], 0)
            self.assertEqual(sum(info['outcomes'].values()), info['pairs'])
            pairs = json.loads((timing_args.out/'Base07/timing_pairs.json').read_text())
            for pair in pairs:
                c, e = pair['control_params'], dict(pair['exact_params'])
                e.pop('queen_fire_delay')
                self.assertEqual(c, e)
            with self.assertRaises(ValueError):
                search.search(env.engine, 'Base20', args)

    def test_invalid_high_score_cannot_be_elite(self):
        valid = dict(seed=1, stars=2, destruction=80, tick=100, rejected=[], moves=[[1, 'x', 2, 3]], entry=(1, 2))
        invalid = dict(valid, seed=2, stars=3, destruction=100, rejected=['x'])
        self.assertEqual(search.elites([invalid, valid], 2, lambda r:r['seed']), [valid])
        report = search.summary([valid, invalid])
        self.assertEqual(report['valid_best'], [2, 80])
        self.assertEqual(report['valid_triples'], 0)
        self.assertEqual(report['invalid_games'], 1)

    def test_canonical_key(self):
        self.assertEqual(search.key(dict(entry_slot=3, entry=1, route=True)),
                         search.key(dict(entry_slot=3, entry=4, protection=False, formation='line')))

    def test_opening_selection_reserves_measured_strength(self):
        def row(n, end_stars, hp, risk):
            return dict(params=dict(opening=n, style='itzu', queen_time=3, aim=1, delay=12),
                        stars=end_stars, destruction=80, rejected=[], tick=2000,
                        diagnostic=dict(opening=dict(hall_hp_fraction=hp, air_threat_remaining=risk,
                                                     enemy_heroes=1, destruction=25)))
        a, b, c = row(0, 3, 1, 200), row(1, 2, 1, 100), row(2, 1, 0, 90)
        self.assertEqual(search.opening_seeds([a,b,c], 2), [a,c])
