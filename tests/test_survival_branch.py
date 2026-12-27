import unittest
from unittest.mock import patch
from types import SimpleNamespace
from collections import Counter

from support import fixture
import multi3
import replay_search
import survival_branch
import strength_probe as strength
from lalo_tactics import Layout


class SurvivalBranchTests(unittest.TestCase):
    def test_reserve_after_warden_only(self):
        cards = [dict(name='Freeze'), dict(name='Grand Warden'), dict(name=survival_branch.TOME)]
        orders = [(0, 10, 0, 1), (1, 20, 1, 1), (2, 30, 0, 2), (3, 40, 2, 0), (4, 50, 0, 3), (5, 100, 0, 4)]
        self.assertEqual(survival_branch.reserve(orders, cards, 80, True, 1), [orders[3], orders[4]])

    def test_branch_preserves_prefix_and_fixed_moves(self):
        env, _ = fixture('Base07')
        env.full_horizon = True
        layout = Layout(env, diagnostic_full=True)
        p = multi3.candidates('itzu', len(layout.openings), SimpleNamespace(seed=301, batch=1), 0, [])[0][1]
        parent = strength.fight(env, layout, 301, p)
        orders = list(replay_search.orders(parent['actions'], env.cards))
        reserved = survival_branch.reserve(orders, env.cards, 11000, True, 0)
        self.assertTrue(reserved)

        # Pretend the first eligible check detects danger. The synthetic
        # fixture has no native damage; only test scheduling and inventory.
        def cast(env, base, available, threshold, last_cast):
            return next(((c, 0) for c, n in available.items() if n and env.card_mask()[c]), None)

        with patch.object(survival_branch, 'protect', side_effect=cast):
            row = survival_branch.branch(env, parent, 11000, True, 0, 0.85)
        self.assertTrue(row['valid'], row.get('reason'))
        self.assertEqual(
            list(map(tuple, row['actions'][: reserved[0][0]])), list(map(tuple, parent['actions'][: reserved[0][0]]))
        )
        self.assertLessEqual(row['max_fixed_drift'], 16)
        self.assertEqual(Counter(x[1] for x in parent['moves']), Counter(x[1] for x in row['moves']))
        self.assertEqual(
            [x[1:] for x in parent['moves'] if x[1] != survival_branch.TOME],
            [x[1:] for x in row['moves'] if x[1] != survival_branch.TOME],
        )
        replay = replay_search.execute(env, row['actions'])
        self.assertEqual(
            [replay[k] for k in ('stars', 'destruction', 'tick', 'moves')],
            [row[k] for k in ('stars', 'destruction', 'tick', 'moves')],
        )
