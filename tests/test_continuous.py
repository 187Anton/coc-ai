import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

from support import fixture
import continuous_policy
import continuous_ppo
import continuous_strategy
import lookahead
import multi3
import strategic_search
import continuous


class ContinuousTests(unittest.TestCase):
    def test_equal_budget_and_fixed_exploration(self):
        pool = [dict(features=[i, 1], operator='fresh') for i in range(18)]
        arms = continuous.choose_arms(pool, 6, np.array([1.0, 0.0]), 42)
        self.assertEqual(len(set(arms['control'])), 6)
        self.assertEqual(len(set(arms['learned'])), 6)
        self.assertEqual(len(arms['exploration']), 2)
        self.assertTrue(set(arms['exploration']) <= set(arms['control']) & set(arms['learned']))
        cold = continuous.choose_arms(pool, 6, None, 42)
        self.assertEqual(cold['control'], cold['learned'])

    def test_store_checkpoint_and_split(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'archive'
            st = continuous.Store(path, {'engine': 'fixture'})
            st.add('a', 'Base04', 's', {}, dict(valid=False))
            with self.assertRaises(ValueError):
                st.add('b', 'Base17', 's', {}, dict(valid=True))
            st.save_batch(1, 'Base04', {'pool': [1]})
            st.lesson('a', {'decisions': [1]})
            st.close()
            st = continuous.Store(path, {'engine': 'fixture'})
            self.assertEqual(st.get('a'), {'valid': False})
            self.assertEqual(st.batch(1, 'Base04'), ({'pool': [1]}, False))
            self.assertEqual(st.lesson('a'), {'decisions': [1]})
            st.close()
            with self.assertRaises(ValueError):
                continuous.Store(path, {'engine': 'different'})

    def test_inherit_training_only(self):
        with TemporaryDirectory() as d:
            config = dict(schema=1, engine='fixture', bases={'training': ['Base04'], 'validation': ['Base17']})
            source = continuous.Store(Path(d) / 'source', config)
            source.add('a', 'Base04', 's', {}, dict(valid=True))
            source.setup('s', 'Base04', {'example': 1})
            source.lesson('a', {'decisions': [1]})
            source.evaluation(1, 'Base17', 'standalone', {'valid': True})
            source.report(1, {'value': 1})
            source.close()
            target = continuous.Store(Path(d) / 'target', dict(config, schema=2))
            counts = target.inherit_training(Path(d) / 'source', dict(config, schema=2))
            self.assertEqual(counts['experience'], 1)
            self.assertEqual(counts['lessons'], 1)
            self.assertIsNone(target.evaluation(1, 'Base17', 'standalone'))
            self.assertEqual(target.reports(), [])
            self.assertEqual(target.inherit_training(Path(d) / 'source', dict(config, schema=2)), counts)
            target.close()
            wrong = continuous.Store(Path(d) / 'wrong', dict(config, engine='different'))
            with self.assertRaises(ValueError):
                wrong.inherit_training(Path(d) / 'source', dict(config, engine='different'))
            wrong.close()

    def test_inherit_best_checkpoint_not_latest(self):
        with TemporaryDirectory() as d:
            src = Path(d) / 'source'
            dst = Path(d) / 'target'
            src.mkdir()
            dst.mkdir()
            rows = [
                dict(cycle=i, metrics={'standalone': dict(mean_stars=stars, mean_damage=damage)})
                for i, stars, damage in [(1, 1, 55), (2, 2, 70), (3, 0, 20)]
            ]
            (src / 'report.json').write_text(json.dumps(rows))
            for i in range(1, 4):
                torch.save({'cycle': i}, src / f'policy_{i:05}.pt')
            result = continuous.inherit_policy(src, dst)
            self.assertEqual(result['cycle'], 2)
            self.assertEqual(torch.load(dst / 'policy_initial.pt', weights_only=True)['cycle'], 2)

    def test_teacher_diversity_and_quality(self):
        cards = [dict(name='wait', kind='wait', source=16), dict(name='Archer Queen', kind='hero')]

        def row(name, cell, damage):
            return (
                name,
                'Base04',
                's',
                {},
                dict(valid=True, stars=2, destruction=damage, tick=1000, actions=[(1, cell)]),
            )

        rows = [
            row('best', 10, 95),
            row('duplicate', 10, 94),
            row('same-sector', 11, 94),
            row('different', 450, 91),
            row('weak', 500, 70),
        ]
        selected = continuous.teacher_candidates(rows, cards, 3)
        self.assertEqual([x[0] for x in selected], ['best', 'different', 'same-sector'])

    def test_ppo_probability_and_checkpoint(self):
        torch.set_num_threads(1)
        env, _ = fixture('Base04')
        public = multi3.LaloEnv(env.engine, lookahead.public_setup(env.engine, 'Base04', training=True))
        env.full_horizon = public.full_horizon = True
        model = continuous_policy.new_model(public.cards)
        critic = continuous_ppo.critic_head()
        game, trajectory = continuous_ppo.collect(env, public, model, critic, 42)
        self.assertTrue(trajectory['decisions'])
        view = continuous_policy.View(None, public)
        row = trajectory['decisions'][0]
        image, nums, mask, cellmask, card, cell, spatial = continuous_policy.training_sample(view, row)
        summary, fields = model.look(torch.from_numpy(image)[None], torch.from_numpy(nums)[None])
        logp, _ = continuous_ppo.probabilities(
            model,
            summary,
            fields,
            torch.from_numpy(mask)[None],
            torch.tensor([card]),
            torch.tensor([cell]),
            torch.from_numpy(cellmask)[None],
            torch.tensor([spatial]),
        )
        self.assertAlmostEqual(float(logp.detach()), row['old_logp'], places=4)
        stats = continuous_ppo.update(model, critic, [(view, trajectory)], 42, steps=2)
        self.assertGreater(stats['updates'], 0)
        self.assertEqual(stats['transitions'], len(trajectory['decisions']))
        with TemporaryDirectory() as d:
            st = continuous.Store(Path(d) / 'archive', {})
            with self.assertRaises(ValueError):
                st.policy_rollout('b', 'Base17', 's', {}, game, trajectory)
            st.policy_rollout('a', 'Base04', 's', {}, game, trajectory)
            self.assertEqual(st.policy_rollout('a'), trajectory)
            self.assertEqual(st.get('a'), json.loads(json.dumps(game)))
            st.close()

    def test_strategy_concepts_cross_styles_and_reproduce(self):
        env, _ = fixture('Base04')
        public, layout = continuous_strategy.public_env(env.engine, 'Base04', True)

        def pool(seed):
            return continuous_strategy.candidates(public, layout, 'Base04', 'setup', seed, 36, continuous.feature)

        rows = pool(123)
        self.assertEqual(rows, pool(123))

        def pairs(batch):
            return [(v['operator'], v['params']['style']) for v in batch if 'plan' in v]

        expected = {'concept:' + name for name in strategic_search.CONCEPTS}
        for block in (rows[:18], rows[18:]):
            self.assertCountEqual([name for name, _ in pairs(block)], expected)
            self.assertEqual(sum(v['params']['style'] == 'itzu' for v in block), 9)
        self.assertCountEqual(pairs(rows), [(n, s) for n in expected for s in ('itzu', 'selinho')])
        self.assertNotEqual(dict(pairs(rows[:18])), dict(pairs(pool(456)[:18])))
        shuffled = [0, 2, 1, 3]
        self.assertEqual(continuous_strategy.mixed_control(rows, shuffled, 2), [0, 1])
        self.assertEqual(continuous_strategy.mixed_control(rows, shuffled, 1), [0])
        self.assertEqual(continuous_strategy.mixed_control(rows, shuffled, 4), shuffled)
        self.assertEqual(shuffled, [0, 2, 1, 3])

    def test_public_strategy_training_and_validation(self):
        env, _ = fixture('Base04')
        with TemporaryDirectory() as d:
            st = continuous.Store(Path(d) / 'archive', {})
            args = SimpleNamespace(seed=42, pool=6, strategy_budget=2, search_budget=2)
            deadline = continuous.monotonic() + 120
            train = continuous_strategy.train_base(
                st,
                env.engine,
                'Base04',
                1,
                args,
                deadline,
                continuous.setup_for,
                continuous.feature,
                continuous.fit_ranker,
                continuous.record_score,
            )
            self.assertEqual(train['games'], 2)
            self.assertEqual(len(list(st.strategic_experiences())), 2)
            self.assertEqual(
                train,
                continuous_strategy.train_base(
                    st,
                    env.engine,
                    'Base04',
                    1,
                    args,
                    deadline,
                    continuous.setup_for,
                    continuous.feature,
                    continuous.fit_ranker,
                    continuous.record_score,
                ),
            )
            actual, _, setup = continuous.setup_for(env.engine, 'Base17')
            public, _ = continuous_strategy.public_env(env.engine, 'Base17', False)
            metrics = continuous_strategy.validate_base(
                st, actual, public, 'Base17', setup, 1, args, deadline, continuous.feature, None, continuous.rank
            )
            self.assertEqual(
                set(metrics),
                {
                    'strategy_standalone',
                    'strategy_search',
                    'strategy_search_control',
                    'strategy_mixed_control',
                    'strategy_random_standalone',
                },
            )
            self.assertEqual(metrics['strategy_random_standalone']['simulations'], 1)
            self.assertEqual(metrics['strategy_mixed_control']['simulations'], 3)
            self.assertEqual(metrics['strategy_search']['candidate'], metrics['strategy_search_control']['candidate'])
            self.assertEqual(
                metrics['strategy_search']['simulations'], metrics['strategy_search_control']['simulations']
            )
            self.assertEqual(len(list(st.strategic_experiences())), 2)
            st.close()

    def test_integrated_fixture(self):
        torch.set_num_threads(1)
        env, _ = fixture('Base04')
        with TemporaryDirectory() as d:
            out = Path(d)
            st = continuous.Store(out / 'archive', {})
            args = SimpleNamespace(
                seed=42, budget=2, pool=6, out=out, teachers=1, policy_steps=1, search_budget=1, offline_budget=2
            )
            deadline = continuous.monotonic() + 120
            first = continuous.batch(st, env.engine, 'Base04', 1, args, deadline)
            self.assertEqual(first['control']['games'], 2)
            self.assertEqual(first['learned']['games'], 2)
            self.assertEqual(first, continuous.batch(st, env.engine, 'Base04', 1, args, deadline))
            bc = continuous.train_policy(st, env.engine, args, 1, deadline)
            args.ppo_games = 1
            args.ppo_steps = 1
            with patch.object(lookahead, 'TRAINING_BASES', ('Base04',)):
                state = continuous.reinforce_policy(st, env.engine, args, 1, bc, deadline)
                self.assertEqual(state['ppo']['games'], 1)
                self.assertEqual(
                    continuous.reinforce_policy(st, env.engine, args, 1, bc, deadline)['ppo'], state['ppo']
                )
            self.assertGreater(state['samples'], 0)
            self.assertTrue(st.lesson(state['teacher_ids'][0])['decisions'])
            with patch.object(lookahead, 'VALIDATION_BASES', ('Base17',)):
                result = continuous.validate(st, env.engine, args, 1, state, deadline, bc)
            self.assertEqual(
                set(result['Base17']), {'standalone', 'public_budgeted', 'offline_oracle', 'imitation_only'}
            )
            self.assertTrue(all(b == 'Base04' for _, b, *_ in st.experiences()))
            st.close()


if __name__ == '__main__':
    unittest.main()
