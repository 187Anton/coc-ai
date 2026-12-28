import io
import math
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch

import support  # noqa: F401
from synthetic_engine import SyntheticEngine
from v5_env import Action, CELLS, Environment, WAITS
from v5_ppo import Policy, Transition, advantages, collect, encode, update


class V5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)
        engine = cls.enterClassContext(SyntheticEngine())
        with redirect_stdout(io.StringIO()):
            cls.env = Environment(engine, "Base04")

    def setUp(self):
        self.env.max_decisions = None
        self.addCleanup(self.env.close)
        self.obs = self.env.reset()
        self.squad = self.env.kinds.index("squad")
        self.cell = int(np.flatnonzero(self.obs.deployment)[0])

    def test_training_split_and_cell_coverage(self):
        for name in ("Base17", "Base20", "Base21"):
            with self.assertRaises(ValueError):
                Environment(None, name)
        self.assertEqual(sorted(CELLS.ravel()), list(range(2500)))
        self.assertEqual(list(CELLS[-1]), [2448, 2449, 2498, 2499])
        self.assertEqual(int(self.obs.deployment[CELLS].sum()), int(self.obs.deployment.sum()))

    def test_mask_and_group_clock(self):
        blocked = int(np.flatnonzero(~self.obs.deployment)[0])
        for bad in (Action(-1), Action(0, wait=0), Action(1, wait=16), Action(self.squad, blocked),
                    Action(self.squad, self.cell, 5), Action(self.squad, self.cell, 0),
                    Action(self.env.kinds.index("hero_ability")), Action(0, 0, wait=32)):
            with self.assertRaises(ValueError):
                self.env.step(bad)
        self.assertEqual(self.env._battle.tick, 0)
        after, _, _, _, info = self.env.step(Action(self.squad, self.cell, 4))
        self.assertEqual(info["elapsed_ticks"], 24)
        self.assertEqual([x["tick"] for x in after.frame["recent_own_actions"]], [0, 6, 12, 18])
        self.assertEqual(self.obs.frame["remaining_cards"][self.squad] -
                         after.frame["remaining_cards"][self.squad], 4)
        self.assertEqual(self.env.step(Action(0, wait=128))[-1]["elapsed_ticks"], 128)

    def test_no_hidden_information_before_visual_evidence(self):
        battle = self.env._battle
        battle.state["actors"] = [dict(team=1, id=900, data_id=28000001, hp=2468, max_hp=3000,
                                       target=54678, x=20, y=18)]
        battle.state["buildings"][1234567] = (None, 42, 100)
        unseen = self.env._observe()
        self.assertEqual(self.obs.frame, unseen.frame)
        for a, b in zip(encode(self.obs), encode(unseen)):
            self.assertTrue(torch.equal(a, b))
        battle.state.update(viewer_actor_ids=[900], viewer_tesla_beams=[(1234567, 17, 15)])
        visible = self.env._observe()
        self.assertEqual(len(visible.frame["units"]), 1)
        self.assertNotIn("target", visible.frame["units"][0])
        self.assertEqual(visible.frame["buildings"][-1]["name"], "Hidden Tesla")
        self.assertEqual(visible.frame["buildings"][-1]["hp_bar"], .4)
        self.assertFalse(torch.equal(encode(unseen)[0], encode(visible)[0]))

    def test_public_directions_and_hero_ability(self):
        image, _, _ = encode(self.obs)
        self.assertEqual(int(image[14].sum()), 4)
        self.assertEqual(len(self.obs.directions), 4)
        hero = self.env.kinds.index("hero")
        ability = self.env.kinds.index("hero_ability")
        self.assertEqual(self.obs.limits[ability], 0)
        after, *_ = self.env.step(Action(hero, self.cell))
        self.assertEqual(after.limits[ability], 1)
        after, *_ = self.env.step(Action(ability))
        self.assertEqual(after.limits[ability], 0)
        self.assertEqual(after.limits[hero], 0)

    def test_last_ticks_have_unique_wait_and_no_terminal_actions(self):
        self.env._battle.end_tick = 21
        obs, _, _, _, _ = self.env.step(Action(0, wait=16))
        self.assertEqual(obs.waits, (5,))
        self.assertEqual(obs.limits[self.squad], 1)
        obs, _, terminal, truncated, info = self.env.step(Action(0, wait=5))
        self.assertTrue(terminal)
        self.assertFalse(truncated)
        self.assertEqual(info["elapsed_ticks"], 5)
        self.assertFalse(any(obs.limits))
        with self.assertRaises(RuntimeError):
            self.env.step(Action(0, wait=16))

    def test_partial_group_on_terminal_or_rejection(self):
        battle = self.env._battle
        step = battle.step_to
        for reason in ("finished", "rejected"):
            def stop(tick):
                state = step(tick)
                state[reason] = True
                return state

            with patch.object(battle, "step_to", stop):
                _, _, terminal, _, info = self.env.step(Action(self.squad, self.cell, 4))
            self.assertEqual(info["attempted"], 1)
            self.assertEqual(terminal, reason == "finished")
            self.assertEqual(info["rejected"], reason == "rejected")
            self.env.reset()
            battle = self.env._battle
            step = battle.step_to

    def test_elapsed_time_and_bootstrap(self):
        step = Transition(None, Action(0, wait=16), 0., .5, 1., 125, False)
        self.assertAlmostEqual(advantages([step], 4., gamma=.5).item(), 1.5)
        end = replace(step, terminated=True)
        self.assertAlmostEqual(advantages([end], 4.).item(), .5)
        self.assertAlmostEqual(advantages([step, end], 4., gamma=.5, trace=.5)[0].item(),
                               .5 + .25 * .5 + .25 * .25 * .5)

    def test_conditional_probabilities_normalize(self):
        model = Policy(self.env.kinds)
        mask = np.zeros(2500, dtype=bool)
        mask[[0, 1, 2499]] = True
        limits = tuple(1 if i == 0 else 2 if i == self.squad else 0 for i in range(len(self.env.kinds)))
        obs = replace(self.obs, limits=limits, deployment=mask)
        actions = [Action(0, wait=t) for t in WAITS]
        actions += [Action(self.squad, pos, n) for pos in (0, 1, 2499) for n in (1, 2)]
        with torch.no_grad():
            mass = sum(float(model(obs, a)[1].exp()) for a in actions)
        self.assertAlmostEqual(mass, 1., places=5)
        model(obs, Action(self.squad, 2499))[1].backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertIsNone(model.duration.weight.grad)

    def test_rollout_rescore_and_update(self):
        self.env.max_decisions = 12
        model = Policy(self.env.kinds)
        rng = torch.Generator().manual_seed(7)
        steps, adv, info = collect(self.env, model, rng)
        self.assertEqual(len(steps), 12)
        self.assertFalse(steps[-1].terminated)
        self.assertTrue(self.env.done)
        self.assertAlmostEqual(sum(s.reward for s in steps), info["stars"] + info["destruction"] / 1000)
        with torch.no_grad():
            for s in steps:
                chosen, logp, _ = model(s.obs, s.action)
                self.assertEqual(chosen, s.action)
                self.assertAlmostEqual(float(logp.exp() / math.exp(s.logp)), 1., places=5)
        old = model.actor.weight.detach().clone()
        loss = update(model, torch.optim.Adam(model.parameters()), steps, adv, rng)
        self.assertTrue(math.isfinite(loss))
        self.assertFalse(torch.equal(old, model.actor.weight))
