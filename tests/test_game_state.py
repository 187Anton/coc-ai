import unittest
from dataclasses import asdict
from types import SimpleNamespace

import support  # noqa: F401  (sets the import paths)
from game_state import EngineStateProvider, HeroState


def fixture():
    tower = dict(id=11, kind="building", name="Tower", x=1, y=2, width=3, height=2,
                 blocksDeployment=True)
    objects = [tower, dict(tower, id=12, kind="trap", name="Bomb"),
               dict(tower, id=13, name="Hidden Tesla", blocksDeployment=False),
               dict(tower, id=14, name="Unknown", blocksDeployment=None)]
    actor = dict(id=61, data_id=28_000_001, x=1.003, y=5., team=0, hp=75100, max_hp=100000,
                 target=500_000_013)
    state = dict(tick=10, actors=[actor, dict(actor, id=62, team=1), dict(actor, id=63, team=None)],
                 buildings={500_000_011: (123, 550.1, 2000)},
                 spell_zones=((72, 26_000_001, 512, 1024, 1536, 1),))
    orders = SimpleNamespace(remaining={("hero_ability", "Archer Queen"): 1})
    return SimpleNamespace(setup={"scene": {"objects": objects}}, state=state, orders=orders)


class TestState(unittest.TestCase):
    def test_public_projection(self):
        battle = fixture()
        profiles = {11: dict(dps=100, air=True, mode="multi", min=2)}
        provider = EngineStateProvider(battle, profiles)
        view = provider.observe()
        tower, = view.buildings
        self.assertEqual((tower.x, tower.y), (2.5, 3.))
        self.assertIsNone(tower.defense.mode)
        self.assertEqual(tower.defense.min_range, 2)
        unit, = view.units
        self.assertIsInstance(unit, HeroState)
        self.assertEqual((unit.hp, unit.max_hp, unit.target_id), (None, None, None))
        self.assertEqual((unit.x, unit.hp_fraction), (1., .75))
        self.assertIsNone(view.spells)
        self.assertNotIn("500000013", str(asdict(view)))
        self.assertEqual(view.army.count("hero_ability", "Archer Queen"), 1)
        battle.setup["scene"]["objects"][1]["x"] += 12
        battle.state["actors"][0]["target"] = 500_000_011
        self.assertEqual(view, EngineStateProvider(battle, profiles).observe())

    def test_visible_combat_requires_display_evidence(self):
        battle = fixture()
        provider = EngineStateProvider(battle, {}, visible_combat=True)
        a = provider.observe()
        self.assertEqual(len(a.units), 1)
        self.assertFalse(any(b.name == "Hidden Tesla" for b in a.buildings))
        battle.state["tick"] += 1
        battle.state["viewer_actor_ids"] = (62, 63)
        battle.state["viewer_tesla_beams"] = ((500_000_013, 8.5, 9.5),)
        battle.state["buildings"][500_000_013] = (1_000_019, 75, 100)
        revealed = provider.observe()
        self.assertEqual([u.team for u in revealed.units], [0, 1])
        enemy = revealed.units[1]
        self.assertIsNone(enemy.target_id)
        self.assertIsNone(enemy.hp)
        tesla = next(b for b in revealed.buildings if b.name == "Hidden Tesla")
        self.assertEqual((tesla.x, tesla.y, tesla.hp_fraction), (8.5, 9.5, .75))
        self.assertIsNone(tesla.level)
        self.assertNotEqual(tesla.id, 500_000_013)
        self.assertNotIn("500000013", str(asdict(revealed)))
        battle.state["tick"] += 1
        battle.state["viewer_actor_ids"] = ()
        battle.state["viewer_tesla_beams"] = ()
        next_view = provider.observe()
        self.assertEqual(len(next_view.units), 1)
        self.assertTrue(any(b.id == tesla.id for b in next_view.buildings))
        self.assertFalse(any(b.kind == "trap" for b in next_view.buildings))
        # Old experiment remains unchanged even with evidence in the raw frame.
        self.assertEqual(len(EngineStateProvider(battle, {}).observe().buildings), 1)

    def test_private_and_deltas(self):
        battle = fixture()
        provider = EngineStateProvider(battle, {}, privileged=True)
        a = provider.observe()
        self.assertEqual((a.units[0].hp, a.units[0].max_hp, a.buildings[0].hp), (751, 1000, 550.1))
        self.assertEqual(a.spells[0].radius, 3.)
        self.assertEqual(a.units[0].target_id, a.buildings[2].id)
        self.assertIsNone(a.units[0].speed)
        battle.state["tick"] += 125
        battle.state["actors"][0].update(x=5.003, target=500_000_011)
        battle.state["buildings"][500_000_011] = (123, 0, 2000)
        b = provider.observe()
        self.assertAlmostEqual(b.units[0].speed, 2.)
        self.assertEqual([e.kind for e in b.events], ["destroyed", "retarget"])
        self.assertEqual(b, provider.observe())
        battle.state["tick"] = 0
        with self.assertRaises(ValueError):
            provider.observe()

    def test_worker_adapter(self):
        try:
            from engine_live import Battle
        except ModuleNotFoundError as e:
            if e.name not in {"serve", "jsonschema"}:
                raise
            self.skipTest(str(e))
        battle = Battle.__new__(Battle)
        battle.end_tick = 999
        native = dict(finalTick=5, stars=0, destruction=0, contextFinished=False,
                      actorFrame=[5, [[5, 4000001, 512, 256, 20000, 30000]]],
                      actorVisualFrame=[5, [[5, 0, 1, 0, 90, 508, 0]]],
                      spellFrames=[[3, [[1, 26000002, 0, 0, 512, 1]]]])
        state = battle._observe(native)
        self.assertEqual(state["actors"][0]["target"], 508)
        self.assertEqual(state["actors"][0]["y"], .5)
        self.assertEqual(state["viewer_actor_ids"], (5,))
        beam = dict(native, beamFrames=[[5, [[500000013, 5, 0, 0, 1024, 1536, 1000019],
                                              [500000011, 5, 0, 0, 512, 512, 1000027]]]])
        self.assertEqual(battle._observe(beam)["viewer_tesla_beams"], ((500000013, 3., 4.),))
        self.assertEqual(battle._observe(dict(native, spellFrames=[]))["spell_zones"], state["spell_zones"])
        self.assertEqual(battle._observe(dict(native, spellFrames=[[4, []]]))["spell_zones"], ())
        native["actorVisualFrame"][1][0][0] = 37
        with self.assertRaises(ValueError):
            battle._observe(native)
