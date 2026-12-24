import gzip
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import compare_plans
import audit_plans
import stress_plans
import ablate_plans
import hidden_scenarios
import engine_probe
import lookahead
from lalo_env import PLACE_TICKS
from test_multi3 import fixture
from trajectory import frames, Recorder


class Session:
    def reset(self):
        self.n = 0

    def live_step(self, tick, commands, **kw):
        self.n = getattr(self, "n", 0) + len(commands)
        return dict(finalTick=tick, stars=0, destruction=self.n, commandApplied=[True]*len(commands))


class Pool:
    actor_visuals_available = True

    @contextmanager
    def session(self, doc):
        yield Session()

    def memory(self):
        return []


class ExperimentTests(unittest.TestCase):
    def test_probe(self):
        env, _ = fixture("Base07")
        env.engine.pool = Pool()
        data = engine_probe.probe(env, 2, 2, [5, 10])
        self.assertTrue(data["same_prefix"] and data["reset_matches"] and data["repeated_traces_match"])
        self.assertTrue(data["confirmed_commands"])
        self.assertTrue(all(data["branch_observations_differ"].values()))
        self.assertNotEqual(data["runs"]["5s-side"]["samples"][0]["trace"],
                            data["runs"]["5s-wait"]["samples"][0]["trace"])
        self.assertEqual(len(json.loads(json.dumps(data))["program"]), 5)
        late = engine_probe.probe(env, 2, 2, [10], prefix_seconds=30)
        self.assertEqual(late["split_tick"], 1875)

    def test_skipped_placement_preserves_following_timing(self):
        env, _ = fixture("Base07")
        ability = next(i for i, card in enumerate(env.cards) if card["kind"] == "hero_ability")
        hero = next(i for i, card in enumerate(env.cards) if card["kind"] == "hero")
        cell = next(i for i, legal in enumerate(env.deploy_cells) if legal)
        row = lookahead.evaluate(env, [(ability, 0), (hero, cell)])
        self.assertEqual(row["skipped"], [[0, ability, 0]])
        self.assertEqual(row["moves"][0][0], PLACE_TICKS)

    def test_transfer(self):
        env, _ = fixture("Base10")
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            args = SimpleNamespace(out=Path(temp), methods=["itzu","lookahead","lookahead_v2"], seed=41,
                                   batch=1, budget=4, width=2, interval=6, horizon=10)
            summary = compare_plans.compare(env.engine, "Base10", None, args)
            self.assertEqual(summary["lookahead"]["skipped"], 0)
            folder = args.out / "Base10"
            self.assertEqual(len(list(folder.glob("*.setup.gz"))), 1)
            rows = list(frames(folder/"lookahead-41.jsonl.gz"))
            self.assertEqual(len(rows[-1]["actors"]) > 0, True)
            self.assertEqual(rows[0]["actors"], {})
            self.assertTrue(any("command" in row for row in rows))
            audit = audit_plans.audit(env.engine, args.out, "Base10", args.methods)
            self.assertEqual(audit["lookahead"]["games"], 1)
            entry = audit["lookahead"]["rows"][0]
            self.assertEqual(entry["predicted"], entry["actual"])
            self.assertEqual(entry["search"]["decisions"], 2)
            self.assertEqual(entry["public_skipped"], 0)
            self.assertEqual(audit["lookahead_v2"]["games"], 1)
            v2 = audit["lookahead_v2"]["rows"][0]
            self.assertGreater(v2["search"]["decisions_with_trace_data"], 0)
            self.assertEqual(v2["predicted"], v2["actual"])
            stress = stress_plans.select(env.engine, [args.out], "Base10", args.methods)
            self.assertEqual(len(set(stress["hypothesis_hashes"].values())), 3)
            self.assertGreaterEqual(len(stress["candidates"]), 1)
            self.assertIn("actual", stress["candidates"][stress["best_robust"]])
            stress_hidden = stress_plans.select(env.engine, [args.out], "Base10",
                                                ["lookahead_v2"], hidden_samples=1, hidden_seed=101)
            self.assertIn("hidden_101", stress_hidden["hypothesis_hashes"])
            self.assertEqual(len(set(stress_hidden["hypothesis_hashes"].values())), 4)
            ablation = ablate_plans.diagnose(env.engine, [args.out], "Base10", ["lookahead_v2"])
            self.assertTrue(ablation["private_evaluation"])
            self.assertEqual(len(ablation["candidates"]), 1)
            self.assertEqual(len(ablation["candidates"][0]["outcomes"]), 9)
            self.assertEqual(len(ablation["candidates"][0]["contrasts"]["traps"]["pairs"]), 4)
            # The audit must refuse a changed public hypothesis, rather than silently
            # attribute a new layout's result to the old plan.
            from unittest.mock import patch
            with patch.object(audit_plans, "digest", return_value="different"):
                with self.assertRaisesRegex(ValueError, "public layout/document changed"):
                    audit_plans.audit(env.engine, args.out, "Base10", args.methods)

    def test_robust_rank_ignores_actual_and_prefers_worst_case_stars(self):
        high = {"default": {"stars": 3, "destruction": 100, "skipped": 0},
                "mixed": {"stars": 1, "destruction": 90, "skipped": 0}}
        stable = {"default": {"stars": 2, "destruction": 75, "skipped": 0},
                  "mixed": {"stars": 2, "destruction": 70, "skipped": 0}}
        self.assertGreater(stress_plans.public_rank(high), stress_plans.public_rank(stable))
        self.assertGreater(stress_plans.robust_rank(stable), stress_plans.robust_rank(high))

    def test_ablation_preserves_unmodified_native_rows_and_seed(self):
        env, _ = fixture("Base07")
        with redirect_stdout(StringIO()):
            public = lookahead.public_setup(env.engine, "Base07")
        full = env.setup
        before = engine_probe.digest(full["document"])
        variant = ablate_plans.variant(full, public, traps=False, teslas=False, castle=True)
        self.assertEqual(variant["document"]["level"]["traps"], [])
        self.assertEqual(variant["document"]["level"]["v2rseed"], full["document"]["level"]["v2rseed"])
        self.assertEqual(variant["document"]["defender"], full["document"]["defender"])
        original_rows = {r["id"]:r for r in full["document"]["level"]["buildings"]}
        for row in variant["document"]["level"]["buildings"]:
            self.assertEqual(row, original_rows[row["id"]])
        self.assertEqual(engine_probe.digest(full["document"]), before)

    def test_hidden_prior_excludes_experimental_validation_and_test_bases(self):
        excluded = {"Base07", "Base10", *(f"Base{i:02}" for i in range(17, 22))}
        self.assertTrue(excluded.isdisjoint(hidden_scenarios.PRIOR_BASES))
        prior = hidden_scenarios.build_prior()
        data, tables = hidden_scenarios.catalogue()
        raw, profiles = hidden_scenarios.load_base(hidden_scenarios.DATA / "bases/Base07.json")
        visible, _ = lookahead.public_layout(raw, profiles, tables)
        first = hidden_scenarios.sample_layout(visible, prior, seed=101)
        self.assertEqual(first, hidden_scenarios.sample_layout(visible, prior, seed=101))
        self.assertNotEqual(first, hidden_scenarios.sample_layout(visible, prior, seed=102))
        length = len(visible["boards"][0]["items"])
        self.assertEqual(first["boards"][0]["items"][:length], visible["boards"][0]["items"])
        self.assertEqual(len(first["boards"][0]["items"])-length, sum(v["count"] for v in prior.values()))

    def test_delta(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"trajectory.gz"
            initial = dict(actors=[dict(id=4)], buildings={5:(1,100,100)}, stars=0, destruction=0)
            battle = SimpleNamespace(state=initial, tick=0)
            env = SimpleNamespace(battle=battle, done=False, cards=[dict(kind="wait")],
                                  setup=dict(army={}, document={"level": {"v2rseed": 112, "tgseed": 0,
                                      "respawnVars": {"respawnSeed": 112}}}, scene=dict(objects=[])))
            with Recorder(path,{}) as record:
                record(env,None)
                env.done, env.actions = True, [(0,0)]
                battle.tick = 6
                battle.state = dict(initial, buildings={5:(1,0,100)}, actors=[])
                record(env, .1)
            start, end = frames(path)
            self.assertEqual(start["buildings"][5][1],100)
            self.assertEqual(end["actors"],{})
            self.assertEqual(end["destroyed"],[5])
            with gzip.open(path,"rt") as file:
                lines = file.readlines()
            self.assertEqual(json.loads(lines[0])["replay_seeds"],
                             {"v2rseed": 112, "tgseed": 0, "respawnSeed": 112})
            with gzip.open(path,"wt") as file:
                file.writelines(lines[:-1])
            with self.assertRaises(ValueError):
                list(frames(path))
