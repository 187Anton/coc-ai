"""Regression tests for the standalone archive and pool evaluation."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
import evaluate_v4 as e


def pack(value):
    return zlib.compress(json.dumps(value).encode())


def outcome(stars, damage, tick=100, valid=True):
    return dict(stars=stars,destruction=damage,tick=tick,valid=valid)


class PoolTests(unittest.TestCase):
    def test_exact_random_pair_and_public_ties(self):
        rows=[dict(public=outcome(1,50),actual=outcome(3,100),model_score=0),
              dict(public=outcome(1,50),actual=outcome(0,20),model_score=1),
              dict(public=outcome(0,20),actual=outcome(2,70),model_score=2)]
        result=e.pool_metrics(rows,[2,1,0])
        self.assertEqual(result["unordered_pairs"],3)
        self.assertEqual(result["public_tied_pairs"],1)
        self.assertAlmostEqual(result["random_pair"]["mean_stars"],1.5)
        self.assertAlmostEqual(result["random_single"]["mean_stars"],5/3)
        self.assertEqual(result["model_regret"],[1,30])
        self.assertTrue(result["model_missed_triple"])
        self.assertEqual(result["top_k"]["3"]["oracle_score"],(3,100))
        self.assertEqual(result["learned_vs_random_single"]["wins"],1)
        self.assertEqual(result["learned_vs_random_single"]["losses"],1)
        self.assertEqual(result["learned_vs_random_single"]["ties"],1)
        self.assertEqual(result["learned_top_two_vs_random_pair"]["ties"],3)

    def test_eighteen_candidates(self):
        rows=[dict(public=outcome(i%3,20+i),actual=outcome(i%3,20+i),model_score=i)
              for i in range(18)]
        result=e.pool_metrics(rows,list(reversed(range(18))))
        self.assertEqual(result["unordered_pairs"],153)
        self.assertEqual(result["random_pair"]["games"],306)
        self.assertEqual(result["public_ranking"]["spearman"],1)
        self.assertEqual(result["public_ranking"]["accuracy"],1)

    def test_frozen_schedule_interleaves_layouts(self):
        bases=e.VALIDATION
        self.assertEqual(e.evaluation_schedule("frozen",(11,12),{}),
                         [(b,s) for s in (11,12) for b in bases])
        historical={b:i for i,b in enumerate(bases)}
        self.assertEqual(e.evaluation_schedule("historical",(11,12),historical),
                         list(historical.items()))

    def test_native_summary_reuses_complete_pools_only(self):
        rows=[dict(id=str(i), public=outcome(i,30+10*i), actual=outcome(i,30+10*i),model_score=i)
              for i in range(3)]
        metrics=e.pool_metrics(rows,[2,1,0])
        result=dict(status="time_limit",plan=dict(pool=3, mode="frozen",seeds=[10,20],
                    historical_seeds={}),pools=[
                    dict(base="Base17",seed=10,entries=rows,metrics=metrics)],
                    partial=dict(base="Base18",seed=10,entries=[]))
        summary=e.native_summary(result)
        self.assertEqual(summary["complete_pools"],1)
        self.assertEqual(summary["expected_pools"],6)
        self.assertEqual(len(summary["missing"]),5)
        self.assertEqual(len(summary["exact_comparisons"]),2)
        oracle=next(r for r in summary["overall"] if r["mode"]=="oracle")
        self.assertEqual(oracle["mean_stars"],2)
        self.assertIsNone(oracle["layout_sd_stars"])
        self.assertEqual(oracle["mean_within_layout_seed_sd_stars"],0)
        # No reserved-test data may be accepted in a development report.
        result["pools"][0]["base"]="Base20"
        with self.assertRaises(ValueError):
            e.native_summary(result)

    def test_constant_scores_and_incomplete_pool(self):
        rows=[dict(public=outcome(2,70),actual=outcome(2,70),model_score=1)]*2
        result=e.pool_metrics(rows,[0,1])
        self.assertIsNone(result["model_ranking"]["spearman"])
        self.assertIsNone(result["model_ranking"]["accuracy"])
        with self.assertRaises(ValueError):
            e.pool_metrics(rows,[0,0])
        with self.assertRaises(ValueError):
            e.pool_metrics([dict(public=outcome(1,50))],[0])

    def test_invalid_is_zero_in_metrics_but_loses_selection(self):
        invalid=outcome(3,100,valid=False)
        self.assertEqual(e.score(invalid),(0,0))
        self.assertLess(e.selection_rank(invalid),e.selection_rank(outcome(0,0)))
        self.assertEqual(e.summarize([invalid,outcome(3,100)])["mean_stars"],1.5)

    def test_observed_cache_is_explicitly_a_subset(self):
        rows = {(0, "Base17", "strategy_actual:a"): outcome(3, 100),
                (0, "Base17", "strategy_hypothesis:a"): outcome(2, 70),
                (0, "Base17", "strategy_actual:b"): outcome(1, 50),
                (0, "Base20", "strategy_actual:x"): outcome(3, 100)}
        result = e.observed_cache_coverage(rows, 18)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["matched_records"], 1)
        self.assertEqual(result[0]["actual_records"], 2)
        self.assertEqual(result[0]["expected_pool_size"], 18)
        self.assertIn("not verified", result[0]["note"])

    def test_command_diagnostics_do_not_use_invalid_commands(self):
        cards = [dict(name="Balloon Squad", kind="squad", count=3),
                 dict(name="Grand Warden", kind="hero", count=1)]
        row = dict(outcome(2, 70), commands=[[100, "Balloon Squad", 25*50],
                                            [120, "Grand Warden", 25*50]])
        result = e.command_diagnostics(row, cards)
        self.assertEqual(result["entry_side"], "west")
        self.assertEqual(result["warden_minus_first_balloon_ticks"], 20)
        self.assertEqual(result["remaining_command_inventory"]["Balloon Squad"], 2)
        self.assertIsNone(e.command_diagnostics(dict(row, valid=False), cards))

    def test_timed_command_identity(self):
        cards=[dict(kind="wait",source=16),dict(kind="wait",source=64),
               dict(kind="hero_ability"),dict(kind="troop")]
        self.assertEqual(e.timed_commands([(1,5),(2,99),(3,50)],cards),
                         e.timed_commands([(0,0)]*4+[(2,0),(3,50),(0,0)],cards))


class ArchiveTests(unittest.TestCase):
    def test_sqlite_read_only_snapshot_and_budget_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"experience.sqlite"
            with sqlite3.connect(path) as db:
                db.executescript("CREATE TABLE meta(key,value); CREATE TABLE rounds(cycle,payload);"
                                 "CREATE TABLE evaluations(cycle,base,mode,payload);"
                                 "CREATE TABLE experience(id,base,setup,candidate,payload);")
                db.execute("INSERT INTO meta VALUES(?,?)",("config",pack({"project":"revision"})))
                modes={"strategy_search":dict(score=[2,90],valid=True,simulations=3),
                       "strategy_search_control":dict(score=[2,70],valid=True,simulations=3),
                       "strategy_mixed_control":dict(score=[3,100],valid=True,simulations=2)}
                report=dict(cycle=1,validation={"Base17":modes,"Base20":modes},
                            metrics={m:dict(mean_stars=2,mean_damage=90,triples=0) for m in modes})
                db.execute("INSERT INTO rounds VALUES(?,?)",(1,pack(report)))
                db.execute("INSERT INTO evaluations VALUES(?,?,?,?)",(1,"Base17","strategy_search",
                            pack(dict(stars=2,destruction=90,valid=True,ranker_ready=True,simulations=3))))
                db.execute("INSERT INTO experience VALUES(?,?,?,?,?)",("id","Base04","setup",
                            pack({"kind":"macro"}),pack(outcome(3,100))))
                db.execute("INSERT INTO experience VALUES(?,?,?,?,?)",("test","Base20","setup",
                            pack({"kind":"macro"}),pack(outcome(3,100))))
            before=hashlib.sha256(path.read_bytes()).digest()
            run=e.inspect_run(root)
            self.assertEqual(before,hashlib.sha256(path.read_bytes()).digest())
            self.assertEqual(run["completed_rounds"],1)
            self.assertEqual(len(run["experience_population"]),1)
            self.assertTrue(all(row["base"]=="Base17" for row in run["per_base"]))
            comparisons=[r for r in run["comparisons"] if r["base"]=="all"]
            self.assertEqual(len(comparisons),1)
            self.assertEqual(comparisons[0]["wins"],1)
            self.assertEqual(comparisons[0]["destruction_delta"],20)
            with e.archive(path) as db:
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("DELETE FROM meta")

    def test_coarse_grid_uses_only_legal_fine_cells(self):
        from profile_v4_archive import coarse_representatives, grid_precision
        self.assertEqual(coarse_representatives([1,50,51,102]),
                         {1:1,50:1,51:1,102:102})
        static=dict(deployable_cells=[1,50,51,102],
                    cards=[dict(kind="troop"),dict(kind="spell"),dict(kind="wait")])
        r=grid_precision(static,[dict(card=0,cell=51),dict(card=0,cell=0),
                                 dict(card=1,cell=51),dict(card=2,cell=0)])
        self.assertEqual(r["deploy"]["coarse_bins"],2)
        self.assertEqual(r["deploy"]["illegal_archived_actions"],1)
        self.assertEqual(r["deploy"]["max_distance_tiles"],1)
        self.assertEqual(r["spell"]["exact_fine_fraction"],0.25)

    def test_profile_ranker_scan_is_training_only(self):
        from profile_v4_archive import compact_ranker_rows
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE experience(id,base,setup,candidate,payload)")
            db.execute("INSERT INTO experience VALUES(?,?,?,?,?)",
                       ("offline","Base04","s",pack({"features":[1,2]}),pack(outcome(2,70))))
            db.execute("INSERT INTO experience VALUES(?,?,?,?,?)",
                       ("public","Base05","s",pack({"public_features":[1,2,3]}),pack(outcome(1,60))))
            rows,samples,stats=compact_ranker_rows(db)
            self.assertEqual(len(samples),2)
            self.assertEqual(stats["rows"],2)
            self.assertEqual(rows["public"][0][3]["features"],[1,2,3])
            self.assertEqual(rows["offline"][0][4]["stars"],2)
            db.execute("INSERT INTO experience VALUES(?,?,?,?,?)",
                       ("heldout","Base20","s",pack({"features":[1,2]}),pack(outcome(3,100))))
            with self.assertRaises(ValueError):
                compact_ranker_rows(db)

    def test_console_does_not_invent_per_base_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"source.txt"
            path.write_text('ROUND 7 {"metrics":{"standalone":{"mean_stars":0,"mean_damage":9,"triples":0}}}\n'
                            'PROGRESS {"completed_rounds":7}\n')
            row=e.inspect_console(path)
            self.assertEqual(row["completed_rounds_observed"],1)
            self.assertEqual(row["progress"]["completed_rounds"],7)
            self.assertEqual(row["per_base"],[])
            self.assertIsNone(row["curves"][0]["valid"])

    def test_discovery_keeps_runs_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ("run01","run02"):
                path=root/name
                path.mkdir()
                (path/"report.json").write_text("[]")
            self.assertEqual([x.name for x in e.discover([root])],["run01","run02"])


if __name__=="__main__":
    unittest.main()
