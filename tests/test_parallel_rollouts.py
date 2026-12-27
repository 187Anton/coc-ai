"""Process-parallel battles and batched policy inference with the synthetic worker."""
import contextlib
import functools
import io
import os
import time
import unittest

import torch

import support  # noqa: F401  (sets the import paths)
import benchmark_simulation as bench
import continuous
import continuous_policy
import continuous_strategy
from batched_policy import choose_batch, rollout_batch
from rollout_pool import RolloutPool, TaskError, WorkerLost, task_seed
from synthetic_engine import SyntheticEngine

BASES = ("Base04", "Base08")
FACTORY = functools.partial(bench.make_engine, "synthetic", 0.0)


def fail_task(context, task):
    if task == "fail":
        raise ValueError("planned failure")
    return task


def exit_task(context, task):
    if task == "exit":
        os._exit(3)
    time.sleep(0.2)
    return task


def pid_task(context, task):
    return os.getpid(), [child for child in os.listdir("/proc") if child.isdigit()]


class Args:
    pool = 6
    model = None
    temperature = 1.0


class RolloutPoolTests(unittest.TestCase):
    def tasks(self, mode, count):
        return bench.build_tasks(mode, BASES, count, 99, Args())

    def outcomes(self, workers, mode, count=4):
        with RolloutPool(workers, FACTORY) as pool:
            rows = pool.map(bench.run_task, self.tasks(mode, count))
        return [(row["task"], row["outcome_digest"]) for row in rows]

    def test_results_do_not_depend_on_worker_count(self):
        for mode in ("D", "F"):
            with self.subTest(mode=mode):
                single = self.outcomes(1, mode)
                self.assertEqual(single, self.outcomes(2, mode))
                self.assertEqual(single, self.outcomes(3, mode))
                self.assertEqual([task["id"] for task in self.tasks(mode, 4)], [row[0] for row in single])

    def test_failed_task_is_reported_with_its_index(self):
        for workers in (1, 2):
            with RolloutPool(workers, FACTORY) as pool:
                with self.assertRaisesRegex(TaskError, "Task 2 failed: ValueError"):
                    pool.map(fail_task, ["a", "b", "fail", "c"])
                self.assertEqual(pool.map(fail_task, ["x", "y"]), ["x", "y"])

    def test_lost_worker_is_reported_and_processes_end(self):
        pool = RolloutPool(2, FACTORY)
        children = {pid for pid, _ in pool.map(pid_task, range(4))}
        with self.assertRaisesRegex(WorkerLost, "Unfinished tasks"):
            pool.map(exit_task, ["a", "exit", "b", "c"])
        pool.close()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and any(os.path.exists(f"/proc/{pid}") for pid in children):
            time.sleep(0.1)
        self.assertFalse([pid for pid in children if os.path.exists(f"/proc/{pid}")
                          and "Z" not in open(f"/proc/{pid}/stat").read().split()[2]])

    def test_task_seeds_are_stable_and_distinct(self):
        self.assertEqual(task_seed(5, "D", "Base04", 3), task_seed(5, "D", "Base04", 3))
        seeds = {task_seed(5, "D", base, index) for base in BASES for index in range(50)}
        self.assertEqual(len(seeds), 100)


class BatchedPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = contextlib.ExitStack()
        cls.engine = cls.stack.enter_context(SyntheticEngine(3))
        with contextlib.redirect_stdout(io.StringIO()):
            cls.public, _ = continuous_strategy.public_env(cls.engine, "Base04", True)
            cls.envs = [continuous.setup_for(cls.engine, "Base04")[0] for _ in range(3)]
        torch.manual_seed(0)
        cls.model = continuous_policy.new_model(cls.public.cards)
        cls.model.eval()

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()

    def test_lockstep_rollouts_match_sequential_rollouts(self):
        for temperature in (0.0, 1.0):
            seeds = [11, 12, 13]
            sequential = [continuous_policy.rollout(self.envs[0], self.public, self.model, seed, temperature)
                          for seed in seeds]
            for threads in (False, True):
                batched = rollout_batch(self.envs, self.public, self.model, seeds, temperature, threads=threads)
                self.assertEqual(sequential, batched)

    def test_batched_choice_matches_single_choice(self):
        env = self.envs[0]
        env.reset(observe=False)
        view = continuous_policy.View(env, self.public)
        frames, single = [], []
        generator = torch.Generator().manual_seed(4)
        while not env.done and len(frames) < 40:
            frame = view.frame()
            frames.append(frame)
            single.append(continuous_policy.choose(self.model, view, frame, torch.Generator().manual_seed(len(frames)),
                                                   1.0))
            card, cell = continuous_policy.choose(self.model, view, frame, generator, 1.0)
            if not env.card_mask()[card] or not env.cell_mask(card)[cell]:
                card, cell = 0, 0
            view.record(frame, card, cell)
            env.step((card, cell), observe=False)
        env.close()
        generators = [torch.Generator().manual_seed(index + 1) for index in range(len(frames))]
        self.assertEqual(single, choose_batch(self.model, [view] * len(frames), frames, generators, 1.0))


class BenchmarkSmokeTest(unittest.TestCase):
    def test_synthetic_benchmark_writes_all_outputs(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run"
            with contextlib.redirect_stdout(io.StringIO()):
                bench.main(["--engine", "synthetic", "--battles", "2", "--workers", "1", "--modes", "A", "D",
                            "--sections", "components", "prefix", "--bases", "Base04", "--prefix-plans", "1",
                            "--prefix-seconds", "10", "--pool", "4", "--allow-busy", "--out", str(out)])
            for name in ("benchmark.json", "summary.csv", "summary.md", "battles.csv"):
                self.assertTrue((out / name).is_file(), name)
            import json
            report = json.loads((out / "benchmark.json").read_text())
            self.assertEqual(report["status"], "completed")
            self.assertTrue(all(row["identical_to_original"] for row in report["components"]))
            self.assertTrue(all(row["states_equal"] for row in report["prefix"]))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            bench.main(["--engine", "synthetic", "--bases", "Base20", "--out", "unused"])


if __name__ == "__main__":
    unittest.main()
