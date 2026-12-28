#!/usr/bin/env python3
"""Reproducible throughput benchmarks of the simulation pipeline.

Execution modes, measured separately:

  A  native batch run of fixed command sequences (one RUN request per battle)
  B  fixed action lists replayed through LaloEnv (replay_search.execute)
  C  fixed action lists through LaloEnv with an observation tensor per step
  D  complete reactive V4 controller (continuous_strategy.play, visible combat)
  E  neural public policy (continuous_policy.rollout)
  F  random valid actions through LaloEnv with observation tensors (PPO proxy)

Further sections: "components" runs D with each observation optimization
reverted to the original code, "inference" times network inference for several
batch sizes, "vector" plays E battles in lockstep with batched inference and
"prefix" measures the cost of replaying a battle prefix.

--engine synthetic replaces the native worker with experiments/synthetic_worker.py.
Its battle results and throughput are not native measurements.

Example (Codespace):

  .venv/bin/python experiments/benchmark_simulation.py --bases Base04 Base08 Base12 \\
      --battles 12 --workers 1 2 --out results/performance/codespace-01
"""
import argparse
import contextlib
import csv
import functools
import io
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from copy import copy
from datetime import datetime, timezone
from pathlib import Path

import _paths  # noqa: F401  (import paths)

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "experiments"))
sys.path.insert(0, str(REPOSITORY / "tests"))        # frozen original code for the "components" section

import numpy as np  # noqa: E402

MODES = {"A": "native_fixed_commands", "B": "replay_fixed_actions", "C": "env_fixed_actions_observed",
         "D": "reactive_v4_controller", "E": "neural_policy", "F": "random_actions_observed"}
SECTIONS = ("components", "inference", "vector", "prefix", "storage")
HELD_OUT = ("Base20", "Base21")
DEFAULT_BASES = ("Base04", "Base08", "Base12")
VARIANTS = ("original", "without_provider_cache", "without_observe_skip", "without_view_keys", "optimized")
TRAINING_PATTERN = ("continuous.py", "improve.py", "learn.py", "multi2.py", "multi3.py", "evaluate_v4.py",
                    "replay_search.py", "attack_search.py", "phase_search.py", "benchmark_simulation.py")
PROJECTION_BATTLES = (10_000, 50_000, 100_000, 250_000, 500_000, 520_000, 1_000_000)


# ---------------------------------------------------------------------------
# Environment description
# ---------------------------------------------------------------------------

def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def command_output(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_state(root):
    return dict(revision=command_output("git", "-C", str(root), "rev-parse", "HEAD"),
                branch=command_output("git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"),
                dirty=bool(command_output("git", "-C", str(root), "status", "--porcelain")))


def environment(engine_kind):
    import torch
    cpu_model = next((line.split(":", 1)[1].strip() for line in (read("/proc/cpuinfo") or "").splitlines()
                      if line.startswith("model name")), platform.processor())
    meminfo = {line.split(":")[0]: line.split(":")[1].strip() for line in (read("/proc/meminfo") or "").splitlines()
               if ":" in line}
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    packages = {}
    for name in ("numpy", "torch", "jsonschema", "orjson", "psutil"):
        try:
            packages[name] = __import__(name).__version__
        except ImportError:
            packages[name] = None
    from engine_live import ENGINE_DIR
    return dict(
        timestamp=datetime.now(timezone.utc).isoformat(), host=platform.node(), platform=platform.platform(),
        python=sys.version, executable=sys.executable, cpu_model=cpu_model, machine=platform.machine(),
        logical_cpus=os.cpu_count(), affinity_cpus=affinity,
        physical_cores=len({line for line in (read("/proc/cpuinfo") or "").splitlines()
                            if line.startswith("core id")}) or None,
        cgroup_cpu_max=read("/sys/fs/cgroup/cpu.max"), cgroup_memory_max=read("/sys/fs/cgroup/memory.max"),
        mem_total=meminfo.get("MemTotal"), mem_available=meminfo.get("MemAvailable"),
        load_average=os.getloadavg(), packages=packages,
        torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
        torch_parallel_info=torch.__config__.parallel_info(),
        cuda_available=torch.cuda.is_available(),
        gpu=command_output("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"),
        thread_variables={name: os.environ.get(name) for name in
                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        docker=command_output("docker", "version", "--format", "{{.Server.Version}}"),
        engine_kind=engine_kind, project=git_state(REPOSITORY), engine=git_state(ENGINE_DIR))


def ancestors():
    """This process and its parents, which must not count as competing runs."""
    chain, pid = set(), os.getpid()
    while pid > 1 and pid not in chain:
        chain.add(pid)
        stat = read(f"/proc/{pid}/stat")
        if not stat:
            break
        pid = int(stat.rsplit(")", 1)[1].split()[1])
    return chain


def active_training():
    """Other Python processes that run training, evaluation or benchmark scripts."""
    if not Path("/proc").is_dir():
        return None
    found, own = [], ancestors()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in own:
            continue
        try:
            arguments = [part.decode(errors="replace") for part in (entry / "cmdline").read_bytes().split(b"\0") if part]
        except OSError:
            continue
        if not arguments or "python" not in Path(arguments[0]).name:
            continue
        if any(Path(argument).name in TRAINING_PATTERN for argument in arguments[1:]):
            found.append(dict(pid=int(entry.name), command=" ".join(arguments)[:300]))
    return found


def cpu_jiffies():
    fields = (read("/proc/stat") or "cpu 0 0 0 0").splitlines()[0].split()[1:]
    values = [int(value) for value in fields]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


# ---------------------------------------------------------------------------
# Instrumentation (installed in every process that runs tasks)
# ---------------------------------------------------------------------------

class Counters:
    def __init__(self):
        self.values = dict(engine_requests=0, live_requests=0, run_requests=0, load_requests=0,
                           responses=0, response_bytes=0, frame_responses=0, env_observations=0,
                           env_tracking_updates=0, provider_observations=0, native_simulation_us=0)
        self._last_simulation = 0

    def snapshot(self):
        return dict(self.values)

    @staticmethod
    def delta(after, before):
        return {key: after[key] - before.get(key, 0) for key in after}


COUNTERS = Counters()
_INSTALLED = False


class CountingJson:
    """Stands in for the json module inside clash_sim to count transferred bytes."""

    def __init__(self, module):
        self._module = module

    def __getattr__(self, name):
        return getattr(self._module, name)

    def loads(self, text, *args, **kwargs):
        value = self._module.loads(text, *args, **kwargs)
        counts = COUNTERS.values
        counts["responses"] += 1
        counts["response_bytes"] += len(text)
        if isinstance(value, dict):
            if "frame" in value or "frames" in value:
                counts["frame_responses"] += 1
            simulated = value.get("simulationMicroseconds")
            if isinstance(simulated, int):
                previous = COUNTERS._last_simulation
                counts["native_simulation_us"] += simulated - previous if simulated >= previous else simulated
                COUNTERS._last_simulation = simulated
        return value


def install_counters():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    import json as json_module
    import clash_sim
    import game_state
    import lalo_env
    clash_sim.json = CountingJson(json_module)
    request = clash_sim._Worker.request

    def counted_request(self, header, data=b""):
        counts = COUNTERS.values
        counts["engine_requests"] += 1
        operation = header.split(" ", 1)[0]
        if operation == "LIVE":
            counts["live_requests"] += 1
        elif operation == "RUN":
            counts["run_requests"] += 1
        elif operation == "LOAD":
            counts["load_requests"] += 1
            COUNTERS._last_simulation = 0
        return request(self, header, data)

    clash_sim._Worker.request = counted_request
    for cls, name, key in ((lalo_env.LaloEnv, "_observe", "env_observations"),
                           (lalo_env.LaloEnv, "_track", "env_tracking_updates"),
                           (game_state.EngineStateProvider, "observe", "provider_observations")):
        original = getattr(cls, name)

        def counted(self, *args, _original=original, _key=key, **kwargs):
            COUNTERS.values[_key] += 1
            return _original(self, *args, **kwargs)

        setattr(cls, name, counted)


# ---------------------------------------------------------------------------
# Engines and per-process preparation
# ---------------------------------------------------------------------------

def make_engine(kind, tick_us):
    if kind == "synthetic":
        from synthetic_engine import SyntheticEngine
        return SyntheticEngine(1, tick_us=tick_us)
    from engine_live import Engine
    return Engine(1)


def quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def actual_env(context, base, variant="optimized"):
    import continuous
    import multi3
    key = ("actual", base, variant == "original" or variant == "without_observe_skip")
    if key not in context.cache:
        if key[2]:
            from reference_observation import ReferenceEnv

            class LegacyCallEnv(ReferenceEnv):
                def reset(self, *, observe=True):
                    return super().reset()

                def step(self, action, *, skipped_placement=False, observe=True):
                    return super().step(action, skipped_placement=skipped_placement)

            setup, _ = quiet(multi3.prepare, context.engine, f"bases/{base}.json")
            env = LegacyCallEnv(context.engine, setup)
            env.full_horizon = True
        else:
            env, _, _ = quiet(continuous.setup_for, context.engine, base)
        context.cache[key] = env
    return context.cache[key]


def public_state(context, base, pool_size):
    import continuous_strategy
    key = ("public", base)
    if key not in context.cache:
        public, layout = quiet(continuous_strategy.public_env, context.engine, base, True)
        pool = continuous_strategy.candidates(public, layout, base, "benchmark", 7001 + int(base[-2:]),
                                              pool_size, lambda *_: [0.0])
        context.cache[key] = (public, layout, pool)
    return context.cache[key]


def policy_model(context, base, model_path):
    import torch
    import continuous_policy
    key = ("model", base)
    if key not in context.cache:
        public, _, _ = public_state(context, base, 1)
        torch.manual_seed(0)
        model = continuous_policy.new_model(public.cards)
        if model_path:
            from policy import LaloNet
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            model = LaloNet(**state["settings"])
            model.load_state_dict(state["weights"])
        model.eval()
        context.cache[key] = model
    return context.cache[key]


@contextlib.contextmanager
def variant_patches(variant):
    """Revert selected observation optimizations to the frozen original code."""
    from unittest import mock
    import observe_plans
    from reference_observation import ReferenceProvider, ReferencePublicView
    patches = []
    if variant in ("original", "without_provider_cache"):
        patches.append(mock.patch.object(observe_plans, "EngineStateProvider", ReferenceProvider))
    if variant in ("original", "without_view_keys"):
        patches.append(mock.patch.object(observe_plans, "PublicView", ReferencePublicView))
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        yield


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def run_task(context, task):
    """Play one complete battle. Returns the outcome and the measured costs."""
    install_counters()
    import continuous_policy
    import continuous_strategy
    import replay_search
    mode, base, seed, payload = task["mode"], task["base"], task["seed"], task.get("payload")
    variant = task.get("variant", "optimized")
    before = COUNTERS.snapshot()
    worker_before = context.engine.pool.memory()[0]
    cpu_before, started = time.process_time(), time.perf_counter()
    steps = decisions = 0
    if mode == "A":
        import replay_benchmark
        env = actual_env(context, base)
        document = replay_benchmark.document(env, payload["actions"], payload["tick"])
        native = context.engine.pool.run(document)
        outcome = dict(stars=native["stars"], destruction=native["destruction"], tick=native["finalTick"])
        decisions = len(payload["actions"])
    elif mode in ("B", "C"):
        env = actual_env(context, base)
        if mode == "B":
            result = replay_search.execute(env, payload["actions"])
            steps = len(env.actions)
            env.close()
        else:
            env.reset()
            try:
                for action in payload["actions"]:
                    if env.done:
                        break
                    env.step(action)
                while not env.done:
                    env.step((1, 0))
                steps = len(env.actions)
                result = dict(env.battle.state)
            finally:
                env.close()
        outcome = dict(stars=result["stars"], destruction=result["destruction"], tick=result.get("tick"))
        decisions = steps
    elif mode == "D":
        public, layout, pool = public_state(context, base, task["pool"])
        env = actual_env(context, base, variant)
        with variant_patches(variant):
            result = continuous_strategy.play(env, public, layout, pool[seed % len(pool)])
        steps = decisions = len(result["planned"])
        outcome = dict(stars=result["stars"], destruction=result["destruction"], tick=result["tick"],
                       actions=result["planned"], skipped=len(result["skipped"]), rejected=len(result["rejected"]),
                       commands=result["commands"])
    elif mode == "E":
        public, _, _ = public_state(context, base, task["pool"])
        model = policy_model(context, base, task.get("model"))
        env = actual_env(context, base)
        result = continuous_policy.rollout(env, public, model, seed, task.get("temperature", 1.0))
        steps = decisions = len(result["actions"])
        outcome = dict(stars=result["stars"], destruction=result["destruction"], tick=result["tick"],
                       actions=result["actions"], valid=result["valid"])
    elif mode == "F":
        env = actual_env(context, base)
        rng = np.random.default_rng(seed)
        env.reset()
        try:
            while not env.done:
                if rng.random() < 0.7:
                    card = int(rng.integers(2))
                else:
                    card = int(rng.choice(np.flatnonzero(env.card_mask())))
                cell = int(rng.choice(np.flatnonzero(env.cell_mask(card))))
                env.step((card, cell))
            steps = decisions = len(env.actions)
            state = env.battle.state
            outcome = dict(stars=state["stars"], destruction=state["destruction"], tick=state["tick"],
                           actions=list(env.actions))
        finally:
            env.close()
    else:
        raise ValueError(f"Unknown mode {mode}")
    wall = time.perf_counter() - started
    cpu = time.process_time() - cpu_before
    worker_after = context.engine.pool.memory()[0]
    counters = Counters.delta(COUNTERS.snapshot(), before)
    return dict(task=task.get("id"), mode=mode, variant=variant, base=base, seed=seed, wall_s=wall,
                python_cpu_s=cpu, worker_cpu_s=(worker_after.get("cpuNs", 0) - worker_before.get("cpuNs", 0)) / 1e9,
                steps=steps, decisions=decisions, outcome=outcome,
                outcome_digest=digest_outcome(outcome), counters=counters,
                python_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1024 if sys.platform == "darwin" else 1),
                worker_peak_rss_kib=worker_after.get("peakRssKiB"), pid=os.getpid())


def digest_outcome(outcome):
    from engine_probe import digest
    return digest(outcome)


def warm_task(context, task):
    """Start-up work done once per process: engine connection, setups, candidate pools."""
    install_counters()
    started = time.perf_counter()
    for base in task["bases"]:
        actual_env(context, base)
        public_state(context, base, task["pool"])
    return dict(pid=os.getpid(), setup_s=time.perf_counter() - started)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = int(position), min(int(position) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize(rows, wall, jiffies, workers):
    total, idle = jiffies
    hertz = os.sysconf("SC_CLK_TCK")
    walls = [row["wall_s"] for row in rows]
    ticks = sum(row["outcome"].get("tick") or 0 for row in rows)
    counters = {}
    for row in rows:
        for key, value in row["counters"].items():
            counters[key] = counters.get(key, 0) + value
    battles = len(rows)
    busy_cpu_s = (total - idle) / hertz if total else None
    return dict(
        battles=battles, workers=workers, wall_s=wall,
        battles_per_s=battles / wall if wall else None,
        steps_per_s=sum(row["steps"] for row in rows) / wall if wall else None,
        decisions_per_s=sum(row["decisions"] for row in rows) / wall if wall else None,
        simulated_seconds_per_s=ticks * 0.016 / wall if wall else None,
        battle_s_median=statistics.median(walls) if walls else None, battle_s_p95=percentile(walls, 0.95),
        battle_s_stdev=statistics.stdev(walls) if len(walls) > 1 else 0.0,
        python_cpu_s_per_battle=statistics.mean(row["python_cpu_s"] for row in rows) if rows else None,
        worker_cpu_s_per_battle=statistics.mean(row["worker_cpu_s"] for row in rows) if rows else None,
        native_simulation_s_per_battle=counters.get("native_simulation_us", 0) / 1e6 / battles if battles else None,
        system_busy_cpu_s=busy_cpu_s, system_cpu_utilization=(total - idle) / total if total else None,
        system_busy_cpu_s_per_battle=busy_cpu_s / battles if battles and total else None,
        python_peak_rss_kib=max((row["python_peak_rss_kib"] for row in rows), default=None),
        worker_peak_rss_kib=max((row["worker_peak_rss_kib"] or 0 for row in rows), default=None),
        counters=counters, counters_per_battle={k: v / battles for k, v in counters.items()} if battles else {},
        unique_simulations=len({(row["base"], row["outcome_digest"], json.dumps(row["outcome"].get("actions")))
                                for row in rows}),
        cache_hits=0, mean_stars=statistics.mean(row["outcome"]["stars"] for row in rows) if rows else None,
        mean_destruction=statistics.mean(row["outcome"]["destruction"] for row in rows) if rows else None)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

class Budget:
    def __init__(self, minutes):
        self.deadline = time.monotonic() + minutes * 60 if minutes else None

    def left(self):
        return self.deadline is None or time.monotonic() < self.deadline


def build_tasks(mode, bases, battles, seed, args, *, variant="optimized", plans=None, offset=0):
    from rollout_pool import task_seed
    tasks = []
    for index in range(battles):
        base = bases[index % len(bases)]
        task = dict(id=f"{mode}-{variant}-{offset + index}", mode=mode, base=base, variant=variant,
                    seed=task_seed(seed, mode, base, offset + index) % (2 ** 31), pool=args.pool,
                    model=str(args.model) if args.model else None, temperature=args.temperature)
        if mode == "D":
            task["seed"] = offset + index
        if mode in ("A", "B", "C"):
            plan = plans[index % len(plans)]
            task["base"] = plan["base"]
            task["payload"] = plan
        tasks.append(task)
    return tasks


def timed(pool, tasks):
    from rollout_pool import RolloutPool  # noqa: F401
    jiffies_before = cpu_jiffies()
    started = time.perf_counter()
    rows = pool.map(run_task, tasks)
    wall = time.perf_counter() - started
    after = cpu_jiffies()
    return rows, wall, (after[0] - jiffies_before[0], after[1] - jiffies_before[1])


def run_modes(args, factory, report, budget):
    from rollout_pool import RolloutPool
    plans = None
    reference = {}
    for workers in args.workers:
        if not budget.left():
            report["skipped"].append(f"workers={workers}: time budget")
            continue
        started = time.perf_counter()
        with RolloutPool(workers, factory) as pool:
            warm = pool.map(warm_task, [dict(bases=args.bases, pool=args.pool)] * workers)
            startup = time.perf_counter() - started
            report["startup"].append(dict(workers=workers, pool_start_s=startup, processes=warm))
            if plans is None and (set(args.modes) & {"A", "B", "C"} or "prefix" in args.sections):
                # Fixed action lists come from reactive plays of the same seeds (untimed).
                prepared = pool.map(run_task, build_tasks("D", args.bases, len(args.bases) * 2, args.seed, args,
                                                          offset=10_000))
                plans = [dict(base=row["base"], actions=row["outcome"]["actions"], tick=row["outcome"]["tick"])
                         for row in prepared]
            for mode in args.modes:
                for repeat in range(args.repeat):
                    if not budget.left():
                        report["skipped"].append(f"{mode} workers={workers} repeat={repeat}: time budget")
                        continue
                    if args.warmup:
                        pool.map(run_task, build_tasks(mode, args.bases, max(args.warmup, workers), args.seed + 1,
                                                       args, plans=plans, offset=20_000))
                    tasks = build_tasks(mode, args.bases, args.battles, args.seed, args, plans=plans)
                    rows, wall, jiffies = timed(pool, tasks)
                    summary = summarize(rows, wall, jiffies, workers)
                    digests = [row["outcome_digest"] for row in rows]
                    key = (mode, "optimized")
                    reference.setdefault(key, digests)
                    summary.update(mode=mode, name=MODES[mode], repeat=repeat,
                                   identical_to_first_configuration=digests == reference[key])
                    report["runs"].append(summary)
                    report["battles"].extend(dict(row, workers=workers, repeat=repeat) for row in rows)
                    print(f"{mode} workers={workers} repeat={repeat}: {summary['battles_per_s']:.3f} battles/s, "
                          f"{summary['steps_per_s']:.1f} steps/s, median {summary['battle_s_median']:.3f} s",
                          flush=True)
            if "components" in args.sections and workers == 1 and budget.left():
                run_components(args, pool, report, budget)
    return plans


def run_components(args, pool, report, budget):
    """Reactive controller with single optimizations reverted, same tasks for all variants."""
    outcomes = {}
    for variant in VARIANTS:
        if not budget.left():
            report["skipped"].append(f"components {variant}: time budget")
            continue
        pool.map(run_task, build_tasks("D", args.bases, max(1, args.warmup), args.seed + 2, args,
                                       variant=variant, offset=30_000))
        tasks = build_tasks("D", args.bases, args.battles, args.seed, args, variant=variant, offset=40_000)
        rows, wall, jiffies = timed(pool, tasks)
        summary = summarize(rows, wall, jiffies, 1)
        outcomes[variant] = [(row["outcome_digest"]) for row in rows]
        summary.update(mode="D", variant=variant, name="reactive_v4_controller",
                       identical_to_original=outcomes[variant] == outcomes.get("original", outcomes[variant]))
        report["components"].append(summary)
        print(f"components {variant}: {summary['battles_per_s']:.3f} battles/s, "
              f"python {summary['python_cpu_s_per_battle']:.3f} s/battle", flush=True)


def run_inference(args, factory, report):
    """Network inference for several batch sizes on observations from real battles."""
    import torch
    import continuous_policy
    from batched_policy import choose_batch
    from rollout_pool import WorkerContext
    engine = factory()
    with engine:
        install_counters()
        context = WorkerContext(engine, os.getpid())
        base = args.bases[0]
        public, _, _ = public_state(context, base, args.pool)
        model = policy_model(context, base, args.model)
        env = actual_env(context, base)
        generator = torch.Generator().manual_seed(1)
        env.reset(observe=False)
        view = continuous_policy.View(env, public)
        frames = []
        encode_s = []
        while not env.done and len(frames) < args.inference_samples:
            frame = view.frame()
            started = time.perf_counter()
            view.encode(frame)
            encode_s.append(time.perf_counter() - started)
            card, cell = continuous_policy.choose(model, view, frame, generator, 1.0)
            if not env.card_mask()[card] or not env.cell_mask(card)[cell]:
                card, cell = 0, 0
            frames.append(frame)
            view.record(frame, card, cell)
            env.step((card, cell), observe=False)
        env.close()
        encoded = [view.encode(frame) for frame in frames]
        result = dict(samples=len(frames), encode_ms_median=1e3 * statistics.median(encode_s),
                      model_parameters=sum(p.numel() for p in model.parameters()),
                      model_source=str(args.model) if args.model else "random initialization (seed 0)", runs=[])
        thread_options = sorted({1, torch.get_num_threads()})
        for threads in thread_options:
            torch.set_num_threads(threads)
            for batch in args.batch_sizes:
                if batch > len(encoded):
                    continue
                images = torch.from_numpy(np.stack([e[0] for e in encoded[:batch]]))
                numbers = torch.from_numpy(np.stack([e[1] for e in encoded[:batch]]))
                masks = torch.from_numpy(np.stack([e[2] for e in encoded[:batch]]))
                with torch.inference_mode():
                    for _ in range(3):
                        model.card_scores(*model.look(images, numbers)[:1], masks)
                    times = []
                    for _ in range(args.inference_repeat):
                        started = time.perf_counter()
                        summary, fields = model.look(images, numbers)
                        model.card_scores(summary, masks)
                        times.append(time.perf_counter() - started)
                median = statistics.median(times)
                result["runs"].append(dict(threads=threads, batch=batch, forward_ms_median=1e3 * median,
                                           forward_ms_p95=1e3 * percentile(times, 0.95),
                                           decisions_per_s=batch / median))
        torch.set_num_threads(thread_options[-1])
        # Batched against single decisions with separate random streams.
        views = [view] * len(frames)
        single = []
        for index, frame in enumerate(frames):
            single.append(continuous_policy.choose(model, view, frame, torch.Generator().manual_seed(index), 1.0))
        batched = choose_batch(model, views, frames, [torch.Generator().manual_seed(i) for i in range(len(frames))],
                               1.0)
        with torch.inference_mode():
            images = torch.from_numpy(np.stack([e[0] for e in encoded]))
            numbers = torch.from_numpy(np.stack([e[1] for e in encoded]))
            masks = torch.from_numpy(np.stack([e[2] for e in encoded]))
            together = model.card_scores(model.look(images, numbers)[0], masks)
            alone = torch.cat([model.card_scores(model.look(images[i:i + 1], numbers[i:i + 1])[0], masks[i:i + 1])
                               for i in range(len(encoded))])
            finite = torch.isfinite(alone)
            difference = float((together[finite] - alone[finite]).abs().max()) if finite.any() else 0.0
        result.update(cuda_available=torch.cuda.is_available(), max_abs_card_logit_difference=difference,
                      sampled_actions_equal=sum(a == b for a, b in zip(single, batched)),
                      sampled_actions_total=len(single))
        report["inference"] = result
        print(f"inference: {len(frames)} samples, max logit difference {difference:.2e}, "
              f"equal actions {result['sampled_actions_equal']}/{len(single)}", flush=True)


def run_vector(args, report):
    """Neural policy battles in lockstep with batched inference in one process."""
    import torch
    import continuous
    import continuous_policy
    from batched_policy import rollout_batch
    from rollout_pool import WorkerContext, task_seed
    base = args.bases[0]
    results = []
    reference = None
    for size in args.vector_sizes:
        engine = (functools.partial(_synthetic, size, args.synthetic_tick_us)() if args.engine == "synthetic"
                  else _native(size))
        with engine:
            install_counters()
            context = WorkerContext(engine, os.getpid())
            public, _, _ = public_state(context, base, args.pool)
            model = policy_model(context, base, args.model)
            torch.set_num_threads(1)
            envs = [quiet(continuous.setup_for, engine, base)[0] for _ in range(size)]
            seeds = [task_seed(args.seed, "vector", i) % (2 ** 31) for i in range(args.vector_battles)]
            rollout_batch(envs, public, model, seeds[:size], args.temperature)          # warm-up
            started = time.perf_counter()
            outcomes = []
            for first in range(0, len(seeds), size):
                chunk = seeds[first:first + size]
                outcomes += rollout_batch(envs[:len(chunk)], public, model, chunk, args.temperature)
            wall = time.perf_counter() - started
            if size == 1:
                reference = [continuous_policy.rollout(envs[0], public, model, seed, args.temperature)
                             for seed in seeds]
            same = None if reference is None else sum(
                (a["stars"], a["destruction"], a["tick"], a["actions"]) ==
                (b["stars"], b["destruction"], b["tick"], b["actions"]) for a, b in zip(outcomes, reference))
            decisions = sum(len(o["actions"]) for o in outcomes)
            results.append(dict(environments=size, battles=len(outcomes), wall_s=wall,
                                battles_per_s=len(outcomes) / wall, decisions_per_s=decisions / wall,
                                identical_to_sequential=same))
            print(f"vector {size}: {len(outcomes) / wall:.3f} battles/s, identical {same}", flush=True)
    report["vector"] = results


def _synthetic(workers, tick_us):
    from synthetic_engine import SyntheticEngine
    return SyntheticEngine(workers, tick_us=tick_us)


def _native(workers):
    from engine_live import Engine
    return Engine(workers)


def run_prefix(args, factory, report, plans):
    """Cost of rebuilding a battle prefix by replay; the engine has no state snapshots."""
    import replay_search
    from phase_search import effective
    from rollout_pool import WorkerContext
    engine = factory()
    rows = []
    with engine:
        install_counters()
        context = WorkerContext(engine, os.getpid())
        for plan in plans[: args.prefix_plans]:
            env = actual_env(context, plan["base"])
            commands = effective(plan["actions"], env.cards)
            started = time.perf_counter()
            final_tick = replay_search.execute(env, plan["actions"])["tick"]
            full_s = time.perf_counter() - started
            for seconds in args.prefix_seconds:
                target = int(seconds * 62.5)
                if target >= final_tick:
                    continue
                observed_s, observed_state = replay_prefix(engine, env, commands, target, observe=True)
                quiet_s, quiet_state = replay_prefix(engine, env, commands, target, observe=False)
                rows.append(dict(base=plan["base"], prefix_seconds=seconds, battle_ticks=final_tick,
                                 full_battle_s=full_s, prefix_observed_s=observed_s, prefix_unobserved_s=quiet_s,
                                 states_equal=observed_state == quiet_state,
                                 prefix_share_of_battle=observed_s / full_s if full_s else None))
                print(f"prefix {plan['base']} {seconds}s: observed {observed_s:.3f} s, unobserved {quiet_s:.3f} s, "
                      f"full battle {full_s:.3f} s, equal {observed_state == quiet_state}", flush=True)
    report["prefix"] = rows


def replay_prefix(engine, env, commands, target, *, observe):
    """Queue the commands up to target. Without observe, intermediate requests carry no frames."""
    battle = engine.battle(env.setup)
    started = time.perf_counter()
    with battle:
        for tick, card, cell in commands:
            if tick >= target:
                break
            if tick > battle.tick:
                if observe:
                    while battle.tick + 64 < tick:
                        battle.step_to(battle.tick + 64)
                    battle.step_to(tick)
                else:
                    native = battle.session.live_step(tick, battle.queued, buildings=False, actors=False)
                    battle.queued = []
                    battle.tick = native["finalTick"]
            spec = env.cards[card]
            if spec["kind"] == "hero_ability":
                battle.ability(spec["source"])
            else:
                battle.deploy(spec["kind"], spec["source"], cell % 50, cell // 50)
        state = battle.step_to(target)
        elapsed = time.perf_counter() - started
        comparable = dict(tick=state["tick"], stars=state["stars"], destruction=state["destruction"],
                          buildings=sorted(state["buildings"].items()),
                          actors=sorted((a["id"], a["data_id"], a["x"], a["y"], a["hp"]) for a in state["actors"]))
    return elapsed, comparable


def synthetic_archive(path, records, seed=5):
    """An archive with run04-like row counts and compressed sizes (about 2.6 kB per row)."""
    import random
    import continuous
    import continuous_store
    rng = random.Random(seed)
    store = continuous.Store(path, {})
    bases = [f"Base{number:02}" for number in range(4, 17)]
    with store.db:
        for index in range(records):
            public = index % 12 == 0
            features = [rng.uniform(-1, 1) for _ in range(209 if public else 192)]
            candidate = dict(public_features=features) if public else dict(features=features,
                                                                           params=dict(seed=index, opening=index % 5))
            actions = [[rng.randrange(22), rng.randrange(2500)] for _ in range(180)]
            row = dict(valid=rng.random() < 0.9, stars=rng.randrange(4), destruction=rng.randrange(101),
                       tick=rng.randrange(11250), actions=actions,
                       moves=[[rng.randrange(11250), "Balloon Squad", rng.randrange(50), rng.randrange(50)]
                              for _ in range(60)])
            ident = ("public-" if public else "") + f"{index:08x}"
            store.db.execute("INSERT OR IGNORE INTO experience VALUES(?,?,?,?,?)",
                             (ident, bases[index % len(bases)], "setup", continuous_store.pack(candidate),
                              continuous_store.pack(row)))
    store.close()


def run_storage(args, report):
    """Archive reads for the linear rankers, original full decode against cached inputs."""
    from contextlib import closing
    import shutil
    import sqlite3
    import tempfile
    import continuous
    import continuous_store
    import continuous_strategy
    folder = Path(tempfile.mkdtemp(prefix="archive-benchmark-"))
    try:
        copy_path = folder / "experience.sqlite"
        if args.archive:
            # Read the historical archive read-only and benchmark a private copy.
            with closing(sqlite3.connect(args.archive.resolve().as_uri() + "?mode=ro", uri=True)) as source:
                with closing(sqlite3.connect(copy_path)) as target:
                    source.backup(target)
            origin = str(args.archive)
        else:
            synthetic_archive(copy_path, args.archive_records)
            origin = "synthetic"
        with closing(sqlite3.connect(copy_path)) as db:
            config = db.execute("SELECT value FROM meta WHERE key='config'").fetchone()
        if config is None:
            raise ValueError("Missing training configuration in archive metadata")
        store = continuous.Store(copy_path, continuous_store.unpack(config[0]))
        rows = store.db.execute("SELECT count(*), sum(length(candidate)+length(payload)) FROM experience").fetchone()
        timings = {}

        def clock(name, function):
            started = time.perf_counter()
            value = function()
            timings[name] = time.perf_counter() - started
            return value

        clock("full_decode_scan_s", lambda: list(store.experiences()))
        original = clock("offline_fit_original_s", lambda: continuous.fit_ranker(store.experiences()))
        cached = clock("offline_fit_cached_cold_s", lambda: continuous.fit_ranker(store.ranker_inputs()))
        clock("offline_fit_cached_warm_s", lambda: continuous.fit_ranker(store.ranker_inputs()))
        strategic_original = clock("strategic_fit_original_s", lambda: continuous.fit_ranker(
            (i, b, s, dict(features=c["public_features"]), r) for i, b, s, c, r in store.strategic_experiences()))
        strategic_cached = clock("strategic_fit_cached_warm_s",
                                 lambda: continuous_strategy.fit(store, continuous.fit_ranker))
        writes = []
        for index in range(32):
            started = time.perf_counter()
            store.db.execute("BEGIN")
            store.db.execute("INSERT INTO experience VALUES(?,?,?,?,?)",
                             (f"benchmark-{index}", "Base04", "setup", continuous_store.pack(dict(params=dict(index=index))),
                              continuous_store.pack(dict(valid=True, stars=1, destruction=50))))
            store.db.execute("COMMIT")
            writes.append(time.perf_counter() - started)
        clock("offline_fit_cached_after_32_writes_s", lambda: continuous.fit_ranker(store.ranker_inputs()))
        store.close()

        def same(a, b):
            return (a is None and b is None) or (a is not None and b is not None and bool(np.array_equal(a, b)))

        result = dict(origin=origin, rows=rows[0], compressed_bytes=rows[1], **timings,
                      write_commit_ms_median=1e3 * statistics.median(writes),
                      offline_weights_identical=same(original, cached),
                      strategic_weights_identical=same(strategic_original, strategic_cached),
                      per_round_estimate_s=dict(
                          original=13 * (timings["offline_fit_original_s"] + 2 * timings["strategic_fit_original_s"]),
                          cached=13 * (timings["offline_fit_cached_warm_s"] + 2 * timings["strategic_fit_cached_warm_s"])))
        report["storage"] = result
        print(f"storage: original fit {timings['offline_fit_original_s']:.3f} s, cached warm "
              f"{timings['offline_fit_cached_warm_s']:.4f} s, identical {result['offline_weights_identical']}",
              flush=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def projections(report):
    rows = []
    best = {}
    for run in report["runs"]:
        key = (run["mode"], run["workers"])
        if run["battles_per_s"] and run["battles_per_s"] > best.get(key, 0):
            best[key] = run["battles_per_s"]
    for (mode, workers), rate in sorted(best.items()):
        rows.append(dict(mode=mode, workers=workers, battles_per_s=rate,
                         hours={str(n): n / rate / 3600 for n in PROJECTION_BATTLES}))
    return rows


def write_outputs(report, out):
    out.mkdir(parents=True, exist_ok=True)
    report["projections"] = projections(report)
    (out / "benchmark.json").write_text(json.dumps(report, indent=1, default=str))
    columns = ["mode", "variant", "name", "workers", "repeat", "battles", "wall_s", "battles_per_s", "steps_per_s",
               "decisions_per_s", "simulated_seconds_per_s", "battle_s_median", "battle_s_p95", "battle_s_stdev",
               "python_cpu_s_per_battle", "worker_cpu_s_per_battle", "native_simulation_s_per_battle",
               "system_busy_cpu_s_per_battle", "system_cpu_utilization", "python_peak_rss_kib",
               "worker_peak_rss_kib", "unique_simulations", "cache_hits", "mean_stars", "mean_destruction",
               "identical_to_first_configuration", "identical_to_original"]
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        for row in report["runs"] + report["components"]:
            writer.writerow(row)
    with (out / "battles.csv").open("w", newline="") as file:
        fields = ["task", "mode", "variant", "workers", "repeat", "base", "seed", "wall_s", "python_cpu_s",
                  "worker_cpu_s", "steps", "decisions", "outcome_digest", "pid"]
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        for row in report["battles"]:
            writer.writerow(row)
    lines = [f"# Simulation benchmark ({report['environment']['engine_kind']} engine)", "",
             f"Project {report['environment']['project']['revision']} "
             f"(dirty: {report['environment']['project']['dirty']}), "
             f"engine {report['environment']['engine']['revision']}, {report['environment']['cpu_model']}, "
             f"{report['environment']['affinity_cpus']} usable CPUs, cgroup cpu.max "
             f"{report['environment']['cgroup_cpu_max']}.", ""]
    if report["environment"]["engine_kind"] == "synthetic":
        lines += ["**Synthetic engine: battle results and throughput are not native measurements.**", ""]
    lines += ["| Mode | Variant | Workers | Battles | Battles/s | Steps/s | Median s | P95 s | Python CPU s | "
              "Worker CPU s | CPU use | Identical |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in report["runs"] + report["components"]:
        usage = row["system_cpu_utilization"]
        percentage = f"{usage:.0%}" if usage is not None else "unknown"
        lines.append(f"| {row['mode']} | {row.get('variant', 'optimized')} | {row['workers']} | {row['battles']} | "
                     f"{row['battles_per_s']:.3f} | {row['steps_per_s']:.1f} | {row['battle_s_median']:.3f} | "
                     f"{row['battle_s_p95']:.3f} | {row['python_cpu_s_per_battle']:.3f} | "
                     f"{row['worker_cpu_s_per_battle']:.3f} | {percentage} | "
                     f"{row.get('identical_to_first_configuration', row.get('identical_to_original'))} |")
    if report.get("inference"):
        lines += ["", "## Inference", "", "| Threads | Batch | Forward ms | Decisions/s |", "|---:|---:|---:|---:|"]
        for row in report["inference"]["runs"]:
            lines.append(f"| {row['threads']} | {row['batch']} | {row['forward_ms_median']:.2f} | "
                         f"{row['decisions_per_s']:.0f} |")
    if report.get("vector"):
        lines += ["", "## Lockstep neural rollouts", "", "| Environments | Battles/s | Identical |", "|---:|---:|---|"]
        for row in report["vector"]:
            lines.append(f"| {row['environments']} | {row['battles_per_s']:.3f} | {row['identical_to_sequential']} |")
    if report.get("prefix"):
        lines += ["", "## Prefix replay", "", "| Base | Prefix s | Observed s | Unobserved s | Full battle s | Equal |",
                  "|---|---:|---:|---:|---:|---|"]
        for row in report["prefix"]:
            lines.append(f"| {row['base']} | {row['prefix_seconds']} | {row['prefix_observed_s']:.3f} | "
                         f"{row['prefix_unobserved_s']:.3f} | {row['full_battle_s']:.3f} | {row['states_equal']} |")
    if report.get("storage"):
        storage = report["storage"]
        lines += ["", f"## Archive ({storage['origin']}, {storage['rows']} rows)", "",
                  "| Step | Seconds |", "|---|---:|"]
        lines += [f"| {key} | {value:.4f} |" for key, value in storage.items() if key.endswith("_s") and isinstance(value, float)]
        lines += [f"| per_round_estimate original | {storage['per_round_estimate_s']['original']:.2f} |",
                  f"| per_round_estimate cached | {storage['per_round_estimate_s']['cached']:.2f} |",
                  "", f"Weights identical: offline {storage['offline_weights_identical']}, "
                      f"strategic {storage['strategic_weights_identical']}."]
    if report["projections"]:
        lines += ["", "## Projected hours (extrapolated from the measured rates)", "",
                  "| Mode | Workers | " + " | ".join(f"{n:,}" for n in PROJECTION_BATTLES) + " |",
                  "|---|---:|" + "---:|" * len(PROJECTION_BATTLES)]
        for row in report["projections"]:
            lines.append(f"| {row['mode']} | {row['workers']} | "
                         + " | ".join(f"{row['hours'][str(n)]:.1f}" for n in PROJECTION_BATTLES) + " |")
    if report["skipped"]:
        lines += ["", "Skipped: " + "; ".join(report["skipped"])]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=("native", "synthetic"), default="native")
    parser.add_argument("--synthetic-tick-us", type=float, default=0.0,
                        help="processor time the synthetic worker spends per simulated tick")
    parser.add_argument("--modes", nargs="*", choices=sorted(MODES), default=sorted(MODES))
    parser.add_argument("--sections", nargs="*", choices=SECTIONS, default=list(SECTIONS))
    parser.add_argument("--bases", nargs="+", default=list(DEFAULT_BASES))
    parser.add_argument("--battles", type=int, default=12, help="timed battles per mode and configuration")
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=1, help="untimed battles before each measurement")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--pool", type=int, default=18, help="reactive candidate pool per base")
    parser.add_argument("--model", type=Path, help="frozen continuous policy checkpoint; random weights otherwise")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--inference-samples", type=int, default=64)
    parser.add_argument("--inference-repeat", type=int, default=30)
    parser.add_argument("--vector-sizes", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--vector-battles", type=int, default=8)
    parser.add_argument("--prefix-seconds", nargs="+", type=float, default=[10, 30, 60, 90])
    parser.add_argument("--prefix-plans", type=int, default=2)
    parser.add_argument("--archive", type=Path, help="training archive to benchmark; opened read-only and copied")
    parser.add_argument("--archive-records", type=int, default=12_607, help="rows of the synthetic archive")
    parser.add_argument("--minutes", type=float, default=30, help="stop starting new sections after this time")
    parser.add_argument("--allow-busy", action="store_true", help="run although training processes are active")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if any(base in HELD_OUT for base in args.bases):
        parser.error("Base20 and Base21 are held out and are never attacked")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; use a new output directory")
    busy = active_training()
    if busy is None and not args.allow_busy:
        parser.error("Cannot check running jobs without /proc. Check manually before using --allow-busy.")
    if busy and not args.allow_busy:
        parser.error(f"Active training or benchmark processes found, measurements would interfere: {busy}")
    report = dict(environment=environment(args.engine), arguments={k: str(v) if isinstance(v, Path) else v
                                                                   for k, v in vars(args).items()},
                  active_processes=busy, startup=[], runs=[], components=[], battles=[], skipped=[])
    print(json.dumps({k: report["environment"][k] for k in ("cpu_model", "affinity_cpus", "cgroup_cpu_max",
                                                           "mem_total", "engine_kind")}), flush=True)
    budget = Budget(args.minutes)
    factory = functools.partial(make_engine, args.engine, args.synthetic_tick_us)
    started = time.perf_counter()
    try:
        plans = run_modes(args, factory, report, budget) if args.modes or "components" in args.sections else None
        if "inference" in args.sections and budget.left():
            run_inference(args, factory, report)
        if "vector" in args.sections and budget.left():
            run_vector(args, report)
        if "prefix" in args.sections and budget.left() and plans:
            run_prefix(args, factory, report, plans)
        if "storage" in args.sections and budget.left():
            run_storage(args, report)
        report["status"] = "completed"
    except BaseException as error:
        report["status"] = f"failed: {type(error).__name__}: {error}"
        raise
    finally:
        report["total_s"] = time.perf_counter() - started
        write_outputs(report, args.out)
        print(f"Results: {args.out}", flush=True)


if __name__ == "__main__":
    main()
