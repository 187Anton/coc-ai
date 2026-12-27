"""Measure live branching by replay. No model or training required."""
import argparse
import hashlib
import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter as clock

from check_env import Engine, LaloEnv, REPO, prepare, ticks
from engine_live import ENGINE_DIR, Battle
from multi_data import write_json

BASES = ("Base07", "Base10")


def revision(root):
    p = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    return p.stdout.strip() or None


def working_tree_dirty(root):
    p = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                       capture_output=True, text=True)
    return bool(p.stdout.strip()) if p.returncode == 0 else None


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def orders(env, prefix_seconds=5):
    # Compile once with real LiveOrders, without leasing a worker.
    b = Battle(env.engine, env.setup)
    squad = env.setup["army"]["squads"][0]["id"]
    cells = [i for i, ok in enumerate(env.deploy_cells) if ok]
    def edge(x):
        return min(cells, key=lambda i: (i % 50 - x)**2 + (i // 50 - 25)**2)
    result = []
    for second, side in [(0, 0), (1, 0), (2, 0), (3, 0), (prefix_seconds, 49)]:
        b.tick = ticks(second)
        i = edge(side)
        b.deploy("squad", squad, i % 50, i // 50)
        result.append((b.tick, b.queued.pop()))
    return result


def probe(env, repeat, workers, horizons, prefix_seconds=5):
    pool = env.engine.pool
    program = orders(env, prefix_seconds)
    doc = env.setup["document"]
    options = dict(actor_visuals=pool.actor_visuals_available)
    split = program[-1][0]

    def prefix(session):
        frames = []
        for (_, cmd), (end, _) in zip(program, program[1:]):
            frames.append(session.live_step(end, [cmd], **options))
        return frames

    def trial(job, reuse=None):
        seconds, branch = job
        start = clock()
        def run(session):
            opened = clock()
            frames = prefix(session)
            cut = clock()
            if frames[-1]["finalTick"] != split:
                raise RuntimeError("Battle ended before the branch point")
            commands = [program[-1][1]] if branch else []
            end = session.live_step(split + ticks(seconds), commands, **options)
            finish = clock()
            trace = [{k: f.get(k) for k in ("finalTick", "stars", "destruction", "frame",
                      "actorFrame", "actorVisualFrame", "commandApplied")} for f in frames+[end]]
            receipts = [f["commandApplied"] for f in trace]
            expected = [[True]] * (len(program) - 1) + ([[True]] if branch else [[]])
            observation = {k: v for k, v in trace[-1].items() if k != "commandApplied"}
            return dict(open_ms=(opened-start)*1000, prefix_ms=(cut-opened)*1000,
                        future_ms=(finish-cut)*1000, total_ms=(finish-start)*1000,
                        realtime_x=(end["finalTick"]-split)*.016/(finish-cut),
                        final_tick=end["finalTick"], prefix=digest(trace[:-1]), trace=digest(trace),
                        receipts=receipts, confirmed_commands=receipts == expected,
                        observation=digest(observation))
        if reuse is not None:
            reuse.reset()
            return run(reuse)
        with pool.session(doc) as session:
            return run(session)

    job = (max(horizons), True)
    cold = trial(job)
    runs = {}
    prefixes = set()
    stable = True
    for seconds in horizons:
        for branch in (False, True):
            rows = [trial((seconds, branch)) for _ in range(repeat)]
            prefixes.update(r["prefix"] for r in rows)
            stable &= len({r["trace"] for r in rows}) == 1
            runs[f"{seconds}s-{'side' if branch else 'wait'}"] = {
                "median": {k: median(r[k] for r in rows) for k in cold if k.endswith(("_ms", "_x"))},
                "samples": rows}
    with pool.session(doc) as session:
        reset = [trial(job, session) for _ in range(repeat)]
    throughput = {}
    for count in sorted({1, workers}):
        with ThreadPoolExecutor(count) as executor:
            start = clock()
            rows = list(executor.map(trial, [job] * (workers * repeat)))
            throughput[count] = len(rows)/(clock()-start)
            stable &= all(r["trace"] == cold["trace"] for r in rows)
    # Exact-query cache, including command times, scoped to this fixed runtime.
    key = digest(doc)
    cache = {(key, digest(program), job): cold["trace"]}
    start = clock()
    for _ in range(1000):
        cache[key, digest(program), job]
    all_samples = [r for result in runs.values() for r in result["samples"]]
    return dict(document=key, program=program, split_tick=split, first=cold, runs=runs,
                confirmed_commands=all(r["confirmed_commands"] for r in [cold, *all_samples, *reset]),
                branch_observations_differ={s: runs[f"{s}s-side"]["samples"][0]["observation"]
                    != runs[f"{s}s-wait"]["samples"][0]["observation"] for s in horizons},
                same_prefix=len(prefixes)==1, repeated_traces_match=stable,
                reset_matches=all(r["trace"] == cold["trace"] for r in reset),
                reset_samples=reset, trials_per_s=throughput, speedup=throughput[workers]/throughput[1],
                cached_score_lookup_us=(clock()-start)*1000, worker_memory=pool.memory(),
                actor_visuals=options["actor_visuals"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--horizons", nargs="+", type=int, default=[5,10,20,40])
    parser.add_argument("--prefix-seconds", type=int, default=5,
                        help="Length of history to replay before testing a branch")
    parser.add_argument("--bases", nargs="+", choices=BASES, default=BASES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.repeat < 2 or args.workers < 1 or args.prefix_seconds < 5
            or min(args.horizons) < 1 or args.prefix_seconds + max(args.horizons) > 180):
        parser.error("repeat >= 2, workers >= 1, prefix >= 5 and prefix + horizon <= 180")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(engine=revision(ENGINE_DIR), project=revision(REPO), host=platform.platform(),
                  engine_dirty=working_tree_dirty(ENGINE_DIR), project_dirty=working_tree_dirty(REPO),
                  workers=args.workers, prefix_seconds=args.prefix_seconds, bases={}, status="running")
    # Reserve once; preserve diagnostic results or partial progress even if the native worker fails.
    with args.out.open("x") as file:
        json.dump(result, file, indent=2)
    try:
        start = clock()
        with Engine(args.workers) as engine:
            result["startup_s"] = clock()-start
            for name in args.bases:
                setup, _ = prepare(engine, "bases/"+name+".json")
                row = probe(LaloEnv(engine, setup), args.repeat, args.workers, args.horizons,
                            args.prefix_seconds)
                result["bases"][name] = row
                write_json(args.out, result)
                print(name, {k:v for k,v in row.items() if isinstance(v,(bool,float))})
                for k,v in row["runs"].items():
                    print(k, v["median"])
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
