# Simulation performance

This document records the throughput study made in preparation for V5 training. It covers the measured cost of the V4 battle loop, the changes made to the Python side, the parallel and batched execution paths, the limits set by the native engine and the measurements that are still missing.

Status: the optimizations are verified for equivalence with synthetic battles. Their effect on native battles has not been measured yet. All speedups below that are not marked as historical native measurements come from the synthetic engine described in [Methodology](#2-methodology).

## 1. Test environment

| Item | Value |
|---|---|
| Machine for the new measurements | Cloud container, Intel Xeon at 2.30 GHz, 4 usable CPUs, 15.7 GiB RAM, no GPU |
| Python and libraries | Python 3.12, PyTorch 2.15.0 (CPU), NumPy 2.5.5 |
| Engine for the new measurements | `experiments/synthetic_worker.py` (synthetic, see below) |
| Machine for the historical native measurements | Codespace, 2 vCPUs, 8 GiB RAM, Python 3.12, PyTorch 2.16.0 (CPU) |
| Native engine | Squads fork of the Clash Battle Engine at `328d1d6`, prebuilt Android x86-64 worker in Docker |
| Project revision | Branch `performance/simulation-throughput`, based on `analysis/v4-evaluation` at `239f0cc` |

The native worker could not be started in the container used for this work: the engine userland archive and the GitHub connection were not available, and Docker was not running. All native figures are taken from the stored run04 results (`results/evaluation/run04-historical`, `run04-frozen` and `benchmarks/`).

## 2. Methodology

`experiments/benchmark_simulation.py` measures six workloads separately:

| Mode | Workload |
|---|---|
| A | Fixed command sequence in one native `RUN` request (no Python stepping) |
| B | Fixed command sequence stepped through `replay_search.execute` |
| C | Fixed command sequence stepped through `LaloEnv` with full observations |
| D | Reactive V4 play: `continuous_strategy.play` with the public controller and visible combat |
| E | Neural public policy: `continuous_policy.rollout`, frozen checkpoint or seeded random weights |
| F | Random legal actions through `LaloEnv` with full observations |

The fixed sequences for A, B and C come from untimed mode D plays on the same bases, so the three modes replay identical battles.

For each mode and worker count the tool runs untimed warm-up battles, then timed battles in a fresh process pool. It records wall time, battles, steps and decisions per second, median and 95th percentile battle time, Python and worker CPU time, system CPU utilisation from `/proc/stat`, peak RSS of the Python and worker processes, engine requests, response bytes, native simulation time reported by the engine, observation and tracking counts, unique simulations and cache hits. No result cache is used, so every timed battle is a native execution. Battle results are compared across worker counts and must be identical.

Additional sections measure the observation variants one by one (`components`), batched inference, lockstep neural rollouts, prefix replay and archive access. The tool refuses to start when another training or benchmark process is running, rejects `Base20` and `Base21`, and writes `benchmark.json`, `summary.csv`, `battles.csv` and `summary.md` to an empty output directory under `results/performance/`, which Git ignores.

### Synthetic engine

`experiments/synthetic_worker.py` speaks the worker line protocol (`LOAD`, `RESET`, `STATE`, `LIVE`, `STEP`, `RUN`, `CLOSE`, `INFO`) and returns responses with the same fields and sizes as `tools/clash-replay/replay_worker.c`. A simple NumPy combat model moves attackers, fires defences, reveals Teslas, releases Clan Castle troops and destroys buildings, so all observation paths are exercised. `SYNTHETIC_TICK_US` adds processor time per simulated tick. With 27 µs the synthetic engine reports 0.36 to 0.40 s of simulation time per reactive battle, which is close to the 0.29 to 0.38 s that the native engine reported for full Lalo battles on Base08.

The synthetic worker is written in Python and spends about 0.55 s of CPU per reactive battle in total. It is therefore slower than the native worker, and its absolute rates understate native throughput where the worker dominates. Its battle results are not game results. It is useful for three things: equivalence tests without the engine, relative comparisons of Python-side variants, and process scaling.

## 3. Original performance

Native measurements from run04 (Codespace, one worker):

| Measurement | Value |
|---|---:|
| Frozen evaluation, complete outcomes per second (1,080 outcomes, incl. reporting) | 0.652 |
| Frozen evaluation, play only | 0.675 outcomes/s |
| Python process CPU during the frozen evaluation | 1,051 s of 1,656 s wall (63.5 % of one CPU) |
| Peak RSS, Python process | 1.41 GiB |
| Controller planning time in play | 553 s of 1,600 s |
| Native simulation time per full Lalo battle (Base08) | 0.29 to 0.38 s |
| Fixed-script batch replay of 4 battles vs. interactive stepping | 1.47 s vs. 2.97 s |
| Second worker, batch replay | +9.6 % |
| Opening a session; 5 s prefix | 7.8 ms; about 16 ms |

The profiled run04 (cProfile, 52 reactive plays, 103.3 s) gives 1.99 s per play and about 184 engine steps per play.

## 4. Profiling results

Breakdown of the profiled native run04 play time:

| Part | Seconds | Share |
|---|---:|---:|
| `EngineStateProvider.observe` (public state for the controller) | 40.4 | 39 % |
| `LaloEnv.step` total | 50.2 | 49 % |
| ... of which waiting for the worker (native simulation and transfer) | 34.3 | 33 % |
| ... of which `LaloEnv._observe` (result discarded by the reactive caller) | 10.2 | 10 % |
| JSON decoding in `clash_sim._Worker._receive` | about 9 | 9 % |
| `PublicView.update` | 3.5 | 3 % |
| Controller decisions (`choose`) | 4.6 | 4 % |

`base_map._health` was called 4.67 million times, once per building and step in both the provider and `_observe`. A frame response contains all buildings, including about 350 walls and 49 traps, and is about 44 KB in the synthetic worker, which reproduces the native field layout.

Amdahl bound: the native engine needs 0.29 to 0.38 s per full battle. Even with no Python cost at all, one worker cannot exceed 2.6 to 3.4 reactive battles per second. Rates of 5 or 10 battles per second require several engine processes.

## 5. Implemented optimizations

| Commit | Change | Files |
|---|---|---|
| `e513493` | `EngineStateProvider` keeps the `BuildingState` of each building and reuses it while its hit points are unchanged. Destruction events, revealed Teslas and unit rows are computed as before. | `attack/game_state.py` |
| `cb735cf` | `LaloEnv.reset` and `LaloEnv.step` take `observe=False`. The environment then updates its tracked state (revealed Teslas, maximum hero health) through `_track` instead of building the full observation. Callers that discard the observation pass `observe=False`. The default is unchanged. | `training/lalo_env.py`, `observe_plans.py`, `continuous_policy.py`, `continuous_ppo.py`, `lookahead.py`, `replay_search.py`, `teacher_observations.py` |
| `6f6d170` | `PublicView` caches the lookup key of each building instead of recomputing it every step. | `training/observe_plans.py` |
| `ffbc66b` | `RolloutPool`: process pool with one engine per worker, ordered results, `task_seed` derived from a `SeedSequence`, failure reporting and orderly shutdown. One worker runs in the calling process. | `training/rollout_pool.py` |
| `50244d3` | `choose_batch` and `rollout_batch`: one network forward pass for several environments, each with its own random generator. | `training/batched_policy.py` |
| `6a09c76` | `ExperienceStore.ranker_inputs` decodes archive rows once and only reads new rows on later calls. `fit_ranker` receives the same rows in the same order. | `training/continuous_store.py`, `continuous.py`, `continuous_strategy.py` |

The new pool and batching modules are not yet used by `training/continuous.py`. They are building blocks for a V5 collector and are covered by tests. The training loop, strategies, rewards, budgets and dataset assignments are unchanged.

## 6. Individual effects

Mode D, Base04, Base08 and Base12, one worker, 6 timed battles per variant, synthetic engine at 27 µs per tick. Each variant removes one optimization from the full set.

| Variant | Battles/s | Python CPU s/battle | Median s |
|---|---:|---:|---:|
| Original code (frozen copy of `239f0cc`) | 0.777 | 0.697 | 1.285 |
| All except the provider cache | 0.872 | 0.558 | 1.131 |
| All except `observe=False` | 1.017 | 0.406 | 0.987 |
| All except the `PublicView` keys | 1.074 | 0.349 | 0.924 |
| All optimizations | 1.103 | 0.335 | 0.895 |

Per battle the original code builds 256 environment observations and 255 provider observations. The optimized code builds no environment observations, 256 tracking updates and 255 provider observations, most of which reuse cached building states. Engine requests (261), response bytes (11.8 MB) and simulated time are the same for all variants.

Archive access (synthetic archive with 12,607 rows, the size of run04):

| Step | Original | Cached |
|---|---:|---:|
| Offline ranker fit | 3.53 s | 1.50 s first call, 0.018 s later |
| Strategic ranker fit | 0.43 s | 0.004 s later |
| Estimated archive time per training round | 57 s | 0.35 s |

The weights are identical in both cases.

## 7. Combined performance

| Measurement (mode D) | Before | After | Source |
|---|---:|---:|---|
| Battles/s, one worker | 0.777 | 1.103 (×1.42) | synthetic, 27 µs/tick |
| Steps (decisions)/s, one worker | 198 | 282 | synthetic |
| Median / P95 battle time | 1.285 / 1.390 s | 0.895 / 0.960 s | synthetic |
| Python CPU per battle | 0.697 s | 0.335 s (−52 %) | synthetic |
| Engine requests per battle | 261 | 261 | synthetic |
| Native executions per logical battle | 1 | 1 | both |
| Battles/s, 4 workers | not measured | 3.41 | synthetic |
| Native battles/s, one worker | 0.675 | not measured | native run04 |

In an earlier synthetic run without added tick time, the same comparison gave 0.956 and 1.595 battles/s (×1.67). The gain grows as the engine share falls.

Expected native effect (estimate, not measured): the native profile spends about 50 % of play time in the provider and `_observe`, and the synthetic Python CPU per battle falls by 52 %. If the native Python share falls by a similar amount, one worker would reach roughly 0.9 to 1.1 battles per second instead of 0.675. The native benchmark in [section 14](#14-recommendations-for-v5) decides this.

## 8. Parallel scaling

Synthetic engine at 27 µs per tick, 4 CPUs, 6 timed battles per configuration and Base04, Base08 and Base12. Results were identical for 1, 2 and 4 workers in every mode.

| Mode | 1 worker | 2 workers | 4 workers | Efficiency at 4 |
|---|---:|---:|---:|---:|
| A fixed, one request | 2.59 | 4.98 | 7.62 | 74 % |
| B fixed, stepped | 1.33 | 2.61 | 4.31 | 81 % |
| C fixed, full observations | 1.28 | 2.53 | 3.92 | 77 % |
| D reactive V4 | 1.11 | 2.16 | 3.41 | 77 % |
| E neural policy (random weights) | 0.71 | 1.43 | 2.26 | 80 % |
| F random actions | 1.13 | 2.37 | 3.61 | 80 % |

Each worker pair (Python process and engine process) uses about one CPU, so 4 workers fill the 4 CPUs of this container (75 % system utilisation). Pool start takes 2.7 to 4.4 s, mostly engine and sprite setup per process. Peak RSS is about 0.35 GiB per Python worker and 0.27 GiB per synthetic engine worker.

The historical native batch replay gained only 9.6 % from a second worker on the 2-vCPU Codespace. That workload was dominated by the engine and Docker, and the Codespace has only two CPUs for both processes of each worker. Native scaling for reactive play must be measured.

`RolloutPool` guarantees the following, each covered by `tests/test_parallel_rollouts.py`:

- Results depend only on the task and its seed, not on the number of workers or the order of completion.
- A task that raises reports its index and error; the remaining tasks are cancelled.
- A worker that dies raises `WorkerLost`, and no child processes remain.
- Each worker closes its engine when the pool closes or the process exits.
- Workers do not write to SQLite. The caller stores results, so archives see one writer.

## 9. Neural inference

The V4 continuous policy network (random weights, same architecture), 1 thread, CPU:

| Batch | Forward ms | Decisions/s |
|---:|---:|---:|
| 1 | 0.80 | 1,249 |
| 2 | 1.30 | 1,538 |
| 4 | 2.22 | 1,803 |
| 8 | 4.01 | 1,995 |
| 16 | 7.96 | 2,011 |
| 32 | 17.76 | 1,802 |

Batched and single forward passes differ by at most 4.5e-8 in the logits and choose the same actions (64 of 64). Lockstep rollouts of 2 and 4 environments in one process produced identical battles to sequential rollouts and raised throughput from 0.70 to 0.86 and 1.09 battles/s. Independent processes scale better (mode E: 2.26 battles/s with 4 workers), because most of the time per decision is environment work, not the network.

In mode E the Python CPU per battle is 0.83 s against 0.32 s in mode D, with about 340 decisions per battle. Observation encoding and the forward pass add about 1.5 ms of Python CPU per decision. No GPU was available, so GPU conclusions are not possible. At a batch of 8 or more, the CPU forward pass costs about 0.5 ms per decision, so a GPU would only help a V5 network that is much larger than the V4 one.

## 10. Snapshot feasibility

| Option | Status |
|---|---|
| A. Native snapshot or restore | Not available. `clash_sim.h` offers load, reset, state, step and live step. `clash_reset` rebuilds the world from the parsed scenario. There is no save, restore or clone, and a worker holds at most one live session. |
| B. Prefix replay | Works and is deterministic (V4 evaluation verified reset and prefix parity). It still simulates the prefix. Without observations the replay costs 0.03, 0.09, 0.17 and 0.23 s for 10, 30, 60 and 90 s prefixes against 0.05, 0.16, 0.26 and 0.35 s with observations (synthetic). The resulting states matched in all cases. |
| C. Cached simulation results | Safe only for complete deterministic battles with a key over all inputs (layout document, setup, levels, command sequence and engine revision). |
| D. Reuse of static initialisation | Already in place: each worker loads sprites, compositions and the base document once and resets between battles. |
| E. Continuing one interactive simulation | This is how V4 and the V5 collector already run. Branching from a mid-battle state would need option A. |

Prefix replay is not a substitute for snapshots: replaying a 60 s prefix costs about 40 % of a full synthetic battle without observations. In the run04 frozen evaluation, only 131 of 4,590 candidate pairs within a pool share any leading commands, at most 7 commands and up to tick 1,722 (27.6 s). Prefix reuse would save less than 1 % there.

States restored from a snapshot or a prefix must not be used as on-policy PPO data unless the restoring path is part of the behaviour policy. The upstream engine would need `clash_snapshot`, `clash_restore` and ideally `clash_clone` that copy the complete world, random state and pending commands. A fork-based clone of the worker process is a hypothesis and has not been tested.

## 11. Correctness verification

| Check | Result |
|---|---|
| Full test suite before the changes | 163 tests passed |
| Full test suite after the changes | 178 tests passed |
| `tests/test_observation_equivalence.py` | Observations, rewards, `done`, `info`, revealed Teslas, maximum hero health, environment state and actions are equal to a frozen copy of the original code at every step (Base04, Base08, Base12, two seeds, visible combat). Provider states are equal in public, privileged and visible-combat modes, including repeated observations at the same tick, disappearing rows and integer or float hit points. Reactive plays give the same plan, commands, skipped and rejected actions, stars, destruction, final tick, Tesla reveals, visible-enemy flag and checkpoints. |
| `tests/test_parallel_rollouts.py` | Identical results for 1, 2 and 3 workers; failure and lost-worker handling; seed stability; lockstep rollouts equal to sequential ones; batched choice equal to single choice; benchmark smoke test |
| `tests/test_store_cache.py` | Ranker weights exactly equal with and without the archive cache, also after new rows and with rows from another connection |
| Benchmark `identical` column | Same battle results for every worker count and variant |

The equivalence tests compare discrete values exactly and floating point values exactly as well, because the optimized code performs the same arithmetic in the same order. They run against the synthetic engine. A native comparison of the original and optimized code on the same battles is part of the pending measurement.

Run `Base20` and `Base21` are never used. The benchmark refuses them.

## 12. Cost projections

Hours for complete battles. Native rates are measured; the other columns are estimates or synthetic rates and are labelled accordingly.

| Battles | Native V4, measured (0.675/s) | Optimized, 1 worker, estimate (1.0/s) | Codespace 2 vCPU, 2 workers, estimate (1.7/s) | 4 workers, synthetic measured (3.41/s) | Neural rollout, 4 workers, synthetic measured (2.26/s) |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 4.1 | 2.8 | 1.6 | 0.8 | 1.2 |
| 50,000 | 20.6 | 13.9 | 8.2 | 4.1 | 6.1 |
| 100,000 | 41.2 | 27.8 | 16.3 | 8.1 | 12.3 |
| 250,000 | 102.9 | 69.4 | 40.8 | 20.4 | 30.7 |
| 500,000 | 205.8 | 138.9 | 81.7 | 40.7 | 61.5 |
| 1,000,000 | 411.5 | 277.8 | 163.4 | 81.5 | 122.9 |

These figures exclude network updates, evaluation and checkpoints. The 2-worker Codespace estimate assumes about 0.85 CPU seconds per battle for the Python and engine processes together, which leaves headroom below the 2-CPU limit.

Targets for reactive battles per second:

| Target | Assessment |
|---|---|
| 2/s | Reachable with 3 to 4 workers on 4 or more cores (synthetic: 2.16/s with 2, 3.41/s with 4). On the 2-vCPU Codespace it is at the CPU limit. |
| 5/s | Needs about 6 to 8 cores with the current Python cost, for example the planned Ryzen 7 5700X (8 cores, 16 threads) under WSL2. |
| 10/s | Needs 12 or more cores, or a smaller per-battle cost: fewer engine requests, smaller responses, delta frames or a lighter controller. |

Hardware notes:

- Codespace (2 vCPUs): suitable for tests and pilots. One Python process and one engine process per worker share two CPUs, so more than 2 workers will not help.
- Stronger CPU or a 4 to 8 core Codespace: scaling should be close to linear up to the core count, measured 77 to 81 % efficiency at 4 workers on the synthetic engine.
- Windows desktop with WSL2 (Ryzen 7 5700X): the most cost-effective option for large runs. Give WSL2 enough memory (about 0.7 GiB per worker plus the learner) and keep the repository on the Linux file system.
- GPU machine: not needed for the V4-sized network. Consider it only if a V5 network is much larger or updates dominate.

## 13. Remaining bottlenecks

1. Native simulation: 0.29 to 0.38 s per full battle. This sets the single-worker ceiling of about 3 battles per second.
2. Response size and decoding: every step returns all buildings, about 44 KB per response. `json.loads` takes about 0.32 ms per response; `orjson` takes 0.18 ms with identical results, but adopting it requires a change to `clash_sim.py`, which belongs to the engine repository. The engine already has an optional `CLASH_LIVE_DELTA` build that sends only changed buildings; the prebuilt worker is compiled without it.
3. Docker stdio transfer between the Python process and the worker.
4. Controller planning: 553 s of 1,600 s in the native frozen evaluation. The reactive controller is part of V4 behaviour and was not changed.
5. Provider observation: still built every step, although most buildings are now reused.

Requests for the engine repository (not implemented here): delta frames in the prebuilt worker, a request flag to skip walls and unchanged rows, native snapshot and restore, and optionally a faster JSON decoder in `clash_sim.py`.

## 14. Recommendations for V5

1. Run the native benchmark below in the Codespace before relying on any figure in this document. It takes about 30 to 45 minutes.
2. Collect V5 rollouts with `RolloutPool`, one engine per worker and as many workers as physical cores. Keep `observe=False` wherever an observation is not used.
3. Batch policy inference only across environments in the same process (`rollout_batch`) when a GPU is used; on CPU, process parallelism is more effective.
4. Use cached archive inputs for any ranker or dataset that is refitted every round.
5. Do not plan around prefix reuse or snapshots. Ask for native snapshot support first if tree search or branching is needed.
6. Ask the engine maintainer for delta frames in the prebuilt worker before optimizing further on the Python side.

Native measurement in the Codespace (wait for active training runs to finish):

```sh
cd /workspaces/coc-ai
git fetch origin
git worktree add /workspaces/coc-ai-perf origin/performance/simulation-throughput
cd /workspaces/coc-ai-perf
export PY=/workspaces/coc-ai/.venv/bin/python

$PY -B -m unittest discover -s tests
$PY -B tests/native_check.py \
  --archive /workspaces/coc-ai/results/training/continuous/run04/experience.sqlite
$PY -B experiments/benchmark_simulation.py \
  --bases Base04 Base08 Base12 --battles 12 --workers 1 2 --minutes 40 \
  --archive /workspaces/coc-ai/results/training/continuous/run04/experience.sqlite \
  --out results/performance/codespace-01
```

The worktree must sit next to `/workspaces/clash-battle-engine`, because the engine path is resolved relative to the repository. The benchmark opens the archive read-only and works on a temporary copy. Results go to `results/performance/codespace-01/summary.md`.

## 15. Commands

```sh
# Tests
python3 -B -m unittest discover -s tests

# Synthetic benchmark (no engine needed)
python3 -B experiments/benchmark_simulation.py --engine synthetic --synthetic-tick-us 27 \
  --modes A B C D E F --sections components inference vector prefix storage \
  --bases Base04 Base08 Base12 --battles 6 --workers 1 2 4 --out results/performance/synthetic-01
```

The full test suite with these changes: 178 tests passed in the container (193 s).
