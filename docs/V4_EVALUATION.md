# V4 evaluation and diagnostic status

Evaluation date: 2026-12-27. Inspected production revision:
`c23c66cd76ac6212ea4403432b010eaeeb25a2d7` (main).
This is an evidence audit and reproducible evaluation tool, not a change to the training algorithm.

## 1. Executive summary

**Confirmed:** The offline candidate ranker has a measurable selection advantage on the repeatedly used training layouts in earlier runs. This does not establish a public policy advantage. The publicly deployable V4 strategy ranker has not demonstrated a star advantage over its fixed random control in the available run04 aggregate. The standalone network is unstable. The cleanup smoke test establishes executability, not learning strength. No independent new-layout evaluation exists.

**Plausible:** The candidate generator, controller, biased concept/style schedule in run04, incomplete neural observations and mismatch between optimistic public hypotheses and actual battles may all limit results. Full-pool scores are needed to distinguish these causes. Layout-conditioned features make layout-aware selection possible but do not establish that it happens.

**Unknown:** Complete run04 curves, exact run04 configuration, cache hits, full-pool regret, strategic selection distribution, actual generalization, and end-to-end computational throughput. Do not infer these from cumulative training records.

### Immediate decision

Keep V4 frozen as a reference. Obtain complete archives, reconstruct and score entire candidate pools, and profile native execution before changing the architecture. A separate V5 environment design is in [V5_DESIGN.md](V5_DESIGN.md). No V5 code is implemented.

## 2. Sources, runs and compatibility

The local workspace has an empty `results/` directory and no prepared training Python environment. The second local project copy has older Lalo output, not the continuous archives. The local machine is macOS arm64; the documented native runtime requires Linux x86-64. The adjacent engine checkout reports `328d1d6ead464ea583038fd6bf022c510a432c82`; this alone does not establish that it is the engine revision of every historical run. GitHub CLI is authenticated but `gh codespace list` returned HTTP 403 (missing codespace scope). No access to `/workspaces/coc-ai` or `/workspaces/coc-ai-check` was available; no native evaluation was started.

Available evidence is the checked-in README and separately saved console excerpts, not intact historical databases. The excerpts were copied into ignored `results/evaluation/evidence/`; `local-readonly-verification/` contains generated JSON, CSV, SVG curves and Markdown. Sources are identified here so the evidence can be checked without treating snippets as original archives.

| Source/run | Evidence available | Completion/initialization |
|---|---|---|
| run01 | All 25 console-exported round aggregates; saved text 20261225-153119 | 25 rounds, 2,989 experiences, 5,676 legacy rows; policy initialization and revisions unverified |
| run02 | Rounds 31–32 and best checkpoint record; saved text 20261225-173821 | 32 rounds, 6,839 experiences, 5,676 legacy rows; best reported cycle 13, 2 stars/66.33% |
| run03 | Last eight rounds (16–23), one full round console aggregate and summary, saved text 20261225-202543 | 23 rounds, 9,809 experiences, 5,676 legacy rows; 184 PPO games; exact inherited subset unknown |
| run04 | README aggregate for rounds 1–20; prior native-check output references its archive | Exact number of completed rounds, ranker readiness, initialization, engine/project revisions, raw outcomes and full archive not verified |
| cleanup smoke01 | Round 7 and progress from saved text 20261227-145641; worktree c23c66c shown | At that snapshot 7 rounds, 298 experiences, 189 completed batches, zero legacy. Not proof of final completion. |
| native cleanup check | Saved text 20261227-143035 | Historical console reports deployment, blocked cell, recorded attack and stored attacks passed; not independently rerun here |

The run01–03 files are earlier architecture experiments, not V4 public strategy ranker results. Their round or experience counts cannot be added: inherited records can repeat. The run04 aggregate is rounded and comes from README rather than raw scores. It is not a full empirical reconstruction. A later cleanup log reports continued smoke training, but it does not contain all subsequent rounds. Exact metadata must be read from each archive's `meta.config` and `meta.inherited`, plus `initial_policy.json`, `progress.json` and the checkpoint files. A best inherited score may have been measured under another protocol.

Known version boundaries from Git history:

- `ccc9dba`: introduced public strategic learning. Alternating styles and fixed every-third concept coupled explicit concepts to style depending on generation order. Three validation modes; no standalone random or mixed-family control.
- `f73b516`: balanced the six concepts across styles and added single random and mixed-family controls. Generator identity changes; old candidate pools cannot be regenerated with this revision.
- `134bb98`: corrected target-cell conversion for search modules. Engine deployment uses tile center (index + 0.5). Some controller distances still compare centers to indices, causing up to 0.71 tile error. Do not normalize old scores as if replay commands were unchanged.
- `2b5a945`: dataset/archive preflight. Current project checks setup hashes and inherited training bases; older archives do not record dataset fingerprint.
- `c23c66c`: documented remaining issues. Current config includes schema 4, concept schedule 2, project/engine SHA, budgets, source and split. It does not record dirty state or dependency versions.

These are code revision boundaries, not verified per-run configuration assignments. Older run horizons and old policy observation encodings may differ. The current continuous loop sets full horizon for actual and public simulations. Older LaloEnv can terminate early after all troops are lost; only verified same setup/horizon labels are comparable. The original validation selection uses stars then destruction then shorter final tick, with invalid attacks ranked below valid; reporting treats invalid attacks as zero. Checkpoint selection uses aggregate stars then destruction.

## 3. Learning progress

### Earlier training ranker (not public strategy ranker)

Run01 exported aggregates: 1,938 logical candidate trials per arm after readiness, 337 versus 161 triples (17.39% vs 8.31%), 1.891 versus 1.570 mean stars (+0.320), 76.98% versus 68.82% destruction (+8.16 points). Learned selection wins all 25 **round-level mean** comparisons. Individual candidate wins and physical native execution count are unavailable. The arms share exploration and overlapping candidates, so these are not independent samples and not equal physical compute. Run01 terminal archive cumulative best had six triple-capable training layouts, which is not the standalone policy's performance.

Run02 observed rounds 31–32: 156 logical candidates per arm, 1.724 versus 1.423 stars, 75.59% versus 66.80%, four versus zero triples. Run03 round 23: 78 per arm, 1.679 versus 1.410 stars, 75.29% versus 68.45%, eight versus two triples. Run03 full summary reports 1,794 logical games per arm, 114 versus 34 triples and 74.58% versus 66.60% destruction; full-run mean stars are unavailable. These separately support learning to prioritize offline proposals on known training bases, not generalization.

Current offline ranker fits regularized regression on 192 hashed features with target `(101*stars + destruction)/403` (invalid penalty). It activates at 12 eligible labeled examples, refits before each base, shares exploration between arms and selects among generators which themselves adapt using archive elites. A training pool is not a held-out test. For smoke budget 1, shared exploration occupies the entire budget: both arms select the same proposal irrespective of weights. Round 7 tie (13 games per arm, 1.385 stars and 60.38%) is structural, not evidence for or against the ranker.

### Neural network and imitation

Run01 standalone (stars / destruction):
first 0 / 0%; middle round 13 0 / 22.67%; best round 14 1.667 / 63.33%; final round 25 0 / 25%. Public budgeted neural search: first 1 / 64.33%; middle 1.333 / 64%; best cycle 14 2 / 67.33%; final 1 / 54.33%. The standalone policy regressed after its best checkpoint, and a public search result is not standalone learning. Privileged oracle remained 2 / 79.67%, never a deployable baseline.

Run02 last two standalone rounds 0.667 / 46.67% and 1.333 / 55%. The separately reported best checkpoint (cycle 13) had 2 / 66.33%. No reliable full curve. Run03 standalone last eight rounds: first observed cycle 16 0 / 19.33%; middle observed cycle 20 0.333 / 43.67%; best observed cycle 18 1.667 / 58.33%; final 0.333 / 47%. All are three-layout development results, no independence across rounds.

Run03's complete summary compares imitation-only with after-PPO on the same validation modes: 0.6522 to 0.4928 stars (-0.1594), 40.96% to 39.29% (-1.67 points); 9 round-level wins, 14 losses, 0 ties. PPO used 184 games (eight per round) and was therefore a small continuation experiment, not pure PPO from scratch. Evidence does not establish that PPO generally fails. Smoke round 7 with eight policy fitting steps in the documented smoke recipe: 0 stars, 9.33% standalone; loss 8.15, 2,968 teacher samples, 13 teacher bases, 47.91% waits; PPO absent. Imitation loss is not a success metric.

### Public strategic ranker

Current V4 trains a *separate* linear model using public-layout macro proposals and actual training outcomes. 209 features (192 hashed descriptors + 17 route-relative features), minimum 12 examples, half-budget independent exploration. It chooses plans, not per-action tactics. There is no comparable public ranker curve for run04 without its database.

## 4. Learned versus random selection

| Evidence | Learned stars | Random stars | Learned destruction | Random destruction |
|---|---:|---:|---:|---:|
| run04 top-two search, 20-round README aggregate | 1.52 | 1.67 | 68.48% | 64.33% |
| cleanup smoke01 round 7 search (budget 1 in documented recipe) | 1.667 | 1.667 | 66.67% | 63.00% |
| cleanup smoke01 round 7 standalone | 1.667 | 1.667 | 66.67% | 63.00% |

Run04: -0.15 stars, +4.15 destruction points. **No measured advantage on the primary objective.** Both search arms used two public hypotheses and one actual attack logically; caching means that engine executions are not three per observation. The random baseline was one draw per base repeated across 20 rounds; neither 60 results nor the round means are independent draws. Early fallback should be separated using the raw evaluation `ranker_ready` field. The smoke experiment has a different generator, pool and budget; its single round is not comparable. Budget-one mixed control cannot mix two families. Per-base pairs and checkpoint-ready outcomes are missing in the available console excerpt.

`evaluate_v4.py` extracts all completed rounds from read-only SQLite preferentially, or JSON reports; partial console input is labelled separately. It calculates matched per-base pairs only when logical budgets match; offline comparisons use ready base-round or round means, not fictitious corresponding candidate identities. Invalid attacks count zero. It reports checkpoint trajectories, distinct IDs, separate archive bests, available realized command lists, failure flags, and cached cycle-zero records. A separate matched-cache subset diagnostic is explicitly biased and cannot establish the complete candidate pool. A DB cache entry is not an engine-execution counter.

## 5. Candidate generation quality and complete-pool protocol

The offline generator offers historical scripts, fresh macros, explicit concepts, genome mutations and phase edits. Public V4 generates fresh or objective-specific macros only. Prior to the balanced generator, concept and style could be correlated. Current plan construction uses fixed geometrical anchors and entry routes. A distinct ID can still produce identical commands; script mutations are deduplicated against effective commands, not all macro outcomes.

There is no complete validated candidate pool in the accessible data. It is therefore **unknown** whether run04 contains missed three-star candidates, the ranker is selecting poorly, the public hypothesis misranks the attacks, the controller yields weak execution, or the generators create too-similar tactics.

The optional native evaluation path requires an archive and *clean exact project and engine revisions*. It reconstructs the historical seed and checks candidate IDs against all recorded validation candidates and cycle-zero cache keys. It additionally checks the checkpoint's selected top plan against the stored ready standalone result. Only the archived subset can be verified; membership does not prove the unrecorded entire pool bit-for-bit. It freezes weights/ranking, then scores every candidate on the public hypothesis, then actual environment for retrospective scoring only. No validation labels feed any model. Reuse cache only for verified historical identities. Frozen multi-seed mode is separate and intentionally does not reuse historical caches.

For each complete pool the tool reports lexicographic best/worst/middle, regret as component differences (destruction difference may be negative if stars differ), exact uniform single-plan expectation, all n(n-1)/2 unordered pair outcomes weighted by both random orders, public tie breaks by actual selector order (including tick), top-1/3/5 public-selected and oracle-within-top-k performance, tied-rank Spearman, pairwise accuracy (actual equal scores omitted, prediction ties half credit), public/actual agreement, missed triples and distinct action lists/commands. Constant rank correlations are undefined. At n=18 there are 153 unordered pairs, 306 equally weighted ordered outcomes; no extra engines needed for the random expectation. Partial pools are retained but are not scored as complete. Exact controls have the same candidate pools and logical budgets. The layout-independent style/operator preference is estimated from **training** experiences only, and is a final-archive diagnostic, not a time-matched historical training comparator.

The causal interpretation is conditional: low oracle performance points to generator/controller attainable strength jointly; high oracle with high regret points to selection; poor public/actual agreement points to hypothesis fidelity; identical effective scripts point to redundancy. To isolate execution, compare a fixed opening and policy under matched controller variants or verified scripted replay (not by final percentage alone).

## 6. Strategic behavior

Code-level responsibilities (not measured frequency):

| Decision | Owner |
|---|---|
| Concept, intended targets, side, geometry, style and macro parameters | Predefined generators; learned ranker chooses among proposed combinations |
| Air defense priorities and Sweeper avoidance | `strategic_search.geometry`, route/path cost and static defense profiles; not an independently learned navigation policy |
| Balloon entry, wave shape and route | Rule-based Controller selects deployment around entry and redirects reinforcement; native units choose their own targets |
| Funnel and initial hero timing | Hardcoded Duke/Queen opening, aim/delay and macro parameter rules |
| Warden, supporting heroes and spells | Controller conditions on wave age, proximity, blockers, threat and remaining cards |
| Cleanup, unused troops | Rule-based cleanup/reinforcement logic and native remaining inventory |
| Revealed Tesla/enemy reactions | PublicView opt-in viewer evidence; conditional Poison and threat logic; no learning of reaction rules |
| Selection with search | Public-hypothesis simulations choose best ranked candidate; actual hidden info used only to score retrospectively |

The ranker can use layout-feature interactions via relative distances to Town Hall, defenses and air defenses. The hashed static layout counts are constant within a pool, so additive layout-only terms cannot change its order (apart from interactions/hash collisions); relative features can. This is capability, not proof of use. Compare a frozen model against the training-only style/operator baseline on complete pools, examine per-base style/operator frequencies, entry/target differences and identical command sequences. Run a feature ablation with layout terms held fixed only as a separate frozen diagnostic, not retraining. The evaluator reports available selected styles/operators and per-base distinct IDs; older run04 may lack these labels. A current controller can use observed enemies, while the neural policy cannot (see V5 design). Existing failure flags from offline attacks may describe Balloon losses, lack of Warden support, surviving Town Hall and unused spells; counts cannot establish a controlled causal effect.

## 7. Generalization

`python3 training/multi_data.py` passed locally: 13 training Base04–16, three development Base17–19, two held-out Base20–21. Exact duplicate/related layout checks passed. No final-test attacks were performed. Layout variants must remain in the same split. The test files were read only by dataset integrity checks.

Current fixed seeds per validation base are 600001 + base number * 101 for strategy, 400001 + base number * 100 for network. They are the historical comparison, not independent samples. Checkpoints and patience stopping use the same three layouts, creating validation selection bias. More repeated training or validation games cannot establish unseen-layout generalization. Neither the old archive-best records nor repeated validation controls prove transfer.

The independent frozen run pre-registers seeds 731001, 731019, 731037, 731053, 731071, 731089, 731107, 731129, 731147, 731161 and one checkpoint hash before simulations. For 3 layouts × 10 seeds × 18 candidates × 2 environments, full cost is 1,080 executions without reuse. Report per-layout mean and within-layout seed SD separately from SD of the three layout means. All planned pools and incomplete ones must be recorded. These remain development layouts, not independent test. Proper future comparison requires many original held-out layout families, frozen model selection, independent training seeds and paired confidence intervals clustered by layout.

## 8. Computational performance and profiling

No engine wall-clock profile was possible locally. Do not quote the number of archived candidates as completed engine battles/sec or invent a throughput number. The smoke progress records count experiences, not native starts or full wall time. If the initial smoke actually used the documented 20-minute command, 298 stored experiences/1,200 seconds would be approximately 0.248 records/s and seven complete rounds in that interval; this is a conditional end-to-end archive-record proxy, not measured engine throughput. It includes a partial round, training, validation and cached results.

Current code inspection:

- `continuous.py` uses one worker and one torch thread. Training, teacher replay, fitting and validation are serial; each base repeatedly builds layouts and static maps, and each next batch refits the ranker from the whole archive.
- LaloEnv reset/step always constructs the older exact tensor observation even when public View or PublicView subsequently constructs another observation. This is plausible avoidable overhead and a privacy boundary to test; not yet a measured bottleneck.
- Interactive native stepping returns frames, uses 6-tick placements and 16/64-tick waits. The controller repeatedly projects state, evaluates geometry and acts. Engine startup, reset, per-step IPC/native computation, Python projection, feature extraction and fitting must be distinguished.
- Offline reports contain summed execution wall seconds, logical budgets, overlap and union-candidate records; these are not actual starts, and exclude other stages. Teacher verification replay is additional compute. Strategy reports lack reliable elapsed counters. SQLite WAL and compressed JSON may impose increasingly expensive scans; report rewriting grows with round count.
- Native batch `run_many` compiles fixed command scripts. It cannot replace feedback-controlled decisions or PPO rollouts without changing semantics. The existing replay benchmark compares exact endpoint and natural horizon including star/damage/final tick parity; any known mismatch invalidates a proposed substitution.

Prioritized measurements (no production optimization):
1. Measure full-pool native wall throughput, count physical calls, cache reuse, controller planning and Python subprocess wait. Separate native public/actual scores; use cProfile only for Python, not engine CPU.
2. Run `engine_probe.py` and `replay_benchmark.py` with 1/2 workers under equal workloads after checking Codespace CPU quota and memory; record native worker memory and parity. Expand worker count only when safe.
3. Instrument read-only copies or bounded synthetic workload for reset/step, projection, feature extraction, inference, fit, SQLite and report serialization. Full model fitting must never update a historical checkpoint. Use separate time per stage and end-to-end measures, plus CPU and RSS of **worker processes** (Python RSS is not total). Evaluation profile currently measures engine initialization, environment setup, generation/feature, ranking, play/planning, serialization and Python process CPU/RSS; it does not measure fitting or native process CPU. Archived execution times are separately summarized.
4. Only after measuring, consider skipping unused private tensor computation (risk: behavior/diagnostic change), caching static features/geometry and fit sufficient statistics (risk: invalidation/reproducibility), parallel independent rollouts (risk: resource contention/order dependence), and replacing only verified fixed-script scoring with batch (risk: score/tick mismatch). Do not change tactics or engine now.

For scaling, if B training layouts, offline budget b=4 per arm, shared exploration at least 1, strategy budget s=4, then distinct offline + strategic candidate records per layout are between 8 and 11, before teacher/validation/PPO work. Conditional time at *hypothetical* 0.25 such records/s:

| Layouts | Candidate records/round | Hours/round (conditional) |
|---:|---:|---:|
| 50 | 400–550 | 0.44–0.61 |
| 100 | 800–1,100 | 0.89–1.22 |
| 250 | 2,000–2,750 | 2.22–3.06 |
| 500 | 4,000–5,500 | 4.44–6.11 |

These are scenario calculations, not realistic capacity forecasts. The smoke record proxy cannot be assumed constant when budgets, workers, archives, teacher sizes or initialization change. Measure full round wall time at 13 then 50+ layouts before extrapolating. For R rounds multiply the measured round cost, and account separately for fixed validation and checkpoint writes.

## 9. Dataset scalability

**Not ready for hundreds of bases without work.** Current `GROUPS` fixes numbered ranges and required object counts (500 total, 350 walls, Base01 as class reference). Filename parser requires `Base<number>.json`; several seed formulas use only the last two characters, producing collisions at three-digit IDs. Reference bases and layout relations are hardcoded. Duplicate/related checks loop over pairs, exact canonical rotations/reflections plus wall signatures; near duplicates with moved walls need review. Dataset fingerprint covers byte content for assigned bases, but arbitrary IDs, sources and schemas are not yet represented. Store revisions guard resume/inherit; different manifests must not silently mix.

Proposal, not implementation:

- Introduce versioned manifest with stable opaque layout ID, original source/provenance, content hash, canonical geometry and wall hash, family ID, town hall/version, transform, split, normalized file path, missing-field policy, validation status and schema version. Split by family once using deterministic seeded assignment; never reshuffle existing reserved tests.
- Input contract: coordinate frame and grid extent, tile origin/center semantics, object type IDs mapping to game database, positions and footprint/orientation, levels/default provenance, defensive states/directions/heroes/guardian/castle/traps with explicit unknown vs absent, version and source licensing/authorization. Ask for representative schema samples and authoritative mapping before writing importer; reject unsupported or ambiguous records rather than silently guessing.
- Stage ingestion in an isolated folder; parse/normalize, validate counts and overlap, fingerprint canonical geometry under eight transforms, group near duplicates using indexed wall/object similarity and manual review, then publish manifest and a quarantine report. Stable per-layout hash-derived seeds instead of suffix arithmetic.
- Database: incremental indexed provenance per candidate, immutable setup/manifest/engine/feature version, distinct effective command hash, append records, batch cursor, checkpoints tagged with train/validation manifest hash. Avoid repeated whole archive scans and fitting for every base; streaming, bounded batches and incremental aggregates. Current compressed frame archives and checkpoint growth must be measured by bytes per verified episode and projected to hundreds of layouts.
- Data split and validation cost should be configurable by manifest, not by filename. Do not change validation/test membership in historical analysis. Store explicit source and effective simulation budgets; preserve backward-compatible readers and migration as new archives only. Measure peak CPU/RSS and disk footprint, parallel rollout safety, archive read/write rates, and checkpoint load time.

## 10. Architecture recommendations and next development steps

| Approach | Strength and sample efficiency | Limitation and fair comparison |
|---|---|---|
| V4 (frozen) | Existing actionable proposals, inexpensive learned ranking, reactive controller | Narrow action repertoire, hidden offline labels separated, no demonstrated public star advantage; retain as baseline |
| Evolutionary search without network | Strong local optimizer over plans/commands; inspectable, no network fit | High inference simulations; privileged retrospective scoring cannot be used for deployment; reactive behavior only if genome/controller explicitly provides it |
| Pure PPO from scratch | Can discover strategies/feedback rather than select predefined concepts; partial observations possible | Large exploration/sample cost; sparse triples, long horizon, high-dimensional action space and current observation gaps; not guaranteed to beat V4 |
| Hybrid | Can leverage effective existing knowledge and search while learning flexible policy | Complex credit attribution and costly inference; separate from pure PPO, compare removal of teacher/predefined components |

Fair future test: identical fixed army, layout families, visible information, legal action interface, engine version, time limit and star-first objective. Freeze checkpoint and test seeds before evaluation. Report training battles, environment ticks, CPU/GPU hours, model updates, cache and search budget separately. Evaluate standalone models at zero inference-time search; matched inference budgets in an independent search comparison. Random and nonlearning baseline, several training seeds, paired per-layout effects and uncertainty. Only a separate final held-out evaluation may use Base20/21; do not perform it now. Keep V4, evolutionary, PPO and hybrid logs/checkpoints isolated.

**Single most valuable engineering task:** reconstruct run04's exact full pools, freeze its checkpoint, and measure oracle-vs-ranker-vs-public hypothesis scores before further V4 modifications. Then measure and optimize simulation throughput; then manifest/importer; then V5 environment/pilot. Robustness and screenshot integration are deferred.

## 11. Reproducible commands

Local engine-independent:

```sh
cd /Users/anton/Documents/ChatGPT/COC-AI/coc-ai
python3 training/multi_data.py
python3 -B -m unittest discover -s tests -p test_evaluate_v4.py
python3 -B experiments/evaluate_v4.py \
  --input results/training/continuous \
  --console results/evaluation/evidence/*-console.txt \
  --aggregate results/evaluation/evidence/run04-readme-aggregate.json \
              results/evaluation/evidence/run03-summary.json \
  --out results/evaluation/local-readonly-recheck
```

All ten new evaluator tests passed. Existing suite was attempted: 27 import errors because the local Python lacks PyTorch (and the documented prepared engine environment). No native tests ran. The evidence files and outputs are intentionally ignored by Git.

No branch was pushed. Transfer a Git bundle of the analysis branch to the Codespace using the approved user workflow (for example upload it from VS Code). Do not change the active training checkout. On the Mac:

```sh
git bundle create /tmp/coc-ai-v4-evaluation.bundle analysis/v4-evaluation
```

After uploading this bundle to `/workspaces/coc-ai-v4-evaluation.bundle`, in the Codespace:

```sh
cd /workspaces/coc-ai
git fetch /workspaces/coc-ai-v4-evaluation.bundle \
  analysis/v4-evaluation:refs/heads/analysis/v4-evaluation
git worktree add /workspaces/coc-ai-evaluation analysis/v4-evaluation
cd /workspaces/coc-ai-evaluation
PY=/workspaces/coc-ai/.venv/bin/python
ARCHIVE=/workspaces/coc-ai/results/training/continuous/run04
$PY -B -m unittest discover -s tests
$PY -B experiments/evaluate_v4.py \
  --input /workspaces/coc-ai/results/training/continuous /workspaces/coc-ai-check/results/training/continuous \
  --out results/evaluation/archives
```

If only a JSON report is available, pass it or its folder as `--input`; SQLite is preferable. If a training job is active, read-only analysis is allowed but postpone CPU-intensive native diagnostics.

Extract exact historical revision and create separate clean checkout:

```sh
REV=$($PY -c 'import sqlite3,zlib,json,sys; from pathlib import Path; c=sqlite3.connect(Path(sys.argv[1]).resolve().as_uri()+"?mode=ro",uri=True); print(json.loads(zlib.decompress(c.execute("select value from meta where key=?",("config",)).fetchone()[0]))["project"])' "$ARCHIVE/experience.sqlite")
git worktree add --detach /workspaces/coc-ai-v4-revision "$REV"
git -C /workspaces/clash-battle-engine rev-parse HEAD
nproc
cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max 2>/dev/null || true
free -h
```

The evaluator refuses mismatched engine or dirty historical checkout; do not modify the external engine to force a match. If unavailable, keep archive-only findings. The default frozen checkpoint is the final completed strategic checkpoint; specify `--checkpoint` for predeclared first/best/middle comparisons, never optimize it on these diagnostics. Use new output directories each time. Outer timeout is needed for an engine call that hangs beyond the internal deadline. Example native time allocation **within the 60-minute total**, not a guarantee of completion:

```sh
timeout 25m "$PY" -B experiments/evaluate_v4.py \
  --input "$ARCHIVE" --native-run "$ARCHIVE" \
  --native-root /workspaces/coc-ai-v4-revision --native-mode historical \
  --native-seconds 1380 --profile --out results/evaluation/run04-historical
timeout 25m "$PY" -B experiments/evaluate_v4.py \
  --input "$ARCHIVE" --native-run "$ARCHIVE" \
  --native-root /workspaces/coc-ai-v4-revision --native-mode frozen \
  --native-seconds 1380 --out results/evaluation/run04-frozen
timeout 5m "$PY" -B training/engine_probe.py --workers 2 --repeat 2 \
  --horizons 5 10 --bases Base07 --out results/evaluation/engine-probe.json
# Only if the eligible archived training replay source exists:
timeout 5m "$PY" -B training/replay_benchmark.py \
  --run /workspaces/coc-ai/results/training/strength/replay01 \
  --workers 1 2 --repeat 1 --bases Base08 \
  --out results/evaluation/replay-parity.json
```

Use one worker for the probe if the quota does not support two. If the historical reconstruction aborts, inspect the discrepancy; never silently use the newer generator. A large frozen pool may not fit the allotted time: preserve partial outputs and seek approval for a later continuation rather than extrapolating incomplete pools. For profiling, inspect `native_profile.pstats` with the standard library `python -m pstats`; engine CPU/RSS and fitting stage still require separate instrumentation. A historical cache hit is not a newly executed battle. No new training run is requested or performed.
