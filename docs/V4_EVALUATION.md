# V4 empirical evaluation and diagnostic report

Evaluation date: 2026-12-27. Production baseline:
`c23c66cd76ac6212ea4403432b010eaeeb25a2d7` (cleanup).
Evaluation branch: `analysis/v4-evaluation`. No production training, reward,
engine, importer or iPad code was changed. Stars are primary; damage is secondary.

## 1. Executive summary

**Confirmed (high confidence for these workloads):**

- Across all 111 completed rounds in five separate archives, the offline
  ranker prioritizes stronger training proposals than its matched random control
  when selection capacity exists. The public strategic ranker does **not** show
  the same consistent improvement. In run04, two-plan search averages 1.517
  stars versus 1.667 for the fixed random-search control despite more damage.
- The standalone neural policy is unstable, and run04 never reproduces its
  inherited best checkpoint. Smoke01 standalone earns zero stars in every
  completed round. Run03's PPO continuation was weaker on average than its
  imitation-only comparator; that is not a pure PPO experiment.
- The reconstructed historical pools contain 72 actual and 72 public scores
  (run04: 54 candidates; smoke01: 18). All actual results are valid and no
  candidate triples. Even perfect ranking cannot achieve a triple in these
  pools. The independent ten-seed frozen run adds 30 complete pools (540
  actual candidates, 540 public outcomes). Only one actual candidate triples
  (0.185%); it appears fifth in learned order and is missed by both learned
  standalone and public search. Exact random selection is marginally weaker
  in mean stars, but a layout-independent training-only style/operator baseline
  is stronger than V4 in both one- and two-plan comparisons. The learned
  ranker averages 0.053 Spearman and 52.1% pairwise accuracy. Selection and
  public-hypothesis fidelity are additional limitations.
- The native policy and the controller receive different *visible* information:
  the former excludes rendered enemies and Tesla reveal handling; the latter
  uses them when available. This is a credible limitation, not measured causality.
- Fixed-script batch execution can be faster, but endpoint parity is conditional;
  it is not equivalent to adaptive interactive control. The expensive path is
  repeated reactive stepping and observation/IPC, not linear score inference.

**Plausible (moderate confidence):** weak attainable strategic/tactical strength,
poor ranking and public-hypothesis mismatch jointly limit the public agent.
A narrow controller constrains what the ranker can learn. A more expressive
public PPO environment is worth testing, but not yet shown stronger.
Distinct command sequences are not proof of tactically diverse strategies.

**Unknown:** transfer to genuinely unseen layout families; causal impact of
controller versus proposal generation; separately measured engine CPU,
full training iteration overhead and pure-PPO sample efficiency.

**Decision:** freeze V4 as a reference, improve measured simulation throughput
next, then build the scalable dataset manifest/importer and isolated V5 PPO
environment. See [V5_DESIGN.md](V5_DESIGN.md). No V5 implementation is authorized.

## 2. Evaluated archives and exact revisions

Access was restored to the two-core, 8 GiB Linux x86-64 Codespace. All five
historical SQLite databases were opened using URI `mode=ro`. Source directories
were not altered. Native diagnostics ran in isolated clean detached clones of
the original project and engine revisions; the active checkout and venv were
not changed. No active training process was found before evaluation.
All five archives record engine revision
`328d1d6ead464ea583038fd6bf022c510a432c82`. Old archives do not attest
to clean working trees or Python package versions at training time.
Native diagnostics use the same engine SHA, with unmodified engine code and
existing native runtime assets. Exact archived setups and recorded candidate
identities are checked before serving historical cache entries.

| Run | Project revision | Completed rounds | Experience rows (inherited/new combined) | DB size |
|---|---|---:|---:|---:|
| run01 | `5b082f816cadd6587101c62968c103ea84828466` | 25 | 2,989 | 45 MiB |
| run02 | `aeb501400b3511828e9069561dfde015f22d834e` | 32 | 6,839 | 93 MiB |
| run03 | `d3bc7bc75ca75692ee473f2cbc1a534e951dc10f` | 23 | 9,809 | 233 MiB |
| run04 | `ccc9dbaaab4af649f0c5753fcc7e02e70334cf62` | 20 | 12,607 | 251 MiB |
| cleanup smoke01 | `c23c66cd76ac6212ea4403432b010eaeeb25a2d7` | 11 | 474 | 36 MiB |

run01–04 are at `/workspaces/coc-ai/results/training/continuous/`;
smoke01 is at `/workspaces/coc-ai-check/results/training/continuous/`.
There are 325/416/311/527/300 completed batches respectively; run02–smoke01
also contain an incomplete next batch. Only completed round records enter
the checkpoint curves. Partial-round experiences are labeled separately in
the archive output. All use 13 training, three development and two reserved
test layouts (section 7). Database sizes are rounded filesystem usage.

| Run | Schema | Seed | Pool | Offline arm | Strategy train | Public search | Privileged search | Fit steps | New PPO games/round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| run01 | 1 | 2401 | 18 | 6 | — | 2 | 16 | 24 | 0 |
| run02 | 2 | 2402 | 18 | 6 | — | 2 | 16 | 96 | 0 |
| run03 | 3 | 2403 | 18 | 6 | — | 2 | 16 | 96 | 8 |
| run04 | 4 | 2404 | 18 | 4 | 4 | 2 | 16 | 96 | 0 |
| smoke01 | 4, schedule 2 | 2499 | 6 | 1 | 2 | 1 | 2 | 8 | 0 |

All use three teachers; patience eight from run02; PPO update steps 32 when
configured. run01 initializes from scratch with 5,676 legacy rows; run02
inherits 2,989 experiences and run01 cycle14 policy (1.667/63.33); run03
inherits 6,839 experiences and run02 cycle13 policy (2/66.33); run04
inherits 9,809 experiences, the inherited best policy, 184 earlier PPO rollouts
and 5,676 legacy scripts. run04's 144 lesson rows are not independent layouts.
Smoke01 starts fresh: zero legacy, no inherited model, no PPO. Counts cannot
be summed as unique episodes across ancestors.

Compatibility boundaries:

- run01–03 have offline learned/control arms and neural validation, but no
  public macro ranker. run03 alone evaluates imitation-only followed by PPO.
- run04 introduces distinct public strategy training. Its alternating style
  schedule ties explicit concepts to style (e.g. hall/sweeper/funnel to selinho,
  air_defense/splash_cluster/corridor to itzu). It has a fixed random two-plan
  control but no single-plan random or mixed-family control.
- `f73b516` balances concept scheduling and adds those controls. Cleanup
  uses the new generator, pool of six, one-plan budget and fresh initialization.
  It is an executable smoke experiment, **not** a controlled run04 improvement.
- `134bb98` corrects target-cell conversion: engine placement is at tile
  center (index + 0.5). Some controller distances still mix center/index
  semantics (up to 0.71 tile). Never replay old seeds using current code as
  though resulting plans were identical.
- `2b5a945` adds setup hashes and dataset/archive preflight. Smoke records
  fingerprints; run01–04 lack them. Earlier simulation horizons can terminate
  on loss of troops, unlike explicit full-horizon strategic public/actual
  executions; do not compare early terminal tick with full-horizon destruction.
- Selection orders valid attacks by stars, then damage, then shorter tick
  where used by search. Invalid attacks count zero. Checkpoints are chosen
  by aggregate stars then damage. Logical budgets are not engine executions:
  arms overlap and control outcomes are heavily cached.

Machine-readable evidence: `results/evaluation/archives/evaluation.json`
and `run_0N_*` CSV and SVG files. The archive report and native directories
are ignored by Git. Each source row has provenance and per-base round metrics;
the archive summary is not a merger of incompatible experiments.

## 3. Actual learning progress

### Offline candidate ranker (not deployable strategy ranker)

The ranker learns a regularized regression on 192 hashed features with target
`(101*stars + destruction)/403` and invalid penalty, ready at 12 labeled
examples; it refits before each base. Arms share exploration and overlapping
candidates, and the generator adapts using archive elites. Thus a paired
base-round mean is meaningful, but individual proposal outcomes are not paired
by arbitrary index, and this tests selection on training layouts.

| Run | Ready learned/control stars | Ready learned/control damage | Logical triples learned/control | Ready base-round W/L/T |
|---|---|---|---:|---:|
| run01 | 1.891 / 1.570 | 76.98 / 68.82 | 337 / 161 of 1,938 each | 297/26/0 |
| run02 | 1.817 / 1.474 | 76.42 / 67.56 | 201 / 64 of 2,496 each | 400/15/1 |
| run03 | 1.721 / 1.423 | 74.58 / 66.60 | 114 / 34 of 1,794 each | 278/21/0 |
| run04 | 1.761 / 1.420 | 77.26 / 66.45 | 88 / 25 of 1,040 each | 235/24/1 |
| smoke01 | identical budget-one arms | identical | identical | 0/0/131 |

Smoke01's only arm slot is shared exploration even when weights exist, so
the results do not test offline ranker advantage. run04 has 1,040 distinct
public macro training plans/effective sequences in its completed rounds,
none achieving three stars; smoke01 stores 288 such rows including partial
rounds, none triples. The offline archive contains strong legacy/macro/edit
scripts; that is not the public strategy population. Run04's final experience
population (including inheritance): 5,102 scripts, 5,085 valid, 17 invalid,
753 triples, 5,085 distinct timed sequences; 6,053 macro records, 6,053 valid,
three triples and 6,021 distinct timed sequences; 412 policy records, all
valid, zero triples; 1,040 public macros, all valid, zero triples. The three
macro triples versus 753 script triples provide additional evidence that
archive success is not transferable strategic-policy success. Smoke has
156 macro, 30 policy and 288 public-macro experiences, all valid, no triples,
all distinct. The per-base counts are sums within layout, not across unrelated
layouts. All per-base experience
counts, valid/invalid status, distinct IDs, action sequences and failure flags
are in the population CSV; counts include inherited records unless indicated.

### Checkpoint curves

Values are mean stars / damage (%) on the **same three development layouts**,
with first/middle/best/final completed cycles. All archived per-base validation
outcomes are reported valid, none triple. The complete curves and per-base
tables are in the generated report, rather than only showing the best result.

| Run / validation mode | First | Middle | Best (cycle) | Final |
|---|---:|---:|---:|---:|
| 01 standalone | 0/0 | 0/22.67 | 1.667/63.33 (14) | 0/25 |
| 01 public_budgeted | 1/64.33 | 1.333/64 | 2/67.33 (14) | 1/54.33 |
| 02 standalone | 1/57 | 0/20.33 | 2/66.33 (13) | 1.333/55 |
| 02 public_budgeted | 1.333/63 | 1.667/54.67 | 2/68 (27) | 1.333/55.67 |
| 03 imitation_only | 0/25.67 | 0.667/49.67 | 1.333/55.33 (19) | 0.333/41.33 |
| 03 standalone after PPO | 0/23 | 0.333/44 | 1.667/58.33 (18) | 0.333/47 |
| 03 public_budgeted | 1.667/64.33 | 1.333/56 | 2/68.67 (2) | 1.667/60.33 |
| 04 standalone neural | 0/18.67 | 1/47.67 | 1.667/52 (5) | 1/46.67 |
| 04 public_budgeted | 1.667/63.67 | 1.333/66 | 2/70.67 (2) | 1.333/61 |
| 04 strategy_standalone | 1.333/54.33 | 0.667/54.33 | 1.667/66.67 (3) | 1.333/75.33 |
| 04 strategy_search | 1.333/61.67 | 1.667/65.33 | 1.667/78.33 (13) | 1.667/69.67 |
| 04 strategy_search_control | 1.667/64.33 | 1.667/64.33 | 1.667/64.33 | 1.667/64.33 |
| smoke standalone neural | 0/31.67 | 0/8.67 | 0/31.67 (1) | 0/12.67 |
| smoke public_budgeted | 1/57.33 | 1/58.33 | 1.667/67.67 (10) | 1/55.67 |
| smoke strategy_standalone/search | 1.333/64 | 1.667/64.33 | 1.667/66.67 (5) | 1.333/58.67 |
| smoke all strategy controls | 1.667/63 | 1.667/63 | 1.667/63 | 1.667/63 |

Privileged `offline_oracle` is constant 2/79.67 in run01–04 and 2/71.67 in
smoke01. It is not a deployable policy or an equal-budget comparator.
Run04 averaged 0.433 stars/33.42 damage for standalone neural, 1.567/61.07 for
public budgeted neural search, 0.883/57.52 for strategy standalone, and
1.517/68.48 for strategy search. Its standalone final is below the inherited
cycle-zero score of 2/66.33; its best current checkpoint is already 15 cycles
old. The public strategy standalone damage improves but stars do not; strategy
search regresses after cycle13. Smoke neural mean is 0/14.03.
A cumulative archive best or inherited checkpoint is NOT the current policy.
Imitation loss likewise is not a battle score.

Run03 imitation versus PPO: 0.652/40.96 before PPO, 0.493/39.29 after PPO,
23 wins/35 losses/11 ties per base-round (9/14 round-mean wins/losses),
-0.159 stars/-1.67 damage points. 184 continuation games are far too few to
evaluate general PPO feasibility. No run used pure PPO from scratch.

### Public strategic ranker

It is a separate linear model using public-layout macro proposals and actual
training outcomes: 209 features (192 hashed descriptors + 17 route-relative
features), minimum 12 examples, half-budget exploration. It selects a plan,
not individual tactical actions. In both run04 and smoke it first becomes ready
in cycle1 (respectively three and six initial training fallback batches).
All completed development strategy validations are ready, so their random-like
performance cannot be dismissed as fallback.

## 4. Learned versus random controls

| Within-run comparison | Learned stars | Control stars | Damage learned/control | W/L/T (base-round) | Logical battles/arm |
|---|---:|---:|---:|---:|---:|
| run04 strategy_search vs search_control | 1.517 | 1.667 | 68.48/64.33 | 24/36/0 | 180 |
| smoke strategy_standalone vs random_standalone | 1.545 | 1.667 | 63.24/63.00 | 11/17/5 | 33 |
| smoke strategy_search vs search_control | 1.545 | 1.667 | 63.24/63.00 | 11/17/5 | 66 |
| smoke strategy_search vs mixed_control | 1.545 | 1.667 | 63.24/63.00 | 11/17/5 | 66 |

The fixed random control is one draw per base reused across rounds; 60 paired
outcomes in run04 are not 60 independent layouts or random draws. Run04
search performs two public hypotheses and one actual attack logically;
smoke search one public and one actual. With only one plan, mixed-family
control cannot mix families. Physical cost is lower due to caching; archived
cycle-zero records reveal unique scored candidates, not reliable engine-start
counts. No other historical validation comparator is invented.

| Run04 base | W/L/T | Delta stars | Delta damage points |
|---|---:|---:|---:|
| Base17 | 17/3/0 | +0.85 | +10.95 |
| Base18 | 7/13/0 | -0.30 | -2.10 |
| Base19 | 0/20/0 | -1.00 | +3.60 |

Smoke standalone Base17: 4/3/4, -0.273 stars, +4.82 points; Base18:
7/3/1, -0.091, +7.91; Base19: 0/11/0, 0 stars, -12 points.
Higher damage can still mean fewer stars. Base19 especially demonstrates why
damage must not be used as the primary objective.

## 5. Entire historical candidate pools

Reconstruction used exact archived project/engine SHA, setup and seed
(`600001 + base_number*101`), not the cleanup generator for run04.
All observed candidate identities matched: run04 12/9/9, smoke 4/5/2
for Bases17/18/19 respectively. Reconstructed final top selection also matches
its archived ready standalone identity. Unrecorded candidates cannot be
historically identity-verified independently. The final strategic weights are
frozen. Public scoring uses the public hypothesis; hidden actual scoring only
retrospectively, never for model input or update. 52 physical runs + 56
verified cached outcome records for run04, 14 + 22 for smoke. All 144
public/actual outcome records are present, including all 72 actual valid
attacks. This is not a selected-subset benchmark.

### run04 (18 per layout, 153 unordered pairs per layout)

Scores shown as stars/damage. Both central values are shown for an even pool;
ties are explicitly retained. Rounding is display only.

| Base | Worst | Middle scores | Oracle best | Model top1 | Exact uniform single | Learned top2 public search | Exact random2 public search |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | 0/44 | 1/63, 1/68 | 2/77 | 1/68 | 1.278/62.33 | 2/61 | 1.431/65.25 |
| 18 | 0/41 | 2/57, 2/58 | 2/79 | 2/79 | 1.722/61.78 | 2/79 | 1.869/64.95 |
| 19 | 0/47 | 1/71, 1/71 | 2/80 | 1/79 | 1.278/65.89 | 1/69 | 1.392/67.73 |
| Mean | — | — | 2/78.67 | 1.333/75.33 | 1.426/63.33 | 1.667/69.67 | 1.564/65.98 |

The top1 model loses 0.093 expected stars despite +12 points. Two-plan
search with final weights gains just 0.103 expected stars/+3.69 points
against exact random2; the **20-round** fixed-control result is negative
and the final three-layout advantage is not evidence of general improvement.
Exact random single W/L/T per base: 9/8/1, 17/0/1, 11/6/1. Exact
two-plan W/L/T against both orderings (306 equally weighted per base):
176/96/34, 272/0/34, 92/186/28. All 153 pairs are enumerated, including
the public selector's tie-break order. No additional engine starts are
needed to calculate the distribution.

| Base | Learned Spearman / pairwise accuracy | Public Spearman / pairwise accuracy | Model top3 / top5 oracle included | Top1 regret (stars, points) |
|---|---:|---:|---|---:|
| 17 | .255/.582 | .497/.673 | yes/yes | 1,9 |
| 18 | .050/.517 | .652/.735 | yes/yes | 0,0 |
| 19 | .046/.530 | .244/.573 | no/no | 1,1 |

Public selector picks 2/61 for Base17 even with the true 2/77 in the top3;
Base19 remains 1/69 in top3 and top5, oracle 2/80. Public predictions
exactly match actual stars/damage only 1/54; mean public bias +0.056 stars,
+6.02 damage points. Rank correlations handle ties with average ranks;
constant scores yield undefined correlation; tied actual pairs are omitted,
prediction ties receive half credit. This is imperfect ranking, not no signal.
The simple layout-independent preference learned **only from training**
style/operator means scores 1.333/68 standalone and 1.667/63.67 top2
public search. It matches learned stars across the three layouts; the learned
model's higher damage does not prove layout-specific strategic transfer.

### cleanup smoke01 (six per layout, different generator and budgets)

| Base | Oracle best | Median pair | Model top1 | Exact uniform single | Training preference |
|---|---:|---:|---:|---:|---:|
| 17 | 2/77 | 1/81,2/66 | 1/61 | 1.500/69.67 | 2/73 |
| 18 | 2/75 | 2/55,2/59 | 2/63 | 1.667/60.17 | 2/63 |
| 19 | 2/55 | 1/64,1/70 | 1/52 | 1.167/62.50 | 1/63 |
| Mean | 2/69 | — | 1.333/58.67 | 1.444/64.11 | 1.667/66.33 |

Top1 yields -0.111 stars/-5.44 points versus expectation. W/L/T:
1/4/1, 4/1/1, 0/5/1. Ranker Spearman .257/.943/-.543,
pairwise .600/.933/.267. Public score exact agreement 2/18. The two-plan
diagnostic is computed for completeness but **not** the historical
budget-one comparison. All 18 and all run04 54 effective timed command
sequences are distinct within their respective base pools.

### Interpretation

- **A, candidate generation:** the ceiling of the joint generator/controller
  is low: 0/72 triple candidates, so missed triple frequency is 0/6 pools
  because none exists, not because selection is perfect.
- **B, learned ranking:** weak model rank correlations and positive oracle
  regret on two run04 bases and all smoke bases show selection losses too.
- **C, public hypothesis:** often optimistic and misorders candidates. It
  improves pairwise ordering compared with the learned ranker in run04,
  but better prediction is not exact or guaranteed correct search.
- **D, tactical execution:** controller restricts all plans. Cannot isolate
  whether bad openings or execution prevented triples without matched
  controller/controller-free tactical ablations.
- **E, diversity:** no exact effective duplicates within these pools, but
  distinct timings/commands can still implement the same macro concept.
  Broader tactical and layout diversity remains an open problem.

## 6. Strategic behavior

| Decision | Owner |
|---|---|
| Concept, intended targets, entry, shape, style | Predefined generators; model chooses a combination |
| Air defense priorities and Sweeper avoidance | `strategic_search.geometry`, route/path cost and static profiles |
| Balloon entry, waves, route | Controller deployment geometry and reinforcement; native units choose targets |
| Funnel and initial hero timing | Hardcoded Duke/Queen opening, aim/delay and macro parameter rules |
| Warden, supporting heroes and spells | Controller conditions on wave age, proximity, blockers, threat and inventory |
| Cleanup and remaining troops | Controller cleanup/reinforcement and local inventory |
| Tesla/enemy reactions | PublicView opt-in visible actor/reveal evidence; conditional Poison and threat rules |
| Search selection | Public-hypothesis simulations, no hidden actual info used to choose |

Final run04 model selects selinho/hall/west, itzu/fresh/west, and
selinho/hall/south on Bases17–19. Smoke selects selinho/sweeper/west,
itzu/funnel/east, itzu/fresh/south. In smoke on Base19 the model chooses the
same itzu/fresh candidate in all 11 rounds despite changing weights; on Base17
and 18 it selects four and five distinct candidates. Run04 standalone
chooses 7/5/6 distinct candidates over 20 cycles. Geometry is already
layout-conditioned in the generator. Ranker features can model route-relative
differences but additive layout-only counts are constant within a pool.
Different sides are not proof of learned layout dependency; the training-only
style baseline and weak ranking show no strong incremental evidence.

Native behavior audit: visible enemy evidence appears in all 72 actual
candidate outcomes; 52/54 run04 and 17/18 smoke outcomes have at least one
revealed Tesla (counts in native candidate CSV). Median first-air deployment
tick 1082 in each run, Warden follows first Balloon by 12 ticks in 45/54 and
16/18 cases respectively. That regularity is a controller signature, not
learned timing. Counts record valid requested commands and locally estimated
inventory, not independent engine receipt verification. Training population
flags often include balloon casualties while defenses remain, Warden loss
with balloons alive, surviving Town Hall and unused spells; flags are
correlations, not causal diagnoses. Full action histories and native candidate
data support further trace analysis. The audit of missing neural observations
is in [V5_DESIGN.md](V5_DESIGN.md).

## 7. Generalization and independent seeds

Verified dataset split: Base04–16 training (13); Base17–19 development (3);
Base20–21 reserved (2). Dataset integrity checks pass; no final-test battle
was executed. Historical fixed validation seed is preserved. Validation rounds
are repeated uses of the same layouts, not independent tests. Patience and
checkpoint selection use the same three layouts and introduce selection bias.
No honest inference of unseen-layout transfer is possible from this dataset.

The separate frozen-final run04 checkpoint evaluation pre-registers seeds
731001, 731019, 731037, 731053, 731071, 731089, 731107, 731129, 731147, 731161;
3 layouts × 10 seeds × 18 candidates × 2 hypotheses = 1,080 physical outcomes
without cache reuse. It interleaves layouts per seed and freezes the checkpoint
hash and schedule before any simulation. Full pools are analyzed independently;
partial pools are retained but never treated as complete. Layout mean
variation and within-layout seed SD are separate. All 30 pools completed. See section 12 for the final measurements. More seeds on
these three layouts do not create more independent layouts.

## 8. Computational performance

Measurements on the Codespace: 2 visible CPUs, 8 GiB RAM, 32 GB disk,
approximately 14 GB free at inspection; CPU PyTorch 2.16.0.
The training loop uses one worker/one torch thread. Native diagnostics use the
existing engine runtime with no changes or training. Profile timings are nested.

| Stage | run04 profiled historical (52 new scores) | smoke01 unprofiled (14 new scores) |
|---|---:|---:|
| Engine initialization | 14.020 s | 1.727 s |
| Environment setup | 8.029 s | 3.385 s |
| Candidate generation (incl. features) | .267 s | .023 s |
| Base features (nested) | .0594 s | .0076 s |
| Ranking inference | .00131 s | .00054 s |
| Public executions | 47.603 s | 9.698 s |
| Actual executions | 55.727 s | 9.633 s |
| Controller planning (nested in play) | 48.830 s | 6.744 s |
| Report serialization | 41.939 s | .867 s |
| Total wall | 167.841 s | 25.507 s |
| Python process CPU time | 122.812 s | 16.835 s |
| Max Python RSS | 1.25 GiB | .35 GiB |
| New outcomes / wall second | .310 | .549 |
| New outcomes / play second | .503 | .724 |
| Verified reused outcome fraction | 56/108 (51.85%) | 22/36 (61.11%) |

The profiled run includes expensive evaluation-only serialization of repeated
full payloads; the evaluator now serializes a small atomic progress record and
writes final full data once. These numbers must not be attributed to training
archive writing. Python CPU divided by wall is not aggregate engine+Python CPU.
Native engine CPU/RSS and IPC transport are not independently isolated here.

cProfile nested cumulative costs (run04): reactive play 103.29 s;
`LaloEnv.step` 50.19 s; `game_state.observe` 40.40 s;
`clash_sim._receive` 43.81 s including queue/lock waits ~34.5 s;
JSON decode ~17.4 s. These overlap and cannot be summed. Per-step native
runtime versus IPC/observation overhead needs explicit instrumentation. The
older reset/step builds a privileged tensor even when discarded for public
View; this looks like avoidable work and should be tested. The archive has no full training round wall clock or engine-only
CPU/RSS. The following separate bounded profile measures stored training
rows and an in-memory copy of the final imitation model, not a fresh training
run or validation update. No model is saved.

| Training-only archive profile (run04) | Workload | Wall |
|---|---|---:|
| SQLite cursor fetch | 12,607 experience records | 0.169 s |
| JSON/zlib decode | 33,425,852 compressed bytes | 4.314 s |
| Full scan/compact features | 12,607 records | 4.521 s |
| Offline linear fitting (no I/O) | 11,155 × 192 features | 0.240 s |
| Public linear fitting (no I/O) | 1,040 × 209 features | 0.021 s |
| Compress/serialize | 32 training payloads | 0.0217 s |
| SQLite WAL write probe | 32 rows, one commit each, separate new DB | 0.0304 s |
| Imitation checkpoint load | final cycle20 | 0.117 s |
| Training teacher lookup/decode/grid audit | 39 lessons, 3,262 decisions, 13 layouts | 3.447 s |
| Public tensor encode | 64 stored frames | 0.0519 s |
| Public encode + neural inference | 64 stored frames | 0.1811 s |
| Imitation fitting (throwaway copy) | 8 steps, batch32 | 3.434 s |

About 2.83 ms per encoded decision with inference, versus 0.81 ms encoding
alone; subtracting timings is only a rough incremental inference estimate.
A 96-step fit scales to roughly 41.2 s if per-step cost remains constant;
not a measured 96-step fit. Full archive scan is highly relevant: production
refits before each base and scans all prior experience records (plus other
teacher queries). At final run04 archive size, 13 offline scans + fits would
alone cost roughly 62 s versus 71.8 s median offline simulation stage per
round. This is diagnostic, not measured historical round wall time.

Read-only source archive, isolated scratch DB, original ranker function,
and original imitation trainer on a discarded checkpoint copy were used.
See `archive-profile/archive_profile.json` for CPU timings and workload
details; independent engine CPU/RSS, full teacher replay, validation-only
wall time, reset-only in full games, aggregate host CPU and GPU utilization
remain unmeasured. Archived lessons are used for microbenchmark only,
never to train V5.

| Archive | Offline union records | Summed simulator s | Records/s | Mean offline base batch s |
|---|---:|---:|---:|---:|
| run01 | 2,917 | 2,381.18 | 1.225 | 7.327 |
| run02 | 3,754 | 3,301.40 | 1.137 | 7.936 |
| run03 | 2,786 | 2,249.55 | 1.238 | 7.233 |
| run04 | 1,698 | 1,469.02 | 1.156 | 5.502 |
| smoke01 | 156 | 129.74 | 1.202 | .832 |

Offline stage only, with partial rounds included. These are archived union
candidate records divided by recorded simulator stage wall time, not
end-to-end training or necessarily independent native starts. Actual per-round
and per-base stage times are in the batch CSV. Run04's completed-round offline stage median is 71.84 s (65.76–78.78 s).
Other archive medians: run01 95.77, run02 102.79, run03 93.58, smoke 10.78 s.
These exclude strategy, teachers, fit, validation.

### Native batch vs interactive replay (training Base08 only)

Four archived replay05 fixed programs, same setup, seed, commands and
recorded exact endpoints. Actual engine revision matches archive revision.
No validation or test bases in the benchmark.

| Workers | Mode | Interactive wall | Batch wall | Compile | Speedup incl. compile | Scores/ticks equivalent |
|---|---|---:|---:|---:|---:|---|
| 1 | exact endpoint | 2.970 s | 1.470 s | .0064 s | 2.01× | 4/4, 4/4 |
| 2 | exact endpoint | 3.116 s | 1.341 s | .0066 s | 2.31× | 4/4, 4/4 |
| 1 | natural limit | 2.970 s | 1.537 s | .0064 s | 1.92× | 4/4, not all ticks |
| 2 | natural limit | 3.116 s | 1.497 s | .0066 s | 2.07× | 4/4, not all ticks |

Second worker improved batch exact endpoint throughput only ~9.6% here;
small workload, no independent repetitions. Natural endpoint parity fails
despite identical scores; do not switch training replay blindly. Reactive
battle actions depend on intermediate observations and cannot be compiled
in advance. Short engine probe (Base07, 2 workers, 2 repeats):
startup 2.178 s, reset/open 7.56–7.82 ms, 5 s prefix 15.51–16.23 ms,
5/10 s future 12.37–23.97 ms, total 36.42–47.37 ms, 373–466 simulated
seconds per real second for those **short sparse-action** segments.
Confirmed command receipts, repeated traces and reset/prefix parity; actor
visuals available; cached score lookup ~15 microseconds. Reported parallel
short probe speedup .94× (no benefit). All probe outputs and full test log are
under `results/evaluation/benchmarks/`. Do not extrapolate these short engine
segments into full reactive episode throughput.

### Scaling scenarios and priorities

Using run04 measured offline records/s 1.156 and unprofiled reactive
play/s .724, assume four strategy candidates and 4–7 union offline candidates
per training layout, same full battle/workload, serial execution, no cache
savings, no fit/teacher/validation/setup/I/O costs. The longer unprofiled
frozen diagnostic measures 0.675 reactive plays/s excluding setup/report;
using that more conservative rate gives 9.40–11.98 s per layout, rather than
8.99–11.58. The table below preserves the smoke-based scenario. Candidate stage estimate
is 4/.724 + (4–7)/1.156 = 8.99–11.58 seconds per layout per round:

| Training layouts | Candidate records/round | Candidate stage hours/round |
|---:|---:|---:|
| 50 | 400–550 | 0.125–0.161 |
| 100 | 800–1,100 | 0.250–0.322 |
| 250 | 2,000–2,750 | 0.625–0.804 |
| 500 | 4,000–5,500 | 1.249–1.608 |

This is a stage estimate, not guaranteed end-to-end capacity. In reality
teacher replay, fitting the increasing archive, checkpoints, public
validation and CPU contention may dominate at scale. Multiply by round
count and separately measure non-candidate work; a 50-layout pilot is
necessary before extrapolating hundreds. See V5 design for pure-PPO
battle-count scenarios.

Ranked next engineering opportunities (not production changes in this task):

1. **Instrument and remove redundant observation/projection work**:
   measure per-step native/IPC, observe and controller costs; avoid discarded
   privileged tensor on public path, reuse static maps safely. Largest
   measured reactive bottleneck; no promised speedup, enforce observation
   and command/score parity.
2. **Batch only fixed scripts, with endpoint parity**: measured ~2× on four
   programs; require larger repeated training-only corpus and receipt/end
   verification. Incorrect horizon can change scores or time objective.
3. **Parallelize independent complete interactive rollouts**: measure one vs
   two workers under actual CPUs, memory and IPC; no gain established on
   sparse probe, avoid oversubscription. Separate engines per episode; no
   batch substitution of reactive decisions.
4. **Avoid full-history fitting/scanning and serialization**: the 4.52 s scan
   is measured and much more costly than the 0.24 s offline fit at final
   archive size; use indexed compact feature storage/cache or sufficient
   statistics only with exact weight/selection parity. This may become the
   dominant cost as the archive grows. Use bounded checkpoint writes; do not
   silently change sample distribution or reproducibility.
5. **Use batched model inference/GPU only after inference profiling**:
   current linear ranking is negligible; GPU cannot accelerate native CPU
   simulation.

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

**Single most valuable next engineering task:** instrument the full reactive
simulation/observation path and eliminate verified redundant work, preserving
public information and command/score parity. The complete historical pools
already establish why simply making the V4 ranker more complex is premature.
Then manifest/importer, then isolated pure PPO pilot. Full robustness and
visual integration remain deferred.

## 11. Reproducible evaluation commands

All analysis code and reports are authored in English. Results remain ignored
by Git. Local evaluation without the engine:

```sh
cd /Users/anton/Documents/ChatGPT/COC-AI/coc-ai
python3 -B -m unittest discover -s tests -p test_evaluate_v4.py
python3 -B experiments/evaluate_v4.py --input /path/to/continuous/archives \
  --out results/evaluation/archives
```

The Codespace used the existing venv and separate clones. Transfer the
analysis branch with a Git bundle if necessary; no push is needed. Example
from a clean source with the existing historical Git objects and runtime assets
(no source checkout changes):

```sh
# Mac
git bundle create /tmp/coc-ai-v4-evaluation.bundle analysis/v4-evaluation
# Upload bundle to Codespace, then:
cd /workspaces
git clone --shared /workspaces/coc-ai coc-ai-evaluation
git -C coc-ai-evaluation fetch /path/to/coc-ai-v4-evaluation.bundle \
  analysis/v4-evaluation:refs/heads/analysis/v4-evaluation
git -C coc-ai-evaluation switch analysis/v4-evaluation
mkdir -p /workspaces/v4-native
git clone --shared /workspaces/clash-battle-engine /workspaces/v4-native/clash-battle-engine
git -C /workspaces/v4-native/clash-battle-engine checkout --detach 328d1d6ead464ea583038fd6bf022c510a432c82
# Copy the existing ignored native runtime/extraction assets only.
cp -a /workspaces/clash-battle-engine/.tools /workspaces/v4-native/clash-battle-engine/
cp -a /workspaces/clash-battle-engine/extracts /workspaces/v4-native/clash-battle-engine/
git clone --shared /workspaces/coc-ai /workspaces/v4-native/coc-ai
git -C /workspaces/v4-native/coc-ai checkout --detach ccc9dbaaab4af649f0c5753fcc7e02e70334cf62
git clone --shared /workspaces/coc-ai /workspaces/v4-native/cleanup
git -C /workspaces/v4-native/cleanup checkout --detach c23c66cd76ac6212ea4403432b010eaeeb25a2d7
cd /workspaces/coc-ai-evaluation
PY=/workspaces/coc-ai/.venv/bin/python
ARCHIVE=/workspaces/coc-ai/results/training/continuous/run04
SMOKE=/workspaces/coc-ai-check/results/training/continuous/smoke01
$PY -B -m unittest discover -s tests -p test_evaluate_v4.py
$PY -B experiments/evaluate_v4.py \
  --input /workspaces/coc-ai/results/training/continuous /workspaces/coc-ai-check/results/training/continuous \
  --out results/evaluation/archives
timeout 5m "$PY" -B experiments/evaluate_v4.py \
  --input "$ARCHIVE" --native-run "$ARCHIVE" \
  --native-root /workspaces/v4-native/coc-ai --native-mode historical \
  --native-seconds 240 --profile --out results/evaluation/run04-historical
timeout 3m "$PY" -B experiments/evaluate_v4.py \
  --input "$SMOKE" --native-run "$SMOKE" \
  --native-root /workspaces/v4-native/cleanup --native-mode historical \
  --native-seconds 150 --out results/evaluation/smoke01-historical
timeout 35m "$PY" -B experiments/evaluate_v4.py \
  --input "$ARCHIVE" --native-run "$ARCHIVE" \
  --native-root /workspaces/v4-native/coc-ai --native-mode frozen \
  --native-seconds 2040 --out results/evaluation/run04-frozen
```

Use new output directories when repeating. Verify all clones are clean and
the project expects the sibling native engine. The tool refuses mismatches
and unsafe base selection. Do not modify the active engine to obtain parity.
An outer timeout guards against blocking native calls. These configured
timeouts fit the 60-minute maximum, including brief probe/test invocations;
only measured completed pools count.

For the benchmark and full test suite, use another isolated evaluation clone
adjacent to the native engine, with the analysis branch checked out:

```sh
cd /workspaces/v4-native
git clone --shared /workspaces/coc-ai-evaluation evaluation
cd evaluation
PY=/workspaces/coc-ai/.venv/bin/python
OUT=/workspaces/coc-ai-evaluation/results/evaluation
$PY -B -m unittest discover -s tests
timeout 3m "$PY" -B training/engine_probe.py --workers 2 --repeat 2 \
  --horizons 5 10 --bases Base07 --out "$OUT/engine-probe.json"
timeout 4m "$PY" -B training/replay_benchmark.py \
  --run /workspaces/coc-ai/results/training/strength/replay05 \
  --workers 1 2 --repeat 1 --bases Base08 --out "$OUT/replay-parity.json"
```

Final full suite: **163 tests passed in 177.247 s** (exit status 0) in the
isolated Codespace evaluation checkout at a2d5b00, including 14 evaluator
regression tests. The earlier c170f68 full suite passed 159 tests in
175.977 s. All 14 evaluator regressions also passed locally; the original
local environment lacks PyTorch, so native results come from Linux,
not estimates from macOS. Remote test log: `results/evaluation/final-test-suite.log`
in the evaluation worktree.
No changes were pushed or merged into main.

## 12. Frozen multi-seed measured addendum (completed)

Frozen run04, cycle20, checkpoint SHA-256
`f7f192f5d608a745e37b2cd5ef7eb22f9929ca261995cf20d0d5fdcc35285cd8`.
30/30 complete pools, 10 seeds for each development layout. 1,080 physical
executions with zero cache reuse; 540 actual and 540 public valid outcomes,
zero invalid results. Runtime 1,656.064 s (27.60 min), 0.652 full outcomes/s;
play only 1,600.489 s (0.675/s). Engine initialization 1.588 s, environment
setup 3.731 s, generation .925 s including feature extraction .288 s,
linear ranking .0149 s, public play 818.586 s, actual play 781.904 s,
controller planning nested 553.474 s, reporting serialization 47.947 s.
Python CPU 1,050.996 s, about 63.5% of one CPU averaged over wall time,
peak RSS 1,475,432 KiB (~1.41 GiB). No engine process CPU/RSS sampling
was obtained; do not treat Python utilization as whole Codespace utilization.
This run uses the improved partial snapshot serializer. It neither fits
weights nor changes any historical data.

### Comparable selection budgets

Each method receives the same frozen candidate pool and public state.
Scores are equal-weight across the three layouts; the ten seeds per layout
are fully complete.

| Method | Mean stars | Mean destruction (%) | Logical public / actual executions per chosen attack |
|---|---:|---:|---|
| Actual oracle (privileged retrospective) | 2.033 | 78.77 | 0 / 18 (diagnostic upper bound) |
| Learned single | 1.467 | 64.00 | 0 / 1 |
| Exact uniform single | 1.413 | 63.33 | 0 / 1 |
| Training-only style/operator single | **1.700** | 64.97 | 0 / 1 |
| Learned top2 public search | 1.567 | 66.07 | 2 / 1 |
| Exact uniform pair public search | 1.526 | 65.18 | 2 / 1 |
| One fixed random pair per seed | 1.467 | 64.90 | 2 / 1 |
| Training-only style/operator top2 public search | **1.667** | 65.27 | 2 / 1 |
| Learned top3 public search (larger budget) | 1.667 | 68.63 | 3 / 1 |
| Learned top5 public search (larger budget) | 1.667 | 69.83 | 5 / 1 |
| Oracle within learned top3 | 1.867 | 70.93 | retrospective only |
| Oracle within learned top5 | 2.000 | 72.60 | retrospective only |

Physical evaluations are shared across all methods: 36 per complete pool,
1,080 total, not a separate rollout per control. Exact random single averages
all 18 candidates; exact random2 evaluates all 153 unordered pairs (306
order-weighted outcomes) per pool. 4,590 unordered pairs overall, no extra
engine calls. Three full public selector ties occur across all pools.
Learned single narrowly beats uniform expectation (+0.054 stars and +0.67
points), and learned two-plan search +0.041 stars/+0.89 points over exact
random pair. The layout-independent *training-only* preference is stronger
by +0.233 stars standalone and +0.100 with equal two-plan search.
Paired single learned vs preference W/L/T 12/16/2; two-plan 13/11/6
(stars first, then destruction). Wins do not necessarily imply better mean
stars. Preference is descriptive from the final training archive, without
validation labels and without learning layout-specific weights. This is
strong evidence against claiming robust layout-conditioned ranker advantage,
not a statistically independent generalization test.

| Base | Learned single | Single random expectation | Training-only preference single | Learned top2 | Random2 expectation | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 1.2/67.8 | 1.222/60.81 | 1.7/64.6 | 1.2/63.7 | 1.316/61.88 | 2/72.1 |
| 18 | 1.7/59.7 | 1.650/63.81 | 1.8/65.2 | 2/67.9 | 1.813/67.27 | 2/84.7 |
| 19 | 1.5/64.5 | 1.367/65.38 | 1.6/65.1 | 1.5/66.6 | 1.448/66.39 | 2.1/79.5 |

| Base | Single exact W/L/T | Two-plan exact W/L/T | Model Spearman / pairwise | Public Spearman / pairwise |
|---|---:|---:|---:|---:|
| 17 | 101/68/11 | 1528/1286/246 | .023/.512 | .243/.592 |
| 18 | 71/97/12 | 1545/1197/318 | .120/.540 | .540/.711 |
| 19 | 91/77/12 | 1368/1324/368 | .017/.511 | .255/.595 |
| Total or mean | 263/242/35 | 4441/3807/932 | .053/.521 | .346/.632 |

These are exact probability distributions, not independent samples for
confidence intervals. Whole-pool scored oracle best appears in the learned
top1 in 3/30, top3 in 7/30 and top5 in 11/30 (ties included). Top1 loses at
least a star relative to oracle in 15/30 pools; mean regret 0.567 stars and
14.77 points. All 540 effective timed sequences are distinct both within
pools and across the ten seeds of each layout. Actual score distribution:
24 zero-star, 270 one-star, 245 two-star, one three-star; overall triple
rate 0.185%. Only one pool has a triple and **it is missed** by the chosen
top1, top2 and top5 public search. Base19 seed731037: itzu/corridor,
actual 3/100, public 2/82, learned rank5. Learned top2/public top5 both
select 2/80. This is a rare feasible plan missed partly by ranker (not in
top2) and by public selector if included in top5. There are no other
triples anywhere in the 30 pools, so selection is not the sole problem.

Public score exact agreement 11/540 (2.04%), mean bias +0.098 stars,
+7.42 damage points. Public ordering outperforms learned ordering but is
far from reliably representing actual outcomes. Model-selected style counts
selinho19/itzu11 while the pool is balanced 270/270. By base selinho counts
8/7/4, fresh operators 10/8/9 of ten; dominant entry sides east/south/north.
Controller and candidate geometry already depend on each layout; this does
not isolate learned layout effects. No causal inference that a particular
style, spell or deployment caused a triple is made.

### Variability: layout versus seeds

| Base | Learned single mean stars/damage | Within-base seed SD (stars / points) | Learned top2 within-base SD |
|---|---:|---:|---:|
| 17 | 1.2 / 67.8 | .600 / 11.91 | .748 / 12.25 |
| 18 | 1.7 / 59.7 | .640 / 6.54 | .000 / 8.53 |
| 19 | 1.5 / 64.5 | .500 / 9.72 | .500 / 9.23 |

Between-layout SD of learned single layout means .205 stars/3.33 points;
seed SD within each layout substantially larger. Three independently
designed layouts remain only three layout units. No held-out layout result,
pure PPO result or robustness claim follows.

All raw candidate traces/metrics remain under
`results/evaluation/run04-frozen/`. Engine-independent reanalysis from
scored pools produces `native_summary.json`, per-pool/per-layout/overall
CSVs, exact comparison CSV and per-layout score SVGs in
`results/evaluation/run04-frozen-summary/`:

```sh
python3 -B experiments/evaluate_v4.py --input results/evaluation/empty \
  --scored-pools results/evaluation/run04-frozen/native_results.json \
  --out results/evaluation/run04-frozen-summary
```

Run the bounded archive-only fit/grid profile separately after simulation,
in a clean evaluation checkout with the same venv:

```sh
timeout 4m "$PY" -B experiments/profile_v4_archive.py \
  --run "$ARCHIVE" --repo /workspaces/v4-native/coc-ai \
  --out results/evaluation/archive-profile --fit-steps 8 --inference-samples 64
```

The archive profile completed, with 14 new regression tests passing locally
and remotely. No native simulations or durable training updates are part
of this profile. Native evaluation wall time for the two historical pool
runs plus frozen run is about 30.8 minutes, plus short benchmarks and
test-suite invocations within the 60-minute budget. No active training
was interrupted; no final held-out battle was executed.
