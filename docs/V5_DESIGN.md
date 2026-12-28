# V5: isolated pure PPO design proposal

## Running the first implementation

Run from the repository root with the Python environment and adjacent
battle engine checkout described in [SETUP.md](SETUP.md).

```sh
python3 -B -m unittest discover -s tests -p test_v5.py
python3 -B training/v5_ppo.py --synthetic --all-training --decisions 512
python3 -B training/v5_ppo.py --base Base04 --seed 2026 --decisions 512
```

The last command needs the native Linux x86-64 runtime. Synthetic scores
are unsuitable for evaluating attack strength. The default is one
64-decision trajectory on Base04. Each layout starts with a fresh policy
and optimizer using the selected seed. The command prints one JSON record
per layout and writes no checkpoints. A false `terminated` flag means
the decision cap cut the trajectory short and the critic bootstrapped the
return.

[Environment](../training/v5_env.py) and [policy](../training/v5_ppo.py)
implement a CPU smoke test. Both actor and critic use the same public
frame. The policy samples action type, then the active parameters. Spatial
logits use a 50×50 field. Each 25×25 bin gets the log-sum-exp of its legal
subcells, so this decomposition preserves the fine distribution without
reducing the logit count. One group contains one to four card taps, six
ticks apart. Each squad tap spends one squad card. Wait lengths are 16,
32, 64, 128 and 256 ticks, clipped and deduplicated at battle end.

The boundary reward is the change in stars plus 0.001 times the change
in destruction percentage points. GAE defaults to gamma 1 and lambda 0.95
per second. Two shuffled PPO epochs use 16 samples per minibatch, clipping
at 0.2 and Adam at 0.0003. These are pilot settings.

The model encodes building types and footprints, explicitly configured
Sweeper and Firespitter directions, team and hero density, health bars,
inventory, action availability and recent taps. The public frame retains
more detail than the encoder. Individual unit identities, motion and spell
zones are not fully represented. A worker rejection aborts collection
before optimization, including ambiguous hero receipts. Native command
validation, repeated training, checkpointing and comparisons with a random
policy remain open. The following sections describe the broader proposal.

## Background

The V4 evaluation uses all five original archives and reconstructed complete
historical candidate pools in the Codespace. The proposed architecture is a
hypothesis, not a conclusion that PPO is better. See [V4_EVALUATION.md](V4_EVALUATION.md).

## 1. Evidence and reusable components

V4 gives two useful negative results: an offline ranker can learn to prioritize
proposals on known training layouts without proving public strategic transfer; its
public strategy ranker has not beaten the fixed random control in mean stars. The
standalone neural model is unstable and lacks some observations available to the
rule-based controller. A small PPO continuation of imitation underperformed on
average in run03, but it does not test pure PPO from scratch. The 72 fully scored historical actual candidates contain zero triples;
run04 final top1 underperforms the exact uniform expectation in stars and
its two-plan final improvement is small and inconsistent by base. The
independent frozen final-checkpoint run (30 pools, 540 actual candidates)
finds one triple (0.185%), missed by learned top1, top2 and top5 public
search. The learned top1 achieves 1.467 stars against exact random 1.413,
but a training-only layout-independent preference achieves 1.700. Pairwise
model ranking accuracy is 52.1%; public hypothesis 63.2%. Thus V5
can reasonably test whether broader tactical decisions escape the joint
generator/controller ceiling, but V4 evidence cannot isolate that ceiling
to either component. No training architecture can be assumed to solve it.
This motivates an isolated experiment, not abandoning V4 or concluding the
controller is the bottleneck. A better observation space, fairer credit assignment, measurable
throughput and more diverse data are prerequisites.

Reuse after verification:

- The engine connection and setup translation, fixed army/card catalog, inventory
  bookkeeping, battle clock, command translation and cell validation from
  `attack/engine_live.py`, `training/check_env.py` and `training/lalo_env.py`.
- Public observation contracts (not privileged snapshots) from
  `attack/game_state.py` and schema whitelist in
  `training/teacher_observations.py`. The latter is a useful *schema reference*,
  not a source of examples for pure PPO.
- Factorized card/position conditioning and spatial encoder design from
  `training/policy.py`, optimizer and log-probability checks from
  `training/continuous_ppo.py`. Reinitialize weights; old observation tensor
  checkpoints are incompatible.
- Dataset family splitting, deterministic seeds, archive provenance checks,
  native reference tests, simulator benchmarking and V4 evaluation tooling.
- Public view visibility checks and tests from `observe_plans.py`, not
  `Controller.choose` or its macro parameters.

## 2. Components to modify: observation and environment boundary

The following observation-contract audit is based on current production code
c23c66c. Native engine probe confirms actor visuals are available and all 72
actual historical candidate traces report visible enemy evidence; this is not
a complete field-by-field capture equivalence test of the neural policy. `continuous_policy.View` explicitly constructs
`EngineStateProvider(..., visible_combat=False)`. By contrast,
`continuous_strategy.play` calls `observe_plans.reactive(..., visible_combat=True)`
which enables projectile capture, then uses a public provider and PublicView.
Thus they do not have the same observation space. Neither should consume a
privileged native tensor.

| Observable item | Neural V4 policy | Public strategic controller | V5 requirement |
|---|---|---|---|
| Enemy Clan Castle troops | No; public provider drops enemy actors when visible_combat=False | Visible actor evidence only; conditional on engine viewer fields | Include rendered, identified or unknown enemy actors; never hidden roster |
| Defending heroes | Same exclusion during combat | Visible enemies, with data type from rendered actor evidence; controller can identify hero types | Visible flags/identities and revealed actors; unknown confidence separately |
| Revealed Teslas | No reveal path | Beam-origin reveal, assigned local ID; retain after observed reveal | Observed reveal only; no proximity/HP-based pre-reveal |
| Friendly troops | 1/8-tile rounded positions; 20-step HP fraction; count and type hashed into 8 buckets | Rounded positions and HP fraction, per-actor representation | Preserve semantic types, spatial occupancy, health known/unknown; track movement |
| Remaining deployment inventory | Per-card normalized count from local orders and card mask | Same public inventory bookkeeping | Count and authoritative visible availability, detect missing deployment |
| Active spells | No native spell zones; recent own position marks are not typed spell durations | No public native spell-zone exposure, but own casts tracked in controller memory | Rendered or own-cast estimate with elapsed time/radius/uncertainty; no hidden effects |
| Hero abilities | Mask if remaining and friendly hero type observed alive; no explicit hero-specific HP scalar | Similar mask, explicit hero actors and per-hero conditions | Availability, deployed/alive/unknown, observed HP bar, ability use history |
| Recent actions | 12 actions, recent position heat channel; card identity largely discarded in encoding | Explicit per-card counts/last cast and control state | Encode typed previous actions, durations, own command acceptance, elapsed time |
| Buildings | Public buildings/walls, center HP pixel, 8 hash type buckets; levels omitted | Semantic layout, estimated profiles; public geometry and inferred settings | Semantic type, full footprint, visible HP, confidence/known flags; no hidden IDs or exact HP |
| Directional defenses | Frame whitelist and tensor do not encode orientations | Layout/profile based direction/path threat estimates if visible | Explicit directional vector and known flag from visible defense geometry; unknown if unavailable |
| Timing/progression | Tick/11250, stars/destruction, elapsed since most recent action | Current tick, controller attack-stage times | Same visible time/score, previous elapsed action time, remaining battle duration |
| Motion | Frame has vx/vy but encoder ignores them | Controller can derive motion from observations | Optional motion features from observed positions, never native target IDs |

The currently unused enemy density channel cannot compensate for excluded enemy
actors. Public provider only emits rendered enemy IDs if the capability supplies
them and Tesla beams if projectile evidence exists; it must fail closed if not
available. V5 should explicitly test actor visuals/projectile capability and
rendering/detection uncertainty. Existing public layout excludes traps, hidden
Tesla positions, unobserved Clan Castle contents, native exact health and target
IDs. Do not copy native masks into actor or critic. Native action rejection can
terminate an episode or supply a bounded consequence, but must not silently
replace the action with a privileged choice.

The older `LaloEnv._observe` uses exact HP, all actors, native state and a
seven-tile Tesla proximity heuristic. It is returned by reset/step even if V4
discards it. This is both a potential CPU cost and an exposure risk. Modify the
environment adapter to deliver only a public observation on the deployable path,
with an internal private scoring handle not reachable by policy functions.
Verify accepted placement using documented visible evidence/receipt; current
hero rejection suppression can hide failed commands. Preserve true simulator
finish/full horizon; do not terminate merely because a heuristic assumes troops
are gone. Keep engine ABI and game runtime untouched.

## 3. Replace or isolate components

Pure V5 is a new experiment namespace, not `continuous.py` with more PPO games.
Exclude teacher archives, imitation loss, demonstration scripts, predefined
strategies, macro/phase search, handoff controller, evolutionary suggestions and
privileged offline policy features from initialization, rollout actions, replay
and optimization. Do not import/reuse trained V4 neural weights. Reuse helper
mechanisms only where they are independent of tactical decisions. The policy
selects actions from observable state at each decision; the simulator handles
ordinary unit behavior. Sequential decisions are our architectural choice,
not an assertion about another developer's design.

Maintain separate experiment IDs: V4 frozen, evolutionary, V5 pure PPO,
hybrid. Hybrid may intentionally use teachers/macros or search, but that is
never mixed into pure V5 rollout provenance.

## 4. Observation space and tensor representation

Start with an explicit, versioned schema and test a tensor implementation
against two equivalent public frames from different hidden setups. All inputs,
including availability masks and critic values, must be identical until visible
evidence diverges. Train without pixel recognition at first but preserve the
same semantic boundary for future visual input.

Suggested representation (initial pilot; channel count finalized from the
fixed army/catalogue, not hashed arbitrary IDs):

- Spatial grid 50×50 even if action position is 25×25: full building footprints
  by semantic class, walls, visible HP fraction plus known flag, legal placement
  and border, friendly unit density/HP by semantic unit or class, visible enemy
  density/type/HP or unknown class, revealed Tesla channel, directional
  defense sine/cosine plus known flag, own spell placement/age and observed
  effect masks. Encoding uses tile centers and consistent transforms. Do not
  insert actual defense DPS, native targeting or hidden exact levels.
- Global vector: elapsed/remaining time, visible stars and destruction,
  remaining normalized and raw inventory, each hero's observed deployment,
  health, available ability and action validity, last action type, elapsed
  interval and observation age. Use explicit unknown sentinel/known masks, not
  a false numerical zero.
- Optional bounded sequence of recent public observations/actions plus one
  recurrent summary (GRU) if single-frame Markov approximations fail. Hidden
  game state is partially observable, so this is not guaranteed sufficient.
  Compare feed-forward and recurrent models under equal rollout budgets.
  Store initial hidden state at rollout boundary; reset at episode start,
  never use future frames.

Spatial encoder with shared trunk, positional channels, residual convolutions,
global pooling and conditioned spatial logits; keep skip connections for local
positions. Use typed embeddings rather than eight hash buckets if computationally
practical. Critic uses the identical public input, with no privileged training
critic in the pure baseline. Validate feature/view rotation, masking, visibility
leakage and unknown handling before training. Freeze the schema and hash in each
experiment manifest.

## 5. Factorized action space

Proposed conditional policy:

1. Action type: deploy, cast, use ability, wait.
2. Select eligible troop/squad/siege/hero when deploy; spell when cast; hero
   ability when use ability.
3. Deploy/cast position, conditioned on selected card and current visible mask.
4. Deployment quantity, conditioned on selected card, available count, position
   and remaining time, for stackable troop/squad only. Heroes, siege and abilities
   quantity one; initially spells quantity one.
5. For wait only, sample allowed duration. Variable durations are choices, not
   named strategic phases.

No irrelevant head is sampled, no probability assigned to dummy values, no
arbitrary ordering of simultaneous commands. A grouped deployment is a series
of individual permitted operations at the chosen position (or documented
within-cell pattern only if that feature is part of action schema), accounting
for the exact per-placement execution ticks. The environment steps and observes
between commands internally; if a battle ends, stop the group and record actual
count/ticks. Do not grant zero-time extra units or ignore collision/rejection.
Initial allowed group sizes {1,2,3,4}, clipped by inventory and legal timing;
the exact set must be verified against game input constraints. The V4 squad
representation already represents multiple units: quantify units per card and
never accidentally multiply both squad and quantity semantics.

Candidate wait choices start with the existing 16/64 ticks plus a small
predeclared ladder such as 32, 128 and 256 ticks (0.512, 2.048 and 4.096 seconds);
clip or mask at remaining battle duration. Longer waits reduce decision density
but can miss events; compare rather than assume they improve learning. No
manual Lalo opening, reserve schedule, hero-spell rule or reward tied to those
choices.

### Spatial resolutions

The current 50×50 action grid has 2,500 cells, engine center is index+0.5;
25×25 has 625 bins (fourfold fewer logits). It does not necessarily reduce
engine computations or improve optimality. A two-tile bin mapped to a fixed
one-tile center introduces asymmetric errors; no single center among four fine
cells represents all legal cells.

| Alternative | Benefit | Risk |
|---|---|---|
| 50×50 | Preserves current legal cells and positioning | 2,500 choices per spatial action |
| 25×25 | Smaller categorical output, possibly simpler exploration | Narrow placement corridors, spell coverage and funnel precision may be lost |
| Hierarchical 25×25 then masked 2×2 subcell | Retains fine coverage, conditional exploration | More log-probability heads, may bias exploration toward bins |
| Mixed resolution (e.g. coarse troop, fine spell) | Reduce common decision cost, preserve precise spell placement | Troop edge and hero placement can also need fine precision |

For coarse-only action, compute each bin's legal fine cells from the public
mask; choose a deterministic representative *without tactical knowledge*, e.g.
closest to bin center with consistent tie-break, not by simulator outcome.
A bin is legal if at least one fine cell is legal. Verify rotation behavior and
report representative error: compare fraction of legal fine cells representable,
legal-bin coverage, distance to intended position, boundary cases and exact
spell/deployment differences on training layouts before PPO. Set action-space
ablation as an initial experiment with matched decisions, ticks, battles and
engine costs. A coarse-to-fine head is the preferred precision-preserving
candidate, not accepted until measured.

Archive-only geometric diagnostic: 39 public training lessons (13 layouts)
from the final run04 checkpoint, no new battles. Map each 2×2 bin to the
smallest legal fine cell (deterministic tie-break; all fine centers in a
bin are equally distant from its center). Public deployment masks have
384–568 legal fine cells per layout but only 96–142 coarse legal bins;
the exact representable fine fraction is 25.0–27.9%. Of 1,248 recorded
legal deployment actions (troops, squad, siege, heroes), only 451
(36.1%) map to the identical fine cell. Mean shift 0.705 tiles, max 1.414.
For 543 spell actions, 107 (19.7%) are identical under the same bin rule,
mean shift 0.907 tiles, max 1.414. All original spatial actions were
legal in these public masks. Full spell grid has 2,500 cells, coarse
625. These measures are **not** attack score differences, and the
deterministic representative is only one possible mapping. They
contradict treating 25×25 as lossless; they do not prove that the loss
prevents three-star attacks. Hierarchical coarse-to-fine retains all legal
fine cells; pilot it against the reduced grid and the existing 50×50.
The archived demonstrations are used only for evaluation of geometry,
never in pure PPO training.

## 6. Action masking and conditional distributions

Let A be action type, C selected card/ability, P position, Q quantity, W wait.
Joint log-probability for deploy is
`log p(A|s)+log p(C|s,A)+log p(P|s,A,C)+log p(Q|s,A,C,P)`;
for casts use three relevant terms; for abilities two; for waiting two.
Mask before softmax using *observable* legal inventory and placement rules.
No hidden native state in masks. Stabilize logits and assert at least one
legal option for each sampled upstream branch; if no legal deploy/cast/ability,
mask it at the type stage. Waiting remains legal while battle is running.
Handle tiny probabilities and all-masked branches without NaNs.

Store exact action, conditional masks, old joint log-probability, active-head
flags, reward, elapsed ticks, termination type and next observation. Recompute
the same conditional log-probability from retained public masks during update.
Joint entropy is action-distribution entropy (conditional terms weighted on
the actual action distribution), not simply card entropy. Test on enumerated
small distributions for normalization, masked zero probability, gradient
behavior, teacher-free initialization, reproducible sampling and correct
PPO ratio. Avoid gradients from unused parameters.

## 7. Reward and credit assignment

Do not change existing V4 rewards or objectives. In V4, step reward is
`0.5*delta_stars + delta_destruction/100`; more stars generally correspond to
better individual game reward, but mean reward can improve while mean stars
fall. Also current PPO uses fixed decision-step GAE, not elapsed-time-aware
discounts. It penalizes public-invalid actions and can remove all accumulated
reward on invalidity; that may bias exploration.

V5 pilot candidates: a star-progress reward plus a smaller destruction-progress
reward; terminal three-star bonus only as a **separate** ablation, since it
could encourage risky low-star alternatives. E.g. un-discounted objective
`R = stars + alpha*destruction/100`, alpha in {0.05, 0.1, 0.25} (predeclared
candidates, not chosen defaults). This orders any individual outcome by stars
for alpha less than 1, but not every expected-policy comparison near ties.
If strict population-level lexicographic optimization is required, use staged
selection by mean stars with destruction tiebreaker; report both, never select
solely on proxy reward. Dense delta stars/destruction avoid reward from a
repeated score state. Optional speed bonus only on successful terminal result
and small relative to star/destruction objective; compare separately, not
reward early failure. No tactical shaping (no hero coordination, target
preferences, demonstration similarity).

Because actions have unequal durations, use a semi-Markov time base. E.g.
`gamma_i = gamma_per_second ** (elapsed_ticks * 0.016)`,
`lambda_i = lambda_per_second ** (elapsed_ticks * 0.016)`.
Temporal residual `delta_i = r_i + gamma_i * V(next)*(1-terminated) - V(s_i)`;
backward advantage `A_i = delta_i + gamma_i*lambda_i*(1-terminated)*A_next`.
Distinguish true episode finish from rollout truncation (bootstrap the latter).
Prefer time-consistent reward accumulation over a grouped action: accumulate
substep rewards at their actual elapsed time or clearly define boundary reward.
Compare near-undiscounted star objective vs time discount; even discount can
change the value of slow versus fast victories. Log actual undiscounted game
metrics independent of training return.

Prevent exploitation: wait consumes simulation time; throttle impossible
zero-time loops; no artificial early quit action; only engine-confirmed battle
end; no reward for repeatedly reading score; actions that cannot be executed
are logged and penalized under a predeclared rule, with no hidden corrective
action; count invalid games separately and as zero in the primary reported
score. Replay tests cover no-op waiting, all troops exhausted, grouped
placement near horizon, truncated episodes, repeated terminal frames, missing
heroes and failed actions. Reward and discount configuration must be hashed
and not tuned on final test.

## 8. PPO architecture

Initialize actor and value head from seeded random weights, no archive input.
Shared encoder plus separate value head or clearly isolated optimizer heads.
Both see only current public state/history. Collect synchronous on-policy
rollouts from variable-duration decision streams; fixed policy version across
one collection wave. Compute time-aware GAE, normalize advantages, use clipped
joint ratio objective, value loss, conditional entropy, minibatch multiple
epochs and KL guard. Keep cumulative actor/critic optimizer state and learning
rate schedules in checkpoint. The V4 optimizer is recreated per stage; avoid
unintentional optimizer resets in V5. Do not carry trajectories across policy
versions without explicit documented correction; pure PPO pilot stays on
policy.

Predeclare hyperparameter grid small enough to measure multiple seeds: network
width, learning rate, entropy coefficient, rollout length, epochs, discount
and action resolution. Pilot metrics include complete battles, valid battle
rate, stars/damage/triples, entropy and action usage by head, KL, clipping rate,
value error, explained variance, wait/group statistics, simulation ticks,
policy inference and update time. Reward increases alone are insufficient.
Checkpoint by development stars then damage; also save fixed battle-count
checkpoints to avoid best-checkpoint bias. Establish random **legal action**
baseline (with same action interface and no tactics) before interpreting
learning. Keep all failed trials.

## 9. Parallel simulation and rollout collection

Native engine is CPU-bound/IPC-bound until measured; GPU accelerates tensor
inference and optimization, not the native simulator itself. Worker processes
or supported native engine workers each own an isolated battle/session. Load
static base geometry once per setup; verify reset parity. Use a central
batched inference server if several workers request decisions; group observations
by shape, mask and policy version. Schedule 1/2/4 workers only within quota;
limit torch intra-op threads per process to avoid oversubscription. Measure
worker CPU/RSS and IPC, native wall time, queue delay, batch utilization,
inference/update time and idle fraction. CPU-only baseline before GPU.

Start synchronous rollout collection so data is on-policy and reproducible.
Asynchronous collection may reduce idle time but allows stale actor weights:
tag policy versions, enforce strict synchronization or explicit bounded-staleness
protocol before adoption. Do not replace reactive rollouts with fixed batch replay.
A full scripted replay benchmark can improve fixed-script experiments only if
stars, destruction, final ticks and command receipts match. Profile overhead
from duplicate legacy observations, per-step JSON, static rebuilding, SQLite
logging and tensor conversion. Do not optimize the external engine in this
assignment.

## 10. Curriculum learning options

No human attacks or tactical curriculum in pure PPO. Option A: train on all
available training layouts immediately. Option B: progress from more permissive
simulation conditions or simpler layouts chosen by *structural* and
predeclared criteria, not successful teacher moves. A curriculum changing
defense levels, troop counts or composition changes the environment and must be
an explicitly separate experiment; initial fixed Lalo army remains unchanged.
Option C: sample training layouts uniformly versus a performance-balanced
schedule using only prior training outcomes. Never choose curriculum by
validation results. Rotations/reflections are augmentations of the same family,
not new layouts. Report learning budget by full-strength battles as well as
total simulations.

Prefer fixed real objective and uniform layout sampling as pure baseline;
curriculum only if random initialization demonstrates inadequate exploration.
More diverse structured bases may help, but independence/family grouping
matters more than nominal augmentation count.

## 11. Evaluation methodology

Freeze independent dataset manifest, engine/project revisions, observation/action
schemas, reward, seeds and hardware constraints. Base04–16 training,
Base17–19 development, Base20–21 reserved for final evaluation and unused in
current work. With more layouts, split by canonical family, not individual
orientation, and create additional development and final-test sets before
experiments. Hold final test inaccessible during tuning. Compare original
layout counts and separate seed variation. Three current development layouts
are inadequate to estimate transfer.

Compare four methods: frozen V4 ranker/controller, evolutionary search, pure
PPO from scratch, hybrid. Report training cost (complete battles, native ticks,
actual starts, CPU/GPU hours) and inference-time cost independently. Standalone
models receive no inference-time simulation; compare search variants with equal
public-hypothesis logical and physical budgets, no hidden validation access.
Evolution can optimize on training scores but cannot search hidden actual
validation outcomes for deployment. Use identical public observations or
explicitly label differences as separate ablations. Pre-register multiple
training seeds, 10+ development seeds where practical, frozen checkpoint
milestones and paired evaluation. Primary means stars; secondary destruction;
then triples/invalid rates, worst-case layout, uncertainty clustered by
original layouts, compute. Publish negative runs and no retrospective best-only
cherry picking.

The current V4 finding does not decide the optimal V5 action grid or reward,
and the other developer's reported battle count is not evidence that their
architecture is identical or that their compute scales to ours.

## 12. Estimated computational requirements

Measured V4 native reactive full-battle workload (not pure PPO): on a
two-core, 8 GiB Codespace, the unprofiled smoke diagnostic performs
14 new outcomes in 19.331 s of play (0.724/s), or 25.507 s total
(0.549/s including startup, environment setup and serialization). The
profiled run04 performs 52 new outcomes in 103.33 s play (0.503/s); the
profiler and evaluation-only repeated full JSON serialization depress
its total rate (0.310/s). These include the rule-based controller, public
projection and engine interaction; no PPO network inference or update
was timed. Linear rank inference is negligible for V4. The engine
short-probe runs roughly 373–466 simulated seconds per real second under
sparse actions, but that is not complete reactive battle throughput.
Fixed-script batch replay is ~2× faster on four programs at matched
endpoints, not interchangeable with sequential adaptive rollouts.
Two workers gave only ~9.6% batch improvement in that workload.
The longer unprofiled frozen run (1,080 complete public/actual outcomes)
gives the more representative full-diagnostic reference: 0.652 outcomes/s
including reporting, 0.675/s play only, 27.60 minutes overall. This is
single-worker and full-horizon strategic execution, not neural PPO.
Profiled training-only V4 encoder + neural argmax inference takes
0.181 s across 64 frames (~2.83 ms/decision, encoding alone 0.81 ms);
eight imitation updates with batch32 take 3.434 s. This model and
optimizer differ from a V5 actor/critic; use these only as CPU
reference costs. At 200 decisions/battle, a non-overlapping 2.83 ms
inference path would add ~0.57 s per battle while a pure PPO collector may
differ substantially; measure batched inference and optimization before
estimating their actual overhead.

Use the measured reactive rates as **reference scenarios**, not measured
V5 forecasts. The pure PPO collector may require substantially more (or
fewer) decisions/engine messages per battle, different inference and
observation costs, and nontrivial optimization. Formula:
`T = N/q_rollout + U*t_update + initialization/checkpoint/validation`,
where q_rollout includes complete engine interaction and policy decisions,
and U is number of updates. If q measures native only, add projection,
inference and communication or account for overlapping execution explicitly.

| Full battles | 0.675/s (V4 frozen play reference) | 0.652/s (V4 frozen diagnostic total) | 0.25/s (slower hypothetical PPO) | 2/s (unverified improved rollout) |
|---:|---:|---:|---:|---:|
| 10,000 | 4.12 h | 4.26 h | 11.11 h | 1.39 h |
| 50,000 | 20.58 h | 21.30 h | 55.56 h | 6.94 h |
| 100,000 | 41.15 h | 42.60 h | 111.11 h | 13.89 h |
| 250,000 | 102.88 h | 106.51 h | 277.78 h | 34.72 h |
| 500,000 | 205.76 h | 213.02 h | 555.56 h | 69.44 h |

At 500k battles the measured full V4 play reference alone is about 8.6
continuous days; a pure PPO learner adds rollout-network and optimization
costs. The 2/s scenario is a target requiring measured multi-worker or
serial improvements, not a claim about this Codespace. Measure the PPO
collector on the intended hardware before selecting rollout budgets.
Without a field-by-field observation audit and a pilot measuring decisions
per battle, do not infer architecture feasibility solely from another
developer's number of battles.

Add optimization and evaluation costs; wait/group choices change decision
count and engine ticks. Measure average and tail decisions/battle and memory
per rollout (at 23×50×50 float32 even one raw spatial tensor is 230 kB; 200
decisions would be ~46 MB per battle if fully materialized, before masks and
metadata). Store compact sparse/static/delta observation representations
with verified on-demand encoding or memory-mapped tensors. Predeclare max
in-flight transitions and checkpoint retention. A GPU is worthwhile only
when profiling shows inference/update time or queueing is material.

## 13. Milestones and acceptance criteria

1. **Finish V4 evaluation.** Original archives, exact config/revisions,
   historical controls, complete verified pools, frozen multi-seed report;
   no held-out attacks.
2. **Profile and optimize throughput** in a separate implementation task.
   Instrument stage wall/CPU/RSS/counts, compare workers and replay parity,
   verify commands/visibility. Adopt only improvements proven equivalent
   for intended workloads.
3. **Dataset importer/manifest** in a separate task: receive real samples,
   strict schema and coordinate mapping, validate object counts/settings,
   family deduplication, immutable split and setup fingerprints.
4. **Build V5 public environment** only after approval. Acceptance:
   identical public observations pre-reveal across hidden-state differences,
   visible enemies/reveals supported or explicitly unavailable, legal
   conditional masks normalized, accurate group timing, no illegal hidden
   inputs, correct terminal/truncation and time-aware GAE. No teacher,
   macro, strategic, evolutionary inputs.
5. **Controlled pilot**: random legal baseline, small fixed set of alternative
   grids/reward schedules, several random initialization seeds and a
   bounded battle budget fixed before starting. Confirm learning on training
   and development, primary stars not only destruction. Check CPU/queue/RSS,
   invalidity and extreme wait behavior. Stop or revisit representation if
   no progress over random; don't assume more battles will fix a broken
   distribution.
6. **Scale** only after reproducible improvement, resource budget and
   dataset independence verified. Compare pure PPO with V4, evolutionary
   and hybrid with equal budget protocols. Full robustness optimization
   and real-time visual integration follow, not before successful attacks.

**Decision:** retain V4 as a frozen benchmark and investigate pure PPO as an
independent research direction. Better neural observation and reliable action
semantics are demonstrably necessary improvements over current V4 inputs.
Whether pure PPO discovers better strategies, whether a 25×25 action grid
helps, and what sample budget is sufficient are empirical questions.
