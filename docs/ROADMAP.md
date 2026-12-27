# Roadmap

Open tasks from the review of the repository cleanup, in order of priority. They can change experimental results, so they were kept out of the cleanup. Background is in the [known limitations](ARCHITECTURE.md#known-limitations).

| Priority | Task |
| --- | --- |
| 1 | [Reliable hero deployment verification](#1-reliable-hero-deployment-verification) |
| 1 | [Consistent coordinates in the tactical controller](#2-consistent-coordinates-in-the-tactical-controller) |
| 1 | [Reproducible training environment](#3-reproducible-training-environment) |
| 1 | [Versioned generators and evaluation protocol](#4-versioned-generators-and-evaluation-protocol) |
| 2 | [V4 evaluation with several predefined seeds](#5-v4-evaluation-with-several-predefined-seeds) |
| 2 | [Revalidation of imported models](#6-revalidation-of-imported-models) |
| 2 | [Actual engine cost and cache accounting](#7-actual-engine-cost-and-cache-accounting) |
| 2 | [Effective command sequence diversity](#8-effective-command-sequence-diversity) |
| 3 | [Evaluation of frozen checkpoints on unseen layouts](#9-evaluation-of-frozen-checkpoints-on-unseen-layouts) |
| 3 | [PPO reward alignment](#10-ppo-reward-alignment) |

Priority 1 affects whether results can be trusted and compared. Priority 2 is needed for conclusions about V4. Priority 3 depends on the earlier tasks.

## Priority 1

### 1. Reliable hero deployment verification

**Problem.** The engine reports a hero as rejected if the hero is not on the exact cell in the next tick. This also happens after successful deployments, so `LaloEnv` ignores rejected heroes. A hero that is actually missing is not noticed.

**Expected outcome.** Every hero command is recorded as deployed or missing.

**Acceptance criteria**

- In at least 100 native attacks, the recorded status of every hero command matches the presence of the hero among the player's units.
- A test with a hero on a blocked cell is recorded as missing.
- Attacks with a missing hero are marked invalid and are not used as teachers.

### 2. Consistent coordinates in the tactical controller

**Problem.** Building centers and unit positions are map coordinates. Deployment cells are indices, and the unit is placed 0.5 tiles further on each axis. `lalo_tactics.py` and `BaseMap.nearest_cell` compare both directly. Distances and edge choices are therefore off by up to 0.71 tiles and are not symmetric when a base is rotated. The cleanup corrected target cells in the search modules, but not these comparisons.

**Expected outcome.** Distances in the controller use one coordinate system, and rotated bases lead to rotated decisions.

**Acceptance criteria**

- For all 13 training bases, the edge cell chosen for each building is the deployable cell with the smallest distance between cell center and building center.
- With ties resolved consistently, the choices for all eight orientations are the rotated choices of the original.
- The old and new controller are compared on the training bases with the same seeds and budgets. Stars and destruction are reported before the change becomes the default.

### 3. Reproducible training environment

**Problem.** `training/setup.sh` installs the current NumPy and PyTorch versions. The run configuration contains commit hashes but neither package versions nor uncommitted changes.

**Expected outcome.** A run can be repeated later with the same software.

**Acceptance criteria**

- Two new environments created on different days contain identical package versions.
- Each run stores the versions of Python, NumPy, PyTorch and the engine, and whether the working copies had uncommitted changes.
- Two runs with the same configuration and a fixed number of rounds produce the same plans, scores and network weights.
- Resuming with different versions is refused or recorded in the report.

### 4. Versioned generators and evaluation protocol

**Problem.** Changes to plan generators, mutations or scoring are only visible through the commit hash. Results from different versions can be combined by mistake, for example `run04` and later runs, or runs with and without the full battle horizon.

**Expected outcome.** Every result names the generator and evaluation version it was created with.

**Acceptance criteria**

- Each stored candidate contains a generator version and each evaluation a protocol version.
- A test fails if the output for a fixed seed changes while the version stays the same.
- Reports do not average results from different protocol versions.
- Existing archives remain readable and are labeled as unversioned.

## Priority 2

### 5. V4 evaluation with several predefined seeds

**Problem.** The plan pool and the random controls are fixed for each validation base. Twenty rounds repeat one random choice on three bases, so the comparison with random selection has no usable estimate of uncertainty.

**Expected outcome.** The comparison states how large the difference between V4 and random selection is and how certain it is.

**Acceptance criteria**

- Seeds, bases, budgets and the primary metric are written down before the evaluation starts.
- At least five training seeds and ten control seeds per base are used, with equal budgets for all methods.
- Stars are reported first, then destruction, as paired differences per base with a 95% confidence interval.
- All planned runs are reported, including failed ones.

### 6. Revalidation of imported models

**Problem.** `--from-run` imports a network with its stored validation scores. These scores can stay the best result of the new run although they were measured with other code.

**Expected outcome.** Imported and new models are compared under the same conditions.

**Acceptance criteria**

- An imported network is evaluated with the current code before the first training round.
- `best_policy.json` contains only scores measured by the current run and keeps the imported scores separately.
- A test shows that an imported model with outdated high scores does not win without a new evaluation.

### 7. Actual engine cost and cache accounting

**Problem.** The rankers have equal logical budgets, but shared candidates are simulated once and stored results are reused. Reports do not show the full engine cost of each method, including repeated prefixes and simulations on the public hypothesis.

**Expected outcome.** Results can be compared by engine cost as well as by number of candidates.

**Acceptance criteria**

- Each round reports, per method, requested candidates, engine battles started, simulated ticks, engine time and reused results.
- The sum over all methods, with shared battles listed once, equals the number of battles counted at the engine connection.
- A resumed round does not count battles twice.

### 8. Effective command sequence diversity

**Problem.** Different candidate IDs can lead to the same commands, or to commands that differ by a fraction of a second or one tile. The number of candidates or triples therefore overstates the variety of attacks.

**Expected outcome.** Reports show how many meaningfully different attacks were tested and found.

**Acceptance criteria**

- Exact duplicates are counted by the executed commands and their times, not by candidate ID.
- Near duplicates are grouped by fixed, documented tolerances for time and position.
- Each round reports candidates, exact distinct sequences and groups, per base and per generator.
- Triples are reported as total, distinct sequences and distinct original attacks.

## Priority 3

### 9. Evaluation of frozen checkpoints on unseen layouts

**Problem.** Checkpoints and the stopping point are selected on Base17 to Base19, so these scores are optimistic. No V4 checkpoint has been evaluated on unused layouts. [Issue #1](https://github.com/187Anton/coc-ai/issues/1) covers additional bases.

**Expected outcome.** One independent result for a checkpoint chosen in advance.

**Acceptance criteria**

- Checkpoint hash, code revision, engine revision, seeds and budgets are recorded before the first attack.
- At least ten new layouts pass the dataset check, including the search for related layouts.
- Every method is run once per planned seed. No parameter changes after the first result.
- Base20 and Base21 are used only in one final evaluation.

### 10. PPO reward alignment

**Problem.** Validation compares mean stars first. PPO maximizes the mean of 0.5 per star plus 0.01 per percent of destruction. Within one attack, more stars always give a higher reward, but the mean can rise through destruction while stars fall. In V3, stars fell from 0.65 to 0.49 with PPO.

**Expected outcome.** An improvement of the training objective is also an improvement of the validation metric, or the difference is measured and accepted.

**Acceptance criteria**

- On stored attacks, the report states how often reward and validation metric rank two policies differently.
- Any new reward is compared with the current one using the protocol from task 5.
- PPO stays off by default unless mean stars do not decrease and the 95% interval of the paired difference excludes a loss.
