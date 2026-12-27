# Continuous training

`training/continuous.py` is the entry point of the current training system (V4). It needs the private engine fork and the Python environment described in [SETUP.md](SETUP.md).

## What one round does

1. **Offline search.** For each training base, the loop builds a pool of new plans, changed plans and changed command sequences. A learned ranker and a random control each choose the same number of candidates from this pool. The chosen candidates are simulated with full engine information.
2. **Strategy training.** The planner proposes complete plans for the visible layout. The rule-based controller executes them using public observations. The strategy ranker learns only from these results. Half of the trials are chosen independently of the model.
3. **Imitation.** The network learns from verified attacks on the training bases. It sees only the public observation stored with each command.
4. **PPO (optional).** `--ppo-games` adds on-policy training games for the network. It is off by default because it lowered the validation results in V3.
5. **Validation.** Base17 to Base19 are evaluated without using the results for training.

Base20 and Base21 are never attacked. Their files are read only by the dataset check.

## Validation results

| Entry | Plans | Simulated on the public hypothesis |
| --- | --- | --- |
| `strategy_standalone` | Top plan of the ranker | No |
| `strategy_random_standalone` | One random plan | No |
| `strategy_search` | Top plans of the ranker | `--search-budget` plans |
| `strategy_search_control` | Random plans | `--search-budget` plans |
| `strategy_mixed_control` | Random plans from different types | `--search-budget` plans |

All entries use the same controller and are scored once on the actual base. The network results `standalone` and `imitation_only` and the privileged offline reference are reported separately.

The plan pool and both random controls use a fixed seed per base. They return the same plans in every round, so more rounds do not provide more independent control samples. See [ARCHITECTURE.md](ARCHITECTURE.md#known-limitations).

## Commands

```sh
.venv/bin/python training/continuous.py --minutes 120 --seed 2405 \
  --budget 4 --strategy-budget 4 --search-budget 2 \
  --out results/training/continuous/run05
```

| Option | Meaning |
| --- | --- |
| `--minutes` | Time limit, checked between simulations and training stages |
| `--budget` | Offline candidates per ranker and training base |
| `--strategy-budget` | Public strategy trials per training base, 0 disables the stage |
| `--search-budget` | Plans simulated on the public hypothesis per validation base |
| `--pool` | Number of proposals to choose from |
| `--offline-budget` | Privileged reference simulations per validation base, first round only |
| `--teachers` | Maximum distinct teacher attacks per training base |
| `--patience` | Stop after this many rounds without a new record |

## Checks before a run

Every start, `--resume` and `--from-run` first checks the dataset and the archives involved. If a check fails, the program stops with a message and does not create or change any file in the output directory.

- All assigned bases exist, are valid and belong to one group. No layout or known variant appears in two groups. This is the same check as `python3 training/multi_data.py`, see [ADDING-A-BASE.md](ADDING-A-BASE.md#4-resolve-related-layouts).
- `--resume` requires the same settings, revisions and base files as the first start.
- `--from-run` requires the same engine revision, base split and training bases, and at least one completed round. The archive must not contain training results from other groups.
- Search manifests in `--history` that are marked as training must only name training bases.
- After the engine has started, the battle setup of each archived training base must be unchanged.

Archives from earlier versions contain no dataset fingerprint. For these, the object positions in the stored battle setups are compared with the current base files.

## Output

| File | Content |
| --- | --- |
| `experience.sqlite` | Candidates, results, observations, validation and round reports |
| `summary.json` | Overview and recent rounds |
| `report.json` | Details for each completed round |
| `best_strategy.json` | Best validated strategy weights |
| `policy_best.pt`, `best_policy.json` | Best validated network |
| `progress.json` | Counts written when the run ends |

## Continuing a run

Add `--resume` to the original command. `--minutes` may change. All other settings, the engine revision and the project revision must be identical.

Every commit in this repository changes the project revision, including commits that only touch documentation. To continue a run started on an older commit, check out that commit in the Codespace first. The check compares commits only. It does not detect uncommitted changes. Do not switch or edit the working copy while a run is active.

To use the results of an older run with new code, start a new run that inherits its training archive and best network:

```sh
.venv/bin/python training/continuous.py --minutes 120 --seed 2406 \
  --budget 4 --strategy-budget 4 --search-budget 2 \
  --from-run results/training/continuous/run05 \
  --out results/training/continuous/run06
```

The old run stays unchanged. The engine revision, base split and setup must match. Validation results are not inherited as training data.

## Verify a new version

The unit tests replace the engine with synthetic battles. Before training with changed code, run the following checks in the Codespace. Wait for active runs to finish first, because the checks share the processors with them. A separate checkout keeps the code of earlier runs unchanged.

```sh
cd /workspaces/coc-ai
git fetch origin
git worktree add /workspaces/coc-ai-check origin/BRANCH
cd /workspaces/coc-ai-check
export PY=/workspaces/coc-ai/.venv/bin/python

$PY training/multi_data.py
$PY -B -m unittest discover -s tests
$PY -B tests/native_check.py \
  --archive /workspaces/coc-ai/results/training/continuous/run04/experience.sqlite
```

`native_check.py` tests deployment coordinates, a blocked cell, the recorded attack and stored attacks from an earlier run. It opens the archive read-only, uses training bases only, and ends with exit code 1 if a check fails. A stored attack can only match if the engine revision is the one used for that run.

Then complete at least one short round and resume it. The budgets are too small for a meaningful training result.

```sh
smoke() {
  $PY training/continuous.py --seed 2499 --budget 1 --pool 6 --strategy-budget 2 \
    --search-budget 1 --offline-budget 2 --policy-steps 8 \
    --out results/training/continuous/smoke01 "$@"
}
smoke --minutes 20
cat results/training/continuous/smoke01/progress.json
smoke --minutes 10 --resume
cat results/training/continuous/smoke01/progress.json
```

`completed_rounds` must be at least 1 after the first command and must not decrease after the second. If the first command ends before a round is complete, repeat the second one. Remove the checkout with `git worktree remove` after copying any results you want to keep.
