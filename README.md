# COC-AI

COC-AI trains a model to select attack plans for Town Hall 19 bases in Clash of Clans. It currently focuses on Lalo attacks, which use Lava Hounds and Balloons.

The goal is to plan and adjust attacks using only information visible on screen. Training and evaluation currently run offline in the Clash Battle Engine. The layout editor can read base screenshots before an attack. Reading the screen and controlling an attack during a live battle are still open tasks.

## V5 experiment

[V5](docs/V5_DESIGN.md) tests a policy that chooses its own deployments,
abilities and waits. The current smoke test runs a single trajectory and
a PPO update from random weights. It has no demonstration or search inputs.
No V5 performance comparison is available yet.

## How V4 works

The [planner](training/continuous_strategy.py) generates attack plans with different entry points, initial targets and intended Balloon routes. The model learns from previous attacks to rank these plans based on the visible base layout.

During validation, the model ranks 18 plans by default. One evaluation runs its top choice directly. Another simulates the two highest-ranked plans and picks the one with the better simulated result.

A [rule-based controller](training/observe_plans.py) executes the selected plan and reacts to events during the battle. It receives a simplified view of the battle from the engine. Hidden traps and unrevealed Teslas are excluded from that view.

## Validation results

V4 uses [18 base layouts](training/multi_data.py). Base04–Base16 are used for training, Base17–Base19 for validation and Base20–Base21 are reserved for the final test.

The table shows averages over the first 20 rounds of `run04`. Both methods used the same controller and simulated two plans per attack. The only difference was how they chose those two plans.

| Plan selection | Average destruction | Average stars |
| --- | ---: | ---: |
| Top two plans ranked by V4 | 68.48% | 1.52 |
| Two plans chosen at random | 64.33% | 1.67 |

V4 averaged 4.15 percentage points more destruction and 0.15 fewer stars. Stars take priority over destruction in the game. All 20 rounds used the same three validation bases and the same randomly chosen plans, so the random control is one repeated draw. These results do not establish an advantage on new layouts. See the [known limitations](docs/ARCHITECTURE.md#known-limitations).

Since `run04`, the planner has been updated to pair each of its six objectives with both attack styles. The evaluation now also tests a single random plan and a random pair drawn from two different types of plans. The results above predate these changes.

[Issue #1](https://github.com/187Anton/coc-ai/issues/1) tracks the next comparison on ten new Town Hall 19 bases.

## Adding a base

Run these commands from the repository root to check the current dataset and open the [layout editor](editor/README.md). Both commands work without the battle engine.

```sh
python3 training/multi_data.py
python3 editor/server.py --open
```

An OpenLayout link contains a layout ID. The editor can import exact positions if a matching layout is already available locally. Image recognition requires local templates in `drafts/vorlagen.js`, which are not included in this repository.

[Layout Bridge for iPad](iPad/README.md) packages the link and screenshots for transfer to a Mac. The [base import guide](docs/ADDING-A-BASE.md) covers the checks to make before exporting a layout.

## Running V4 in a Codespace

Training requires the private Squads fork of the Clash Battle Engine. Follow the [engine setup guide](docs/SETUP.md), then run `bash training/setup.sh` once to create the Python environment.

Use a new output directory for each run.

```sh
.venv/bin/python training/continuous.py --minutes 120 --seed 2405 \
  --budget 4 --strategy-budget 4 --search-budget 2 \
  --out results/training/continuous/run05
```

The output directory contains per-round results in `report.json` and an overview in `summary.json`. To continue a run with `--resume`, use the same code revision, engine and settings. See the [training guide](docs/TRAINING.md) for all options and for switching to a new version.

## Tests

The unit tests use synthetic battles and do not start the engine. They need the prepared engine fork and the training environment.

```sh
.venv/bin/python -B -m unittest discover -s tests
```

The [editor guide](editor/README.md#development) lists the editor tests.

## Repository layout

- [attack/](attack/) contains base loading, the engine connection and tactical estimates.
- [training/](training/) contains the V4 training loop and the modules it uses.
- [experiments/](experiments/) contains completed studies. Their results are summarized in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
- [archive/](archive/) contains early scripts and selected results.
- [data/](data/) contains base layouts and recorded attack plans.
- [editor/](editor/) and [iPad/](iPad/) contain the tools for capturing layouts.
- [tests/](tests/) contains the automated tests.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the data flow and the known limitations. The [roadmap](docs/ROADMAP.md) lists the open tasks. [docs/SIMULATION_PERFORMANCE.md](docs/SIMULATION_PERFORMANCE.md) records simulation throughput measurements and the benchmark tool.
