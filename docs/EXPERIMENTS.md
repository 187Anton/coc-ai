# Completed experiments

This document summarizes the studies that led to the current training system. The active system is described in [TRAINING.md](TRAINING.md).

The original German notes contain the full reasoning and per-run details. They were removed from the working tree and remain in Git at commit `bf791a7`:

```sh
git show bf791a7:docs/LOOKAHEAD.md
git show bf791a7:docs/PLANNER_VNEXT.md
git show bf791a7:training/MULTI2.md
git show bf791a7:training/MULTI3.md
```

## Reading the results

- Scores are written as stars / destruction. Stars take priority.
- "Privileged" experiments use hidden simulator state such as traps, unrevealed Teslas or exact hit points. They produce training data and diagnoses. They do not measure how well the planner works with visible information.
- Unless stated otherwise, runs use training bases only. Base20 and Base21 have not been used.
- Verified triples are saved command sequences that reached three stars again when replayed. Many of them are small variants of the same attack, so their number is not a number of independent strategies.
- Run outputs are not part of the repository. The numbers below come from the original notes and were not recomputed for this summary.

Two evaluation rules were used. Early runs stop when the environment considers the attack finished. Runs with `--full-horizon`, and all runs from `macro01` on, continue until the engine ends the battle or the time limit is reached. Scores from the two rules must not be mixed.

The target cell calculation was corrected during the repository cleanup. Plans generated today for a given seed can therefore differ from the plans in these runs. Saved command sequences are unaffected. Use commit `bf791a7` to repeat a run exactly.

## Moved scripts

The completed studies moved from `training/` and `attack/` to `experiments/`. Names and options are unchanged unless noted. There are no wrappers at the old paths. Older notes, shell histories and saved commands need the new path.

| Old path | New path |
| --- | --- |
| `attack/hero_planner.py` | `experiments/hero_planner.py` |
| `attack/lalo_live.py` | `experiments/lalo_live.py` |
| `training/ablate_plans.py` | `experiments/ablate_plans.py` |
| `training/audit_plans.py` | `experiments/audit_plans.py` |
| `training/block_probe.py` | `experiments/block_probe.py` |
| `training/compare_plans.py` | `experiments/compare_plans.py` |
| `training/coverage_audit.py` | `experiments/coverage_audit.py` |
| `training/elite_refine.py` | `experiments/elite_refine.py` |
| `training/failure_windows.py` | `experiments/failure_windows.py` |
| `training/hidden_scenarios.py` (module) | `experiments/hidden_scenarios.py` |
| `training/macro_search.py` | `experiments/macro_search.py` |
| `training/multi2.py` | `experiments/multi2.py` |
| `training/multi_report.py` (module) | `experiments/multi_report.py` |
| `training/phase_ablation.py` | `experiments/phase_ablation.py` |
| `training/protection_probe.py` | `experiments/protection_probe.py` |
| `training/route_refine.py` | `experiments/route_refine.py` |
| `training/stress_plans.py` | `experiments/stress_plans.py` |
| `training/survival_branch.py` | `experiments/survival_branch.py` |
| `training/template_transfer.py` | `experiments/template_transfer.py` |
| `training/test_base.py` | `experiments/evaluate_network.py` (renamed) |
| `training/trajectory.py` (module) | `experiments/trajectory.py` |
| `training/wave_experiment.py` | `experiments/wave_experiment.py` |
| `training/test_multi2.py`, `training/test_multi3.py` | `tests/test_multi2.py`, `tests/test_multi3.py`, run with the unit tests |

Default output directories did not change. Resuming a run still requires the commit it was started with, see [TRAINING.md](TRAINING.md#continuing-a-run).

## Networks trained on single commands

| Study | Script | Outcome |
| --- | --- | --- |
| Imitation of one recorded attack | `training/learn.py` | Learns the recorded base but does not generalize |
| PPO on the network's own games | `training/improve.py` | Improves the training base without improving unseen Base01 |
| Multi2: PPO on 20 bases, five validation bases | `experiments/multi2.py` | Provides the checkpoint used by Multi3 |

`training/learn.py` and `training/improve.py` stay in `training/` because the current system reuses their network and advantage estimation. `experiments/evaluate_network.py` compares a trained network with random play.

```sh
.venv/bin/python experiments/multi2.py --check
.venv/bin/python -u experiments/multi2.py --minutes 120
.venv/bin/python -u experiments/multi2.py --resume --minutes 360
```

The run starts from `results/training/multi1/net_best.pt`. `--final-test` evaluates Base20 and Base21 once and then locks the output directory against further training. Do not run it while these bases are reserved for the final test of the current system.

Multi2 trained on seven older bases plus Base04 to Base16, and validated on Base01, one Town Hall 19 example and Base17 to Base19. The current system uses the smaller split in `training/multi_data.py`.

## Multi3: rule-based controllers

`training/multi3.py` compares two rule-based controllers with the Multi2 network on Base07 and Base10. The controllers are still in use.

- `itzu` starts with four to seven Balloon groups after the hero opening and clears side targets individually.
- `selinho` starts earlier if the Dragon Duke is in danger and keeps most groups in reserve while heroes fight near the entry.
- `multi2` plays the saved network at temperature 0.7.
- `hybrid` starts with one of the rules and hands over to the network 14 seconds after the Ice Hound.

The ideas come from explanations by [iTzu](https://www.youtube.com/watch?v=KXUSYQ5gSR0&t=162s) and [Marinaul's analysis of Selinho](https://www.youtube.com/watch?v=WsAycpfBFN8&t=252s). The time windows and thresholds are assumptions for the reference army.

```sh
.venv/bin/python -u training/multi3.py --methods itzu selinho --out results/training/multi3
```

## Lookahead and public hypotheses

These experiments plan on a hypothesis built from the visible layout and then run the plan on the actual base. Scripts: `training/engine_probe.py`, `training/lookahead.py`, `training/observe_plans.py`, `experiments/compare_plans.py`, `experiments/audit_plans.py`, `experiments/stress_plans.py`, `experiments/ablate_plans.py`.

**Engine.** Repeating the same command prefix gave identical observations. A simple 5 to 40 second continuation took about 12 to 92 ms. Two workers were only 1.09 to 1.14 times faster than one. The engine cannot copy a running battle, so branches are created by replaying the prefix.

**Lookahead.** In `comparison02`, all variants scored equally in 57 of 93 decisions. The second version reduced planning time for six attacks from 165 to 92 seconds. Predicted triples on Base10 still did not transfer to the actual base.

**Hidden objects.** `ablation01` removed one group at a time and measured the mean change in stars and percentage points:

| Removed or replaced | Base07 | Base10 |
| --- | ---: | ---: |
| Traps | +0.17 / +9.67 | +0.25 / +9.58 |
| Hidden Teslas | 0 / −0.17 | +0.58 / +17.92 |
| Clan Castle replaced by default | −0.17 / −2.33 | −0.08 / +2.08 |

**Reacting to observations.** The same plan was executed without changes (blind) or with decisions based on each new public observation (reactive). `entry` and `late` switch to reactive control at the main attack or at least 20 seconds later.

| Execution | Base07 and Base10, 12 pairs | Base17 to Base19, 18 pairs |
| --- | ---: | ---: |
| Blind | 19 stars, 72.42% | 25 stars, 63.67% |
| Reactive | 17 stars, 69.83% | 28 stars, 68.06% |
| Entry | 16 stars, 69.42% | 27 stars, 68.00% |
| Late | 18 stars, 74.17% | 25 stars, 62.72% |

The two groups of bases point in different directions. No variant reached three stars.

**Candidate quality.** In `portfolio01`, none of 48 plans reached three stars on the actual bases. This shifted the work from choosing plans to generating stronger ones.

## Privileged attack search

| Run | Script | Result |
| --- | --- | --- |
| `strength01` | `training/strength_probe.py` | 96 attacks, no triple. All lose the Balloons while defenses remain |
| `protection01` | `experiments/protection_probe.py` | 48 pairs, 15 wins, 10 losses, +0.02 stars |
| `route01` | `experiments/protection_probe.py --variant route` | 48 pairs, stars 1.375 to 1.542, destruction 67.27% to 65.88% |
| `search01` | `training/attack_search.py` | 384 attacks, 188 with at least two stars, no triple |
| `replay01` | `training/replay_search.py` | 105 verified triples in 240 trials on Base07 and Base10, from two original attacks |
| `replay03` | `training/replay_search.py --finish` | First triples on Base04 and Base12 |
| `replay04` | `training/replay_search.py` | Triples on Base05. Base08 93%, Base11 80%, Base15 81% |
| `search04` | `training/attack_search.py --wave-from` | Coordinated wave wins 12 of 72 comparisons and loses 58 |
| `search05` | `training/attack_search.py --opening-from` | 720 short openings and 108 full attacks, no triple |
| `replay05` | `training/replay_search.py --combat` | Only 3 of 180 changed spell placements beat their parent |

`training/teacher_corpus.py` selects a balanced set of verified triples. `training/teacher_observations.py` replays them and stores the public observation before each command. The first export contained 12 episodes and 2,323 pairs, of which 1,723 were wait actions.

## Mutation budgets and local refinement

`training/phase_search.py` compared four ways to spend 144 trials per base on Base08, Base11 and Base15. The best destruction per base was:

| Method | Base08 | Base11 | Base15 |
| --- | ---: | ---: | ---: |
| Legacy generator | 90 | 80 | 81 |
| Single edits, no quota | 94 | 86 | 82 |
| Single edits, equal quota per phase | 93 | 81 | 84 |
| Coordinated edits, equal quota per phase | 100 | 84 | 86 |

This is one seed per method. All 11 triples on Base08 descend from one attack. `experiments/phase_ablation.py` showed that the Queen position was the decisive edit and that the Overgrowth position completed the triple.

`training/candidate_benchmark.py` compared fast batch replays with live evaluation. All 108 valid candidates had equal scores, but 6 of 12 invalid controls looked successful in the batch. Batch results are therefore used only to preselect candidates.

| Run | Script | Result |
| --- | --- | --- |
| `strategic01` | `training/strategic_search.py` | Independent hero positions win 55 and lose 86 of 144 comparisons. Base15 reaches 88% |
| `route02` | `experiments/route_refine.py` | Base15 reaches 93%. No general advantage from measured flight paths |
| `elite02` | `experiments/elite_refine.py` | 360 candidates, Base15 94%, Base11 88% |
| `macro01` | `experiments/macro_search.py` | 157 attacks, Base11 89%, adaptive replanning weaker than transferred sequences |
| `block01` | `experiments/block_probe.py` | The first 26 seconds of the main wave explain much of the difference between strong and weak attacks |
| `wave01` | `experiments/wave_experiment.py` | Larger waves gain 0.75 to 2.5 points. No new best attack |
| `transfer01` | `experiments/template_transfer.py` | 72 valid transfers, no new best attack |

`elite01` also showed that the environment could end an attack before the engine did, which changed one result from 94% to 93%. This led to the full-horizon rule.

## Broader coverage and failure analysis

`experiments/coverage_audit.py` counted verified triples on 6 of 13 training bases. Of 117 distinct sequences, 105 came from Base07 and Base10.

- `broad01` ran 663 attacks on Base06, Base09, Base13 and Base14 without a triple.
- `arrow01` tested fixed times for the Giant Arrow. The planned times won 25 and lost 21 of 48 comparisons, but fewer attacks reached two stars (32 instead of 38). The existing rule remained the default.
- `experiments/failure_windows.py` examined the best 48 failed attacks. All lost their Balloons while defenses remained. In 41 of them the Grand Warden was gone by then.
- `experiments/survival_branch.py` tests whether earlier use of the Eternal Tome and Freeze changes this. The notes contain no result.

## Versions of the continuous loop

| Version | Change | Observation |
| --- | --- | --- |
| V1 | One loop for search, ranking, imitation and validation | Ranker found 337 triples, random control 161, at 1,938 evaluations each. No new base solved |
| V2 | Several teachers per base, balanced batches, `--from-run` | Triples on 7 of 13 bases. Best network validation 2 stars / 66.33%, but unstable |
| V3 | Small PPO stage | PPO won 9 and lost 14 comparisons. Stars fell from 0.65 to 0.49 |
| V4 | Learns to select complete plans, PPO off by default | See the [README](../README.md#validation-results) |
