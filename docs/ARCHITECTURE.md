# Architecture

## Data flow

1. The [layout editor](../editor/README.md) turns screenshots or a layout link into a base file in `data/bases/`.
2. `attack/base_file.py` and `attack/defense_spec.py` load the base and translate its defense settings for the engine.
3. `training/lalo_env.py` runs a battle step by step in the native engine. `training/check_env.py` manages the engine connection.
4. `attack/game_state.py` and `training/observe_plans.py` reduce engine frames to the public view used by the controller.
5. `training/continuous.py` generates plans, runs them, trains the rankers and the network, and validates the result.

The engine is a separate private repository, expected next to this one as `../clash-battle-engine`. The tests replace its battles with synthetic ones.

## Folders

| Folder | Role |
| --- | --- |
| `attack/` | Base loading, engine connection, visible game state and tactical estimates |
| `training/` | The continuous loop and the modules it uses |
| `experiments/` | Completed studies. They import active modules, never the other way round |
| `archive/` | Early standalone scripts and their results |
| `editor/`, `iPad/` | Layout capture and correction |
| `data/` | Bases, armies, defense settings and recorded attacks |
| `tools/` | Game data inspection and level completion |
| `engine_patches/` | Changes for the engine that are not part of its fork |

Some modules in `training/` can also be run as experiments of their own, for example `attack_search.py`, `replay_search.py` and `multi3.py`. They stay there because the continuous loop imports them.

| Module | Responsibility |
| --- | --- |
| `continuous.py` | Round sequence, offline candidates, network training, validation and reports |
| `continuous_strategy.py` | Public plan selection and its validation |
| `continuous_policy.py`, `continuous_ppo.py` | Network input, imitation and optional PPO |
| `continuous_preflight.py` | Checks of dataset and archives before a run writes anything |
| `continuous_store.py` | SQLite archive for resuming and inheriting runs |
| `multi_data.py` | Base split and dataset checks: placement, settings, duplicates and related layouts |

`attack/orientation.py` contains the eight rotations and reflections. The engine connection, the training code and `attack/layout_identity.py`, which compares layouts, all use it.

## Coordinates

The engine places units at the center of a cell. Attack files store the cell index, so a position measured on the map is the index plus 0.5. The editor uses a 44 × 44 grid. Engine coordinates add a margin of three cells on each axis.

## Compatibility

Some German values are part of saved data and must not be translated: the card names `Fähigkeit <hero>` and `warten <n> ms`, the origins `Anton`, `Netz` and `Mutation`, phase values in older result files, and the names of some data files. Changing them would break existing checkpoints or recordings.

## Known limitations

These points affect what the results mean. They are documented here because fixing them would change the experiment.

**Validation and controls**

- The plan pool and the random controls are fixed for each validation base. Twenty rounds therefore contain one random choice on three bases, repeated twenty times. A stronger comparison needs several control seeds and more bases.
- The best checkpoint and the stopping point are chosen on the same three validation bases. Their scores are optimistic. Only the unused test bases can give an independent result.
- The two offline rankers have equal logical budgets. Shared candidates are simulated once, so equal budgets do not mean equal computing time.

**Learning**

- The strategy ranker is a linear model on hashed plan and layout features. It learns which generated plan to choose. The plans come from fixed generators and the battle decisions from a rule-based controller, so the system does not learn new tactics end to end.
- The training set contains 13 base layouts. More rounds add attacks but no new layouts.
- Related layouts are found by exact comparison of objects or walls. Variants with a few moved walls must be listed in `data/layout_relations.json` by hand.

**Visible information**

- The public view comes from engine frames. It has no recognition errors, occlusion or input delay. Results on real screens may be lower.
- `lalo_env.py`, used by the older networks and all privileged searches, reads exact hit points and estimates when Teslas appear from a distance of seven cells. Only the public view in `observe_plans.py` and `continuous_policy.py` excludes this information.

**Reproducibility**

- The run configuration records the commit but not uncommitted changes, and not the versions of NumPy and PyTorch. `training/setup.sh` installs the current versions of both.
- `learn.py` and `improve.py` do not save the state of the random number generators. A resumed run differs from an uninterrupted one.
- Rejected hero placements are not counted in `LaloEnv` because the engine check produced false alarms. `rejected = 0` does not prove that every command was accepted.
