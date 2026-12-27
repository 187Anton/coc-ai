# Base01 reference

`data/bases/base01.json` was the first base imported with the layout editor. It is used as a reference and is not part of the V4 training, validation or test groups. It is a different base from the one in the recorded three-star attack, which is `data/bases/meine_basis_video.json`.

## Source

The layout was created on December 22, 2026 from four screenshots taken at 0°, 90°, 180° and 270°. It contains 500 objects: 101 buildings, 350 walls and 49 traps. The counts match the two Town Hall 19 examples shipped with the engine. This does not confirm individual positions, levels or modes.

The screenshots and the drafts are private and are not part of the repository. `python3 editor/test_base01.py` compares earlier versions of the import. It expects them in `../local-test` or in the folder set by `COC_BASE01_DIR`, and is skipped if they are missing.

## Open checks

- Confirm in the game which hut is B.O.B's Hut and which is the central Builder's Hut.
- Confirm the Helper Hut and the Dark Barracks. Both were inferred from the image and the building counts.
- Check the eight Air Bombs and the two small Bombs above the Town Hall.
- Most levels are assumed to be the maximum. One Air Defense is explicitly set to level 1. `tools/max_levels.py` would overwrite it.
- The settings of the X-Bows, Spell Towers and hero banners are incomplete. The engine fills in missing values. `python3 training/multi_data.py` lists them.

## Differences from the game

- The base contains a multi-barrel Mortar. It is imported as a normal Mortar. Whether the simulation reproduces its salvo is unknown.
- The seasonal variant of the Crafting Station is not available in this engine version. Rocket Artillery is used as the closest substitute.
