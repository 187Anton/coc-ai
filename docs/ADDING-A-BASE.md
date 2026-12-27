# Adding a Town Hall 19 base

## 1. Load the layout

Run `python3 editor/server.py --open` in the repository root to open the [editor](../editor/README.md). There are three ways to start a draft.

- **OpenLayout link:** Paste it under **Base from link**. If the exact ID is available locally, the positions come from that record. Missing levels may have been replaced by maximum levels.
- **iPad:** Use [Layout Bridge](../iPad/README.md) and open the exported `.coccapture.json` file with **Open JSON**.
- **Image series:** Load up to four complete views. Rotate the base 90° clockwise in the game after each capture. Name the files `Base22_0.PNG`, `Base22_90.PNG`, `Base22_180.PNG` and `Base22_270.PNG`. Detection needs the local templates in `drafts/vorlagen.js`.

## 2. Compare it with the original

1. Check the grid and image borders. Review each yellow suggestion. Use the other views to fill in hidden areas.
2. Check the object counts in **TH19 comparison**. The training format expects 500 objects, including 350 walls. Correct counts do not confirm positions or types.
3. Check levels, Infernos, X-Bows, Spell Towers, the Guardian, heroes, Air Sweeper and Firespitter directions, and the Clan Castle. Record where values come from and which ones are assumed.
4. Keep a private copy in `drafts/` with **Save draft**. After the review, export the base with **Save for AI**. An attack video is not required.

## 3. Assign the base

Choose a free number, for example `data/bases/Base22.json`. Add only reviewed exports that may be public. Screenshots, drafts and iPad exports stay local.

The additional bases for [Issue #1](https://github.com/187Anton/coc-ai/issues/1) stay outside the existing groups so that the comparison remains independent.

```sh
python3 training/multi_data.py
```

The script checks all assigned bases and the reference files, including rotated and mirrored duplicates. It lists new numbers without a group but does not check their content. A base is included once it is added to `GROUPS` in [multi_data.py](../training/multi_data.py). Changing the groups requires a new training run. Base20 and Base21 stay reserved for the final test.
