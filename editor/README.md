# Town Hall 19 layout editor

The editor turns a layout link, screenshots or an iPad export into a base file for training. It runs locally in the browser. The complete workflow is described in [Adding a Town Hall 19 base](../docs/ADDING-A-BASE.md).

## Start

On a Mac, double-click `Layout-Editor.command`. On other systems, run this command in the repository root:

```sh
python3 editor/server.py --open
```

The server needs Python 3 and curl. It accepts connections only from this computer. Keep the terminal open while editing and stop the server with Ctrl+C.

[index.html](index.html) can also be opened directly without the server. Loading from links is not available in that case. Keep the complete `editor` folder together because the page loads scripts from it.

## Load a base

### From a link

Paste a Town Hall 19 OpenLayout link under **Base from link** or choose a catalog entry, then select **Load link**. Individual Town Hall 19 pages from clashofclans-layouts.com and clash-bases.com are also supported.

- **Exact ID match:** The positions come from a local record. Missing levels are set to the maximum. Check defense directions, heroes and the Clan Castle separately.
- **Image import:** The editor loads the image from the page and runs detection. Yellow suggestions still need to be checked.
- **Unknown ID:** The current draft stays unchanged. Use **Open in Clash** on a device with the game, then paste a screenshot with ⌘V or Ctrl+V.

A layout ID does not contain any positions. The server looks for the exact ID in `drafts/resolved/` and in `../clash-battle-engine/examples/villages/`. The examples appear as **Defense 10** and **War 1** in the catalog. If there is no record, it searches `drafts/open-layout-index.json` and loads the matching public page. Unknown IDs are not sent to any search service.

```sh
# Rebuild the local index from the public pages of clashofclans-layouts.com.
python3 editor/update_index.py

# Import resolved records in the format of the engine examples.
python3 editor/import_resolved.py /path/to/folder
```

The import keeps existing records and reports conflicts.

### From the iPad

Open the `.coccapture.json` file from [Layout Bridge](../iPad/README.md) with **Open JSON**. An export without images is handled like a pasted link. An export with images starts detection.

### From screenshots

**Load image series** accepts up to four views of the same base, named for example `Base22_0.PNG`, `Base22_90.PNG`, `Base22_180.PNG` and `Base22_270.PNG`. The angle is the clockwise rotation in the game. The 0° view is required. The images must have the same aspect ratio as 2360 × 1640. Zoom and position can differ as long as the whole base is visible.

For a single image, use **Load screenshot** and then **Find grid automatically**, or click the top, right, bottom and left corners of the buildable area.

If the grid is shifted by whole tiles, use **Correct an offset of whole tiles**. It moves the image, objects and suggestions together.

## Detect objects

**Detect base** places buildings, walls and visible traps on free tiles. Existing objects stay unchanged and **Undo** reverts the whole step. Uncertain results are yellow suggestions. Click a suggestion to accept it or right-click to discard it.

Detection compares the images with templates in `drafts/vorlagen.js`. The templates are cut from private screenshots and are not part of the repository. **Learn from this base** adds templates from the current base. Use it only with a checked layout and images without text or troops.

Measured on December 22, 2026 on bases that were not used for the templates:

| Images | Buildings | Walls | Traps |
| --- | ---: | ---: | ---: |
| One still from an attack video | 79 of 82, 1 wrong | 278 of 300, 13 wrong | Not visible |
| Four editor views of Base03 | 101 of 101 | 333 of 350, 4 wrong | 41 of 49 |
| One attack view of Base03 | 90 of 101, 1 wrong | 313 of 350, 37 wrong | Not visible |

The correct buildings include 5, 9 and 11 yellow suggestions. All bases use mostly the same skins and levels, so the accuracy for other accounts is unknown.

Limitations:

- Unknown skins and levels are missed or misclassified. The level is copied from the template.
- Objects behind heroes, troops, text or tall buildings are often missed. Traps are invisible in attack views.
- The grid search was tested with the lava scenery and one green scenery.

Two older tools remain for individual corrections:

- **Find similar** marks places that look like an object you click.
- **Find walls** compares free tiles with wall colors from Base01 and needs the same image crop. **Choose wall as sample** uses walls you click instead. Review the suggestions, then select **Accept** or **Discard**.

**Lava base · apply grid** applies only to the image crop used for the [example draft](examples/lava-entwurf.json). The positions in this draft are estimates and are not suitable for training.

## Edit and save

- Choose an object and click its top left tile. Drag to place a line of walls. Right-click removes an object.
- Shift-click replaces an object of the same size with the selected type and level.
- **TH19 comparison** shows the number of placed objects next to the numbers in the two example bases. Click a row to select that type.
- **Defense settings** contains values that are not visible in the layout, such as Inferno modes, directions, heroes and the Clan Castle. The engine chooses values for settings left open.

| Button | Content |
| --- | --- |
| **Save draft** | Objects, settings, images and open suggestions. Keep these files private |
| **Save for AI** | Layout and defense settings for `data/bases/` |
| **Layout only** | Layout for the engine's web interface, which cannot read the settings |

The editor checks grid limits, overlaps, levels and the Town Hall. It cannot tell whether the layout is complete.

The seasonal Crafting Station variant known as the cake is missing in this engine version. Rocket Artillery is the closest substitute. The multi-barrel Mortar setting is only a visual note.

## Development

Run the tests from the repository root. Each file can be run on its own.

```sh
python3 -B -m unittest editor.test_server editor.test_open_layout editor.test_import_resolved
node editor/test_defense_model.cjs
node editor/test_tiles.cjs
node editor/test_gallery.cjs
python3 editor/test_settings.py
python3 editor/test_search.py
```

| Test | Additional requirements |
| --- | --- |
| `test_settings.py`, `test_search.py` | Playwright with Chromium |
| `test_views.py` | Playwright and the local Base01 screenshots |
| `test_recognize.py` | Playwright and a local base draft |
| `test_roundtrip.py` | Playwright and the prepared engine fork |
| `test_lava.py` | Playwright and a local image set by `COC_LAVA_PNG` |
| `test_base01.py` | Local Base01 files, see [Base01 reference](../docs/BASE01.md) |
| `test_capture.cjs` | Export files as arguments, see [Layout Bridge](../iPad/README.md#tests) |

`test_recognize.py` learns and detects the same base. It checks the process, not the accuracy.

`python3 editor/catalogue.py` updates the embedded object list from the engine database.
