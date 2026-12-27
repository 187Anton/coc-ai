#!/usr/bin/env python3
# Sets ALL buildings and traps of an engine layout to the maximum level allowed at town hall 19.
#
# The simulation uses the levels stored in the exported layout. The slider "Building levels" of the
# Playground does not change them.
#
# Usage in the Codespace:
#     cd /workspaces/clash-battle-engine
#     .tools/clash-playground-linux-venv/bin/python /workspaces/coc-ai/tools/max_levels.py /workspaces/coc-ai/data/bases/meine_basis.json
# Writes meine_basis_max.json next to the input. The Playground imports it with "Import a layout".

import json
import sys
from pathlib import Path

ENGINE_DIR = Path("/workspaces/clash-battle-engine")
sys.path.insert(0, str(ENGINE_DIR / "tools/village-viewer"))

from village_editor import catalogue      # noqa: E402

TOWN_HALL = 19


def max_level(path, town_hall=TOWN_HALL):
    """Return the highest level of this building that is allowed at this town hall."""
    rows = json.loads(Path(path).read_bytes())["rows"]
    best, required = 1, None
    for level, row in enumerate(rows, start=1):
        value = row["raw_fields"].get("TownHallLevel", "")
        if value != "":                      # empty = same as the previous row
            required = int(value)
        if required is None or required <= town_hall:
            best = level
    return best


def main():
    source = Path(sys.argv[1])
    layout = json.loads(source.read_text(encoding="utf-8"))
    _, files = catalogue()                   # editor name -> (table, file in game_database)
    changed = 0
    for item in layout["boards"][0]["items"]:
        if item["key"] == "Town Hall":
            new_level = TOWN_HALL               # the simulation requires exactly town hall 19
        else:
            new_level = max_level(files[item["key"]][1])
        if item["level"] != new_level:
            item["level"] = new_level
            changed += 1
    target = source.with_name(source.stem + "_max.json")
    target.write_text(json.dumps(layout, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{changed} of {len(layout['boards'][0]['items'])} items raised -> {target}")


if __name__ == "__main__":
    main()
