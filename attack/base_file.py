#!/usr/bin/env python3
"""Load a base exported by the layout editor.

The editor writes one file with {"format": "coc-ai-base", "name", "layout", "defense"}.
"layout" is the playground layout, "defense" holds settings that defense_spec.py understands.
Older files contain only the layout and need a separate defense file.
"""

import json
from pathlib import Path


def load_base(path, defense_path=None):
    """Return (layout, defense settings).

    An explicit defense file takes precedence over embedded settings. Without any settings the
    second value is None and the engine draws them."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    defense = None
    if document.get("format") == "coc-ai-base":
        document, defense = document["layout"], document["defense"]
    if defense_path:
        defense = json.loads(Path(defense_path).read_text(encoding="utf-8"))
    return document, defense
