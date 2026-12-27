#!/usr/bin/env bash
# Create the Python environment for training in the Codespace. Run once.
# The separate .venv folder leaves the playground environment unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
/workspaces/clash-battle-engine/.tools/clash-playground-linux-venv/bin/python -m venv .venv
# The engine needs jsonschema.
.venv/bin/python -m pip install --quiet jsonschema==4.25.1 numpy
.venv/bin/python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
echo "Done. Next: .venv/bin/python training/check_env.py"
