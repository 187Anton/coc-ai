#!/usr/bin/env bash
# setup.sh - Richtet im Codespace die Python-Umgebung für das Training ein (einmalig).
# Wir nehmen einen eigenen Ordner (.venv), damit die Umgebung des Playgrounds unberührt bleibt.
set -euo pipefail
cd "$(dirname "$0")/.."
/workspaces/clash-battle-engine/.tools/clash-playground-linux-venv/bin/python -m venv .venv
# jsonschema braucht die Engine, numpy rechnet mit den 50 x 50 Feldern
.venv/bin/python -m pip install --quiet jsonschema==4.25.1 numpy
# torch (PyTorch) = Bibliothek für neuronale Netze. "cpu" = Fassung ohne Grafikkarte, viel kleiner
.venv/bin/python -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
echo "Fertig. Weiter mit: .venv/bin/python training/check_env.py"
