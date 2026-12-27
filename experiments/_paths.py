"""Make the active modules in training/ and attack/ importable from the experiment scripts."""
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
for folder in ("attack", "training"):
    path = str(REPOSITORY / folder)
    if path not in sys.path:
        sys.path.insert(0, path)
