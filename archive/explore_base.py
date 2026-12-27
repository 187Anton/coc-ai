"""Load a base file of the engine and count its objects."""
import json
from collections import Counter
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parents[2] / "clash-battle-engine"
BASE_FILE = ENGINE_DIR / "examples" / "villages" / "th19-2f03efe41b696c5f.json"

base = json.loads(BASE_FILE.read_text(encoding="utf-8"))
objects = base["village"]["layout"]["objects"]

print("Town hall level:", base["village"]["town_hall_level"])
print("Number of objects:", len(objects))

counts = Counter()
for item in objects:
    name = item["data"]["name"] or "Unknown"
    if name == "Town Hall":
        print(f"Town hall position: x={item['x']}, y={item['y']}")
    counts[name] += 1

for name, count in counts.most_common():
    print(f"{name:<25} {count}")
