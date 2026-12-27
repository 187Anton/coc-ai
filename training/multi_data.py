"""Datensatz und Auswertung für multi2, auch ohne Engine und PyTorch nutzbar."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"training": range(4, 17), "validation": range(17, 20), "test": range(20, 22)}
IMPORTANT = {"Air Sweeper", "Firespitter", "EmptyHeroFlag", "Clan Castle",
             "X-Bow", "Spell Tower", "Inferno Tower"}
BOARD_SIZE = 44


def wall_signature(items):
    """Orientation-independent identity of a layout.

    Walls occupy one cell, so their positions can be rotated and mirrored without
    knowing object sizes. The smallest of the eight variants identifies the layout.
    """
    cells = [(item["x"], item["y"]) for item in items if item["key"] == "Wall"]
    variants = []
    for mirrored in (False, True):
        points = [(y, x) for x, y in cells] if mirrored else cells
        for _ in range(4):
            points = [(BOARD_SIZE - 1 - y, x) for x, y in points]
            variants.append(tuple(sorted(points)))
    return min(variants)


def discover(folder=ROOT / "data/bases"):
    files = {}
    for path in sorted(folder.glob("*.json")):
        match = re.fullmatch(r"base(\d+)\.json", path.name, re.I)
        if not match:
            continue
        number = int(match[1])
        if number in files:
            raise ValueError(f"Doppelte Nummer: {files[number].name} und {path.name}")
        files[number] = path
    required = {1, 3}.union(*GROUPS.values())
    if required - files.keys():
        raise ValueError(f"Fehlende Basen: {sorted(required - files.keys())}")
    extra = sorted(files.keys() - required)
    if extra:
        print(f"Noch keiner Gruppe zugeordnet, bleiben unbenutzt: {extra}")
    known = {}
    for number in sorted(required):
        path = files[number]
        try:
            doc = json.loads(path.read_bytes())
            items = doc["layout"]["boards"][0]["items"]
            positions = doc["defense"]["positions"]
            if doc["format"] != "coc-ai-base" or doc["defense"]["format"] != "defense_spec":
                raise ValueError("Kein KI-Export")
            counts = Counter(item["key"] for item in items)
            if len(items) != 500 or counts["Wall"] != 350:
                raise ValueError("Erwartet 500 Objekte und 350 Mauern")
            if number == 1:
                reference = counts
            if counts != reference:
                raise ValueError(f"Abweichung zu Base01: fehlt {reference-counts}, zusätzlich {counts-reference}")
            cells = {}
            missing = []
            for item in items:
                x, y = item["x"], item["y"]
                if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE) or (x, y) in cells:
                    raise ValueError(f"Ungültiger oder doppelter Startpunkt {x},{y}")
                cells[x, y] = item["key"]
                if item["key"] in IMPORTANT and f"{x},{y}" not in positions:
                    missing.append(item["key"])
            if missing:
                if number != 1:
                    raise ValueError(f"Fehlende Einstellungen: {missing}")
                print(f"Hinweis: Base01 nutzt Engine-Vorgaben für {dict(Counter(missing))}")
            signature = wall_signature(items)
            if signature in known:
                raise ValueError(f"Same wall layout as {known[signature]}, possibly rotated or mirrored")
            known[signature] = path.name
        except (ValueError, KeyError, TypeError, IndexError) as error:
            raise ValueError(f"{path.name}: {error}") from error
    return {group: {f"Base{n:02}": "bases/" + files[n].name for n in numbers}
            for group, numbers in GROUPS.items()}


def fingerprint(paths):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def stats(games):
    damage = [g["destruction"] for g in games]
    stars = [g["stars"] for g in games]
    return dict(n=len(games), damage=mean(damage), median=median(damage),
                stars=[stars.count(i) for i in range(4)], triples=stars.count(3),
                triple_pct=100 * stars.count(3) / len(games), reward=mean(g["reward"] for g in games))


def report(games):
    def group(field):
        return {str(key): stats([g for g in games if g[field] == key])
                for key in dict.fromkeys(g[field] for g in games)}
    return {"total": stats(games), "bases": group("base"), "turns": group("turn"),
            "games": [{k: g[k] for k in ("base", "turn", "stars", "destruction", "reward")} for g in games]}


def score(result):
    return mean(row["reward"] for row in result["bases"].values())


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    for group, entries in discover().items():
        print(group, *entries)
