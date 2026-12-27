"""Base dataset and result statistics, usable without the engine and PyTorch."""
import hashlib
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "attack"))
from layout_identity import (  # noqa: E402
    check_placement, content_digest, geometry_signature, settings_signature, wall_signature,
)

GROUPS = {"training": range(4, 17), "validation": range(17, 20), "test": range(20, 22)}
REFERENCES = (1, 3)      # used by completed studies, not part of a group
IMPORTANT = {"Air Sweeper", "Firespitter", "EmptyHeroFlag", "Clan Castle",
             "X-Bow", "Spell Tower", "Inferno Tower"}
RELATIONS = ROOT / "data/layout_relations.json"


def base_name(number):
    return f"Base{number:02}"


def assignments():
    """Group of each base number. A base must not belong to two groups."""
    assigned = {number: "reference" for number in REFERENCES}
    for group, numbers in GROUPS.items():
        for number in numbers:
            if number in assigned:
                raise ValueError(f"{base_name(number)} is assigned to {assigned[number]} and {group}. "
                                 "Keep it in one group in training/multi_data.py")
            assigned[number] = group
    return assigned


def base_files(folder):
    files = {}
    for path in sorted(folder.glob("*.json")):
        match = re.fullmatch(r"base(\d+)\.json", path.name, re.I)
        if not match:
            continue
        number = int(match[1])
        if number in files:
            raise ValueError(f"Duplicate number: {files[number].name} and {path.name}")
        files[number] = path
    return files


def load_relations(path, known):
    """Reviewed relations between layouts, see docs/ADDING-A-BASE.md.

    Returns the family index of each base with known variants and the pairs reviewed as distinct."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["format"] != "coc-ai-layout-relations" or document["version"] != 1:
            raise ValueError("Unsupported format or version")
        family, distinct = {}, set()
        for kind in ("variants", "distinct"):
            for index, entry in enumerate(document[kind]):
                names = entry["bases"]
                if len(set(names)) != len(names) or len(names) < 2 or (kind == "distinct" and len(names) != 2):
                    raise ValueError(f"Invalid list of bases in {kind}: {names}")
                if set(names) - known:
                    raise ValueError(f"Unknown bases in {kind}: {sorted(set(names) - known)}")
                if not str(entry["reason"]).strip():
                    raise ValueError(f"Add a reason for {names}")
                if kind == "distinct":
                    distinct.add(frozenset(names))
                    continue
                for name in names:
                    if name in family:
                        raise ValueError(f"{name} is listed in two families. Merge them")
                    family[name] = index
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path.name}: {type(error).__name__}: {error}") from error
    for pair in distinct:
        first, second = sorted(pair)
        if first in family and family.get(second) == family[first]:
            raise ValueError(f"{path.name}: {first} and {second} are listed as variants and as distinct")
    return family, distinct


def check_relations(layouts, family, distinct):
    """Reject identical layouts and keep related layouts in one group."""
    for first, second in combinations(layouts, 2):
        a, b = layouts[first], layouts[second]
        crossing = a["group"] != b["group"]
        where = f"{second} ({b['group']}) and {first} ({a['group']})"
        if a["geometry"] == b["geometry"]:
            settings = "the same" if a["settings"] == b["settings"] else "different"
            raise ValueError(f"{where} are the same layout with {settings} defense settings, "
                             "possibly rotated or mirrored. Remove or replace one of them")
        if first in family and family.get(second) == family[first]:
            if crossing:
                raise ValueError(f"{where} are known variants of one layout. Move them to the same group")
        elif a["walls"] == b["walls"] and frozenset((first, second)) not in distinct:
            if crossing:
                raise ValueError(f"{where} have the same walls but different objects. Compare both bases, then list "
                                 f"them under \"variants\" or \"distinct\" in data/{RELATIONS.name}")
            print(f"Note: {where} have the same walls but different objects")


def inspect_dataset(folder=ROOT / "data/bases", relations=RELATIONS):
    """Check all assigned bases and return their group, file and signatures by name.

    Test layouts are read only to check their integrity and to find overlaps."""
    assigned = assignments()
    files = base_files(folder)
    if assigned.keys() - files.keys():
        raise ValueError(f"Missing bases: {[base_name(n) for n in sorted(assigned.keys() - files.keys())]}. "
                         f"Restore the files in {folder}")
    extra = sorted(files.keys() - assigned.keys())
    if extra:
        print(f"Not assigned to a group and unused: {extra}")
    layouts = {}
    for number in sorted(assigned):
        path = files[number]
        try:
            doc = json.loads(path.read_bytes())
            items = doc["layout"]["boards"][0]["items"]
            positions = doc["defense"]["positions"]
            if doc["format"] != "coc-ai-base" or doc["defense"]["format"] != "defense_spec":
                raise ValueError("Not an AI export")
            counts = Counter(item["key"] for item in items)
            if len(items) != 500 or counts["Wall"] != 350:
                raise ValueError("Expected 500 objects and 350 walls")
            if number == 1:
                reference = counts
            if counts != reference:
                raise ValueError(f"Differs from Base01: missing {reference-counts}, additional {counts-reference}")
            check_placement(items)
            cells = {f"{item['x']},{item['y']}": item["key"] for item in items}
            if positions.keys() - cells.keys():
                raise ValueError(f"Settings without a building: {sorted(positions.keys() - cells.keys())}")
            missing = [key for position, key in cells.items() if key in IMPORTANT and position not in positions]
            if missing:
                if number != 1:
                    raise ValueError(f"Missing settings: {missing}")
                print(f"Note: Base01 uses engine defaults for {dict(Counter(missing))}")
            layouts[base_name(number)] = dict(
                group=assigned[number], file=path.name, content=content_digest(items, positions),
                geometry=geometry_signature(items), walls=wall_signature(items),
                settings=settings_signature(items, positions))
        except KeyError as error:
            raise ValueError(f"{path.name}: Missing field {error}. Export the base again with Save for AI") from error
        except (ValueError, TypeError, IndexError, AttributeError) as error:
            raise ValueError(f"{path.name}: {error}") from error
    check_relations(layouts, *load_relations(relations, {base_name(number) for number in files}))
    return layouts


def discover(folder=ROOT / "data/bases", relations=RELATIONS):
    """Check the dataset and return the file of each base by group."""
    layouts = inspect_dataset(folder, relations)
    return {group: {base_name(n): "bases/" + layouts[base_name(n)]["file"] for n in numbers}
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
