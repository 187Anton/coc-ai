"""Blind portfolio selection over synthetic public hypotheses.

Replays saved scripts only. Actual hidden layout and final results cannot be used
to rank candidates. This experiment varies the unknown Castle roster, not traps.
"""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import lookahead
from check_env import Engine, LaloEnv
from engine_live import ENGINE_DIR
from engine_probe import BASES, digest, revision
from multi_data import write_json
from trajectory import frames

METHODS = ("itzu", "selinho", "multi2", "hybrid", "lookahead", "lookahead_v2")
METRICS = ("tick", "stars", "destruction")
# Hypotheses chosen independently of any particular base's actual defenders.
# The existing engine validates and trims rosters to capacity.
CASTLE_HYPOTHESES = {
    "default": None,
    "mixed": [{"name": "Ice Golem", "count": 2}, {"name": "Super Minion", "count": 2},
              {"name": "Headhunter", "count": 1}],
    "air_pressure": [{"name": "Dragon", "count": 1}, {"name": "Super Minion", "count": 2},
                     {"name": "Rocket Balloon", "count": 2}],
}


def scenarios(engine, name):
    """Build only from public layouts and fixed independent uncertainty cases."""
    result = {key: LaloEnv(engine, lookahead.public_setup(engine, name, castle_hypothesis=roster))
              for key, roster in CASTLE_HYPOTHESES.items()}
    reference = result["default"]
    for env in result.values():
        if env.cards != reference.cards or env.setup["army"] != reference.setup["army"]:
            raise ValueError("Hypotheses must have the same attack action space")
        if any(o["kind"] == "trap" or o["name"] == "Hidden Tesla" for o in env.setup["scene"]["objects"]):
            raise ValueError("Hidden layout leaked into public hypotheses")
    hashes = {key: digest(env.setup["document"]) for key, env in result.items()}
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Hypotheses are not distinct engine documents")
    return result, hashes


def public_rank(outcomes):
    row = outcomes["default"]
    return row["stars"], row["destruction"], -row["skipped"]


def robust_rank(outcomes):
    """Conservative lexicographic objective; not a calibrated probability model."""
    rows = list(outcomes.values())
    return (min(r["stars"] for r in rows), mean(r["stars"] for r in rows),
            min(r["destruction"] for r in rows), mean(r["destruction"] for r in rows),
            -sum(r["skipped"] for r in rows))


def saved_scripts(runs, name, methods, hypothesis):
    """Expose only action scripts and provenance for candidate ranking."""
    engine_version = revision(ENGINE_DIR)
    scripts = []
    references = {}
    seen = set()
    for run in runs:
        folder = Path(run) / name
        for method in methods:
            source = folder / (method+".json")
            if not source.is_file():
                continue
            for index, row in enumerate(json.loads(source.read_text())):
                seed = row["seed"]
                path = folder / f"{method}-{seed}.jsonl.gz"
                with gzip.open(path, "rt") as file:
                    meta = json.loads(next(file))["metadata"]
                if (meta["base"], meta["method"], meta["policy_seed"]) != (name, method, seed):
                    raise ValueError(f"{path}: mismatched trajectory")
                if meta["hypothesis"] != hypothesis or not engine_version or meta["engine"] != engine_version:
                    raise ValueError(f"{path}: original engine or public document changed")
                actions = row["planned"]
                key = digest(actions)
                if key in seen:
                    continue
                seen.add(key)
                candidate = dict(id=len(scripts), run=str(run), method=method, seed=seed,
                                 action_digest=key, actions=actions)
                scripts.append(candidate)
                # Retain only a reference to the private results, not their values.
                references[candidate["id"]] = (source, index, path)
    if not scripts:
        raise ValueError(f"No scripts for {name}")
    return scripts, references


def actual_result(reference):
    source, index, path = reference
    row = json.loads(source.read_text())[index]
    final = None
    for final in frames(path):
        pass
    if final is None or any(final[k] != row[k] for k in METRICS):
        raise ValueError(f"{path}: stored outcome and trajectory disagree")
    return {k: final[k] for k in METRICS}


def select(engine, runs, name, methods):
    if name not in BASES:
        raise ValueError("Only existing experimental bases are supported")
    worlds, hashes = scenarios(engine, name)
    scripts, references = saved_scripts(runs, name, methods, hashes["default"])
    rows = []
    for script in scripts:
        actions = script["actions"]
        outcomes = {}
        for label, env in worlds.items():
            episode = lookahead.evaluate(env, actions)
            outcomes[label] = dict(**{k: episode[k] for k in METRICS}, skipped=len(episode["skipped"]))
        row = {k:v for k,v in script.items() if k != "actions"}
        row.update(outcomes=outcomes, robust_rank=robust_rank(outcomes),
                   public_rank=public_rank(outcomes))
        rows.append(row)
        print(name, row["method"], row["seed"], outcomes, flush=True)
    # Freeze selections before reading actual evaluation labels.
    best_public = max(rows, key=lambda row: row["public_rank"])["id"]
    best_robust = max(rows, key=lambda row: row["robust_rank"])["id"]
    for row in rows:
        row["actual"] = actual_result(references[row["id"]])
    for label, index in (("public", best_public), ("robust", best_robust)):
        winner = rows[index]
        print(name, label, winner["method"], winner["seed"], "actual", winner["actual"], flush=True)
    return dict(hypothesis_hashes=hashes, candidates=rows,
                best_public=best_public, best_robust=best_robust)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=["itzu", "lookahead", "lookahead_v2"])
    parser.add_argument("--bases", nargs="+", choices=BASES, default=BASES)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(runs=[str(r) for r in args.runs], engine=revision(ENGINE_DIR),
                  scenarios=CASTLE_HYPOTHESES, bases={}, status="running")
    with args.out.open("x") as file:
        json.dump(result, file)
    try:
        with Engine(1) as engine:
            for name in args.bases:
                result["bases"][name] = select(engine, args.runs, name, args.methods)
                write_json(args.out, result)
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
