"""Private, evaluation-only counterfactual diagnosis of saved attack scripts.

Remove existing hidden entities and/or replace the actual Castle roster with the
public default in copies of the saved full scenario. Keep all other native IDs,
settings and replay seeds. Never generate candidates or feed these labels into
a planner. The percentages can change with the building denominator.
"""
import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import lookahead
from check_env import Engine, LaloEnv, prepare
from engine_live import ENGINE_DIR
from engine_probe import BASES, digest, revision
from multi_data import write_json
from stress_plans import METHODS, saved_scripts, actual_result
from trajectory import encoded

BUILDING_OFFSET = 500_000_000
TRAP_OFFSET = 503_000_000
CASTLE_FIELDS = ("alliance_units", "castle_lvl", "castle_total", "castle_used")
FACTORS = ("traps", "teslas", "castle")


def setup_hash(env):
    # Same serialization as Recorder; detects a changed full scenario.
    setup = env.setup
    return sha256(encoded(dict(document=setup["document"], army=setup["army"],
                               objects=setup["scene"]["objects"], cards=env.cards,
                               defense_seed=setup["scene"].get("defenseSeed")))).hexdigest()


def key_for(flags):
    excluded = [label for label, enabled in zip(("no_traps", "no_teslas", "default_castle"), flags)
                if not enabled]
    return "full" if not excluded else "__".join(excluded)


def variant(full, public, *, traps, teslas, castle):
    """Make only the controlled removals/roster substitution; not a new layout."""
    result = deepcopy(full)
    level = result["document"]["level"]
    objects = result["scene"]["objects"]
    trap_ids = {TRAP_OFFSET + o["id"] for o in objects if o["kind"] == "trap"}
    tesla_ids = {BUILDING_OFFSET + o["id"] for o in objects if o["name"] == "Hidden Tesla"}
    if trap_ids != {r["id"] for r in level["traps"]}:
        raise ValueError("Scene and native trap identities differ")
    if not tesla_ids <= {r["id"] for r in level["buildings"]}:
        raise ValueError("Scene Tesla identifiers not in native document")
    if not traps:
        level["traps"] = []
    if not teslas:
        level["buildings"] = [r for r in level["buildings"] if r["id"] not in tesla_ids]
        result["placed"] = {k:v for k,v in result["placed"].items() if k not in tesla_ids}
    result["scene"]["objects"] = [
        o for o in objects if (traps or o["kind"] != "trap") and
        (teslas or o["name"] != "Hidden Tesla")]
    if not castle:
        # Keep the actual Castle position, level, ID and other defender settings.
        defender = result["document"]["defender"]
        default = public["document"]["defender"]
        for field in CASTLE_FIELDS:
            if field not in default or field not in defender:
                raise ValueError(f"Missing native Castle field: {field}")
            defender[field] = deepcopy(default[field])
        original_castle, = (o for o in result["scene"]["objects"] if o["name"] == "Clan Castle")
        public_castle, = (o for o in public["scene"]["objects"] if o["name"] == "Clan Castle")
        original_castle["defense"]["initial"] = deepcopy(public_castle["defense"]["initial"])
    return result


def scenarios(engine, name):
    if name not in BASES:
        raise ValueError("Only existing experimental bases are supported")
    public = lookahead.public_setup(engine, name)
    full, _ = prepare(engine, "bases/"+name+".json")
    worlds = {}
    for flags in product((True, False), repeat=3):
        worlds[key_for(flags)] = LaloEnv(engine, variant(full, public, **dict(zip(FACTORS, flags))))
    worlds["public"] = LaloEnv(engine, public)
    if any(env.cards != worlds["full"].cards for env in worlds.values()):
        raise ValueError("Action space changed")
    return worlds


def play(env, actions):
    hall, = (o for o in env.setup["scene"]["objects"] if o["name"] == "Town Hall")
    native_id = BUILDING_OFFSET + hall["id"]
    health = None

    def capture(e, _):
        nonlocal health
        if e.done:
            building = e.battle.state["buildings"].get(native_id)
            if building is not None and building[2] is not None and building[2] > 0:
                health = building[1] / building[2] if building[1] is not None else None

    result = lookahead.evaluate(env, actions, capture)
    return dict(tick=result["tick"], stars=result["stars"], destruction=result["destruction"],
                skipped=len(result["skipped"]), rejected=len(result["rejected"]), hall_hp_fraction=health)


def contrasts(outcomes):
    """For each factor, compare paired scenarios with all other factors fixed."""
    result = {}
    for index, name in enumerate(FACTORS):
        pairs = []
        for flags in product((True, False), repeat=3):
            if not flags[index]:
                continue
            other = list(flags)
            other[index] = False
            a, b = key_for(flags), key_for(other)
            pairs.append(dict(with_factor=a, without_factor=b,
                              star_delta=outcomes[b]["stars"]-outcomes[a]["stars"],
                              destruction_delta=outcomes[b]["destruction"]-outcomes[a]["destruction"]))
        result[name] = dict(mean_star_delta=mean(p["star_delta"] for p in pairs),
                            mean_destruction_delta=mean(p["destruction_delta"] for p in pairs),
                            pairs=pairs)
    return result


def diagnose(engine, runs, name, methods):
    worlds = scenarios(engine, name)
    scripts, references = saved_scripts(runs, name, methods, digest(worlds["public"].setup["document"]))
    original_hash = setup_hash(worlds["full"])
    rows = []
    for script in scripts:
        ref = references[script["id"]]
        with gzip.open(ref[2], "rt") as file:
            recorded_setup = json.loads(next(file))["setup"]
        if recorded_setup != original_hash:
            raise ValueError(f"{ref[2]}: full setup changed since recorded evaluation")
        actual = actual_result(ref)
        outcomes = {"full": play(worlds["full"], script["actions"])}
        if any(outcomes["full"][k] != actual[k] for k in actual):
            raise ValueError(f"{ref[2]}: full replay diverges from original evaluation")
        for key, env in worlds.items():
            if key != "full":
                outcomes[key] = play(env, script["actions"])
        row = dict(method=script["method"], seed=script["seed"], run=script["run"],
                   outcomes=outcomes, contrasts=contrasts(outcomes))
        rows.append(row)
        print(name, row["method"], row["seed"],
              {k:(v["stars"], v["destruction"]) for k,v in outcomes.items()},
              "deltas", {k:round(v["mean_star_delta"],3) for k,v in row["contrasts"].items()}, flush=True)
    summary = {factor: dict(
        mean_star_delta=mean(row["contrasts"][factor]["mean_star_delta"] for row in rows),
        mean_destruction_delta=mean(row["contrasts"][factor]["mean_destruction_delta"] for row in rows))
        for factor in FACTORS}
    print(name, "summary", summary, flush=True)
    return dict(private_evaluation=True, candidates=rows, summary=summary, full_setup_hash=original_hash,
                scenario_hashes={key:digest(env.setup["document"]) for key,env in worlds.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["lookahead_v2"])
    parser.add_argument("--bases", nargs="+", choices=BASES, default=BASES)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(private_evaluation=True, engine=revision(ENGINE_DIR),
                  runs=[str(r) for r in args.runs], bases={}, status="running")
    with args.out.open("x") as file:
        json.dump(result, file)
    try:
        with Engine(1) as engine:
            for name in args.bases:
                result["bases"][name] = diagnose(engine, args.runs, name, args.methods)
                write_json(args.out, result)
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
