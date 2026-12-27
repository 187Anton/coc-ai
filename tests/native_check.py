#!/usr/bin/env python3
"""Check commands and stored attacks in the native engine. Uses training bases only and changes no files.

    .venv/bin/python -B tests/native_check.py --archive results/training/continuous/run04/experience.sqlite

1. Heroes land at the centre of the requested cell.
2. A blocked cell is refused by the environment and by the engine.
3. The recorded attack gives the same result twice.
4. Stored command sequences from an archive reach their stored result again.
"""
import argparse
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
for folder in ("attack", "training"):
    sys.path.insert(0, str(REPOSITORY / folder))

import replay_search  # noqa: E402
from base_map import BaseMap  # noqa: E402
from check_env import human_orders, load, play_actions, play_human, prepare  # noqa: E402
from continuous import setup_for  # noqa: E402
from continuous_preflight import bases_of, check_split, read_archive  # noqa: E402
from continuous_store import unpack  # noqa: E402
from engine_live import Engine  # noqa: E402
from lalo_env import MAP_SIZE, LaloEnv  # noqa: E402

TOLERANCE = 0.25     # tiles a hero may move in the first tick


def check_positions(engine, setup, env):
    """Deploy each hero on a different side of the base."""
    problems = []
    cells = BaseMap(setup["scene"]).edge_cells_by_sector(len(env.heroes))
    for hero, (x, y) in zip(env.heroes, cells):
        identity = engine.library.groups["heroes"][hero]["nativeId"]
        with engine.battle(setup) as battle:
            battle.deploy("hero", hero, x, y)
            state = battle.step_to(1)
        found = [actor for actor in state["actors"] if actor["team"] == 0 and actor["data_id"] == identity]
        position = (found[0]["x"], found[0]["y"]) if found else None
        print(f"   {hero}: cell {x},{y}, position {position}")
        if position is None or math.dist(position, (x + 0.5, y + 0.5)) > TOLERANCE:
            problems.append(f"{hero} is not at the centre of cell {x},{y}")
    return problems


def check_blocked_cell(engine, setup, env):
    problems = []
    hall = next(item for item in env.buildings if item["name"] == "Town Hall")
    x, y = int(hall["x"]) + 1, int(hall["y"]) + 1
    hero = env.heroes[0]
    env.reset()
    try:
        env.step((env.card_index["hero", hero], y * MAP_SIZE + x))
        problems.append("The environment accepted a hero on the Town Hall")
    except ValueError as error:
        print("   Environment:", error)
    env.close()
    identity = engine.library.groups["heroes"][hero]["nativeId"]
    with engine.battle(setup) as battle:
        try:
            battle.deploy("hero", hero, x, y)
            state = battle.step_to(1)
        except Exception as error:  # noqa: BLE001  (the engine may refuse the request or report the command)
            print("   Engine:", type(error).__name__, error)
            return problems
    print("   Engine rejected:", state["rejected"])
    if any(actor["team"] == 0 and actor["data_id"] == identity for actor in state["actors"]):
        problems.append("The engine deployed a hero on the Town Hall")
    return problems


def check_recorded_attack(engine):
    setup, catalogue = prepare(engine)
    env = LaloEnv(engine, setup)
    attack = sorted(load("attacks/anton_video_attack.json")["actions"], key=lambda action: action["time"])
    env.reset()
    first = play_human(env, human_orders(env, catalogue, attack))
    second = play_actions(env, first["actions"])
    env.close()
    print("   Result:", {key: first[key] for key in ("stars", "destruction", "tick", "skipped", "rejected")})
    same = all(first[key] == second[key] for key in ("stars", "destruction", "tick"))
    return [] if same else [f"The second run differs: {second}"]


def check_archive(engine, path, samples):
    """Replay the best stored attacks of each training base."""
    check_split(path, read_archive(path).bases)
    problems, checked = [], 0
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for base in sorted(bases_of("training")):
            rows = [(setup, unpack(payload)) for setup, payload in
                    db.execute("SELECT setup,payload FROM experience WHERE base=? ORDER BY id", (base,))]
            rows = [(setup, row) for setup, row in rows if row.get("valid") and row.get("actions")]
            rows.sort(key=lambda entry: (entry[1]["stars"], entry[1]["destruction"]), reverse=True)
            if not rows:
                continue
            env, _, current = setup_for(engine, base)
            for setup, row in rows[:samples]:
                if setup != current:
                    problems.append(f"{base}: the battle setup differs from the archive")
                    break
                result = replay_search.execute(env, [tuple(action) for action in row["actions"]])
                before = row["stars"], row["destruction"]
                after = (result["stars"], result["destruction"]) if result["valid"] else "invalid"
                print(f"   {base}: stored {before}, now {after}")
                checked += 1
                if before != after:
                    problems.append(f"{base}: stored {before}, now {after}")
            env.close()
    if not checked:
        problems.append("No stored attack was replayed")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Check commands and stored attacks in the native engine")
    parser.add_argument("--archive", type=Path, help="experience.sqlite of an earlier run, opened read-only")
    parser.add_argument("--samples", type=int, default=2, help="stored attacks per training base")
    args = parser.parse_args()
    results = {}
    with Engine(workers=1) as engine:
        setup, _ = prepare(engine, "bases/Base04.json")
        env = LaloEnv(engine, setup)
        checks = {
            "Deployment coordinates": lambda: check_positions(engine, setup, env),
            "Blocked cell": lambda: check_blocked_cell(engine, setup, env),
            "Recorded attack": lambda: check_recorded_attack(engine),
        }
        if args.archive:
            checks["Stored attacks"] = lambda: check_archive(engine, args.archive, args.samples)
        for title, check in checks.items():
            print(title, flush=True)
            results[title] = check()
    print("\nSummary", json.dumps({title: problems or "passed" for title, problems in results.items()}, indent=2))
    return 1 if any(results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
