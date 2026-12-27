#!/usr/bin/env python3
# First attack planner: random plans followed by hill climbing, evaluated through the Playground.
#
#   1. /api/scene provides the buildings, from which the allowed deployment cells are computed.
#   2. Phase A simulates random plans.
#   3. Phase B changes the best plan slightly and keeps improvements.
#   4. All results go to a CSV file, the best plan to a JSON file.
#
# Usage (the Playground must be running, tools/village-viewer/run_linux.sh in the engine folder):
#     python3 archive/random_search.py --random 60 --improve 60 --workers 2

import argparse
import copy
import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


from simulator import DEFAULT_LAYOUT, DEFAULT_SERVER, post, run_battle, score


MAP_SIZE = 50            # tiles per side (checked by local_replay.py of the engine)
LAST_DEPLOY_SECOND = 60  # deployments only in the first minute, to keep the search space small

BALLOON = 4_000_005
# Army: troop id -> (level, count)
ARMY = {BALLOON: (10, 30)}
GROUPS = 4               # number of groups and deployment points


# ---------------------------------------------------------------------------
# Deployment cells
# ---------------------------------------------------------------------------

def deploy_cells(layout: dict, th: int, mode: str, server: str) -> list[tuple[int, int]]:
    """Return all cells (x, y) that allow deployment.

    Rule of the engine (attack_plan.py, deployable): a cell is blocked inside a building and in the
    one-tile border around it.
    """
    scene = post(server, "/api/scene", {"th": th, "mode": mode, "document": layout})
    blockers = [item for item in scene["objects"] if item["blocksDeployment"]]

    def is_free(x: int, y: int) -> bool:
        # The engine checks the cell center
        center_x, center_y = x + 0.5, y + 0.5
        for item in blockers:
            width = item["width"] or 1
            height = item["height"] or 1
            if (item["x"] - 1 <= center_x < item["x"] + width + 1
                    and item["y"] - 1 <= center_y < item["y"] + height + 1):
                return False
        return True

    cells = [(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE) if is_free(x, y)]
    # Cells further than 3 tiles from the blocked zone only add walking time
    blocked = {(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE)} - set(cells)
    near_base = [(x, y) for x, y in cells
                 if any((x + dx, y + dy) in blocked for dx in range(-3, 4) for dy in range(-3, 4))]
    return near_base or cells


# ---------------------------------------------------------------------------
# Plans: lists of groups {"source_id", "count", "x", "y", "second"}, close to the engine's order format


def split_count(total: int, parts: int, rng: random.Random) -> list[int]:
    """Split a number randomly into groups of at least 1."""
    parts = min(parts, total)

    cuts = sorted(rng.sample(range(1, total), parts - 1))
    bounds = [0] + cuts + [total]
    return [bounds[index + 1] - bounds[index] for index in range(parts)]


def random_plan(cells: list, rng: random.Random) -> list[dict]:
    """Create a random plan."""
    plan = []
    for source_id, (_level, total) in ARMY.items():
        for count in split_count(total, GROUPS, rng):
            x, y = rng.choice(cells)
            plan.append({"source_id": source_id, "count": count, "x": x, "y": y,
                         "second": rng.randint(1, LAST_DEPLOY_SECOND)})
    return plan


def mutate(plan: list[dict], cells: list, rng: random.Random) -> list[dict]:
    """Return a copy of the plan with one small change."""
    new_plan = copy.deepcopy(plan)
    group = rng.choice(new_plan)
    change = rng.choice(("move", "time", "shift_troops"))
    if change == "move":
        # At most 4 tiles away
        nearby = [(x, y) for x, y in cells if abs(x - group["x"]) <= 4 and abs(y - group["y"]) <= 4]
        group["x"], group["y"] = rng.choice(nearby or cells)
    elif change == "time":
        # At most 5 seconds earlier or later
        group["second"] = min(LAST_DEPLOY_SECOND, max(1, group["second"] + rng.randint(-5, 5)))
    else:
        # Move one troop to another group of the same type
        others = [other for other in new_plan if other is not group and other["source_id"] == group["source_id"]]
        if others and group["count"] > 1:
            group["count"] -= 1
            rng.choice(others)["count"] += 1
    return new_plan


def composition_for_army() -> dict:
    """Return the army in format 2 of the engine."""
    units = [{"id": source_id, "level": level, "count": count} for source_id, (level, count) in ARMY.items()]
    return {"format_version": 2, "units": units, "spells": [], "sieges": [], "squads": [], "heroes": []}


def to_orders(plan: list[dict]) -> list[dict]:
    """Convert a plan to engine orders sorted by time."""
    return [{"kind": "troop", **group} for group in sorted(plan, key=lambda group: group["second"])]


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def evaluate_many(plans, layout, args):
    """Simulate several plans in parallel."""
    composition = composition_for_army()

    def evaluate(plan):
        result = run_battle(layout, composition, to_orders(plan), th=args.th, mode=args.mode, server=args.server)
        return plan, result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return list(pool.map(evaluate, plans))


def main():
    parser = argparse.ArgumentParser(description="Random search and hill climbing for an attack plan")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--th", type=int, default=19)
    parser.add_argument("--mode", default="minimum", help="defense strength: minimum or max")
    parser.add_argument("--random", type=int, default=40, help="number of random plans (phase A)")
    parser.add_argument("--improve", type=int, default=40, help="number of improvement attempts (phase B)")
    parser.add_argument("--workers", type=int, default=2, help="parallel simulations")
    parser.add_argument("--seed", type=int, default=1, help="random seed, equal seeds give equal searches")
    parser.add_argument("--out", type=Path, default=Path("search_results"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    layout = json.loads(args.layout.read_bytes())
    args.out.mkdir(exist_ok=True)
    cells = deploy_cells(layout, args.th, args.mode, args.server)
    print(f"{len(cells)} deployment cells found at the edge of the base.")

    history = []          # (phase, number, plan, result)
    started = time.perf_counter()

    # --- Phase A: random plans ---
    plans = [random_plan(cells, rng) for _ in range(args.random)]
    for number, (plan, result) in enumerate(evaluate_many(plans, layout, args), 1):
        history.append(("zufall", number, plan, result))
    valid = [(plan, result) for _, _, plan, result in history if result is not None]
    if not valid:
        print("No simulation succeeded, see the error messages above.")
        return
    best_plan, best_result = max(valid, key=lambda item: score(item[1]))
    print(f"After phase A: best score {score(best_result):.0f} "
          f"({best_result.stars} stars, {best_result.destruction} %)")

    # --- Phase B: improvement, "workers" variants at a time ---
    attempts = 0
    while attempts < args.improve:
        batch = [mutate(best_plan, cells, rng) for _ in range(min(args.workers, args.improve - attempts))]
        for plan, result in evaluate_many(batch, layout, args):
            attempts += 1
            history.append(("verbessern", attempts, plan, result))

            if result is not None and score(result) > score(best_result):
                best_plan, best_result = plan, result
                print(f"  Attempt {attempts}: new best {score(result):.0f} "
                      f"({result.stars} stars, {result.destruction} %)")

    elapsed = time.perf_counter() - started

    with open(args.out / "history.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["phase", "number", "stars", "destruction", "finish_second", "score", "plan"])
        for phase, number, plan, result in history:
            if result is None:
                writer.writerow([phase, number, "", "", "", "", json.dumps(plan)])
            else:
                writer.writerow([phase, number, result.stars, result.destruction, result.finish_second,
                                 score(result), json.dumps(plan)])
    (args.out / "best_plan.json").write_text(json.dumps(to_orders(best_plan), indent=2), encoding="utf-8")

    print(f"\nDone: {len(history)} simulations in {elapsed:.0f} s "
          f"({elapsed / len(history):.2f} s per simulation on average).")
    print(f"Best plan: {best_result.stars} stars, {best_result.destruction} %, score {score(best_result):.0f}")
    for order in to_orders(best_plan):
        print(f"  Second {order['second']:>2}: {order['count']:>2}x troop {order['source_id']} at ({order['x']}, {order['y']})")
    print(f"All results: {args.out / 'history.csv'}, best plan: {args.out / 'best_plan.json'}")


if __name__ == "__main__":
    main()
