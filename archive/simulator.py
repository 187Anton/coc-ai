#!/usr/bin/env python3
# Simulates and scores an attack through the Playground (/api/inference).
#
#   run_battle(...)  returns a BattleResult (stars, destruction, time, duration).
#   score(...)       combines it into one number: stars, then destruction, then time.
#   main()           repeats one attack to check determinism and simulation time.
#
# Usage (the Playground must be running, tools/village-viewer/run_linux.sh in the engine folder):
#     python3 archive/simulator.py
#     python3 archive/simulator.py --mode max
#
# With "orders" the engine always computes the full 180 seconds, so finalTick is always 11250. The finish
# time therefore comes from the per-second frames: the second in which the last building fell.

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_SERVER = "http://127.0.0.1:8788"   # Playground
TICK_MS = 16                               # attack_plan.py of the engine
TICKS_PER_SECOND = 1000 / TICK_MS          # = 62.5
BATTLE_SECONDS = 180                       # attack_plan.py of the engine

# One star outweighs any destruction (at most 100 * 100), one percent outweighs any time bonus.
STAR_WEIGHT = 10_000
DESTRUCTION_WEIGHT = 100
MAX_TIME_BONUS = 99


BALLOON = 4_000_005
# Engine folder in the Codespace
ENGINE_DIR = Path("/workspaces/clash-battle-engine")
# Town hall 19 base shipped with the engine
DEFAULT_LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"


@dataclass
class BattleResult:
    """Result of a simulated attack."""
    stars: int                      # 0 to 3
    destruction: int                # percent, 0 to 100
    final_tick: int                 # last computed tick (always 11250 here, see above)
    finish_second: float | None     # second in which the last building fell (None = nothing destroyed)
    engine_seconds: float           # computation time of the engine
    wall_seconds: float             # total duration including HTTP and JSON


def post(server: str, endpoint: str, payload: dict) -> dict:
    """Send a JSON request to the Playground and return its JSON response."""
    body = json.dumps(payload).encode("utf-8")

    request = Request(server.rstrip("/") + endpoint, body,
                      headers={"Content-Type": "application/json", "Accept-Language": "de"})

    with urlopen(request, timeout=300) as response:
        return json.load(response)


def last_destruction_second(frames: list) -> float | None:
    """Return the second in which a building was destroyed for the last time.

    frames has one entry per second: {"tick": 625, "health": [[placement, hp, max_hp], ...]}.
    Walls count as well, so an attack that only breaks walls at the end appears slower.
    """
    finish_tick = None
    previous_destroyed = 0
    for frame in frames:

        destroyed = sum(1 for _placement, hp, _max_hp in frame["health"] if hp == 0)
        if destroyed > previous_destroyed:

            finish_tick = frame["tick"]
        previous_destroyed = destroyed
    if finish_tick is None:
        return None
    return finish_tick / TICKS_PER_SECOND


def run_battle(layout: dict, composition: dict, orders: list, th: int = 19, mode: str = "max",
               server: str = DEFAULT_SERVER) -> BattleResult | None:
    """Simulate an attack.

    layout       content of an examples/villages/*.json file
    composition  army in format 2 of the engine (units, spells, sieges, squads, heroes)
    orders       deployments: [{"kind", "source_id", "count", "x", "y", "second"}, ...]
    th           town hall level of the attacker
    mode         defense strength: "max", "minimum", ...
    Returns None if the server rejects the attack, for example because of a blocked cell.
    """
    payload = {
        "th": th,
        "mode": mode,
        "document": layout,
        "composition": composition,
        "orders": orders,
        # One snapshot per second, needed for the finish time
        "snapshots": "timeline",
    }
    start = time.perf_counter()
    try:
        response = post(server, "/api/inference", payload)
    except HTTPError as error:
        # 400 = invalid input, 503 = engine problem
        message = error.read().decode("utf-8", errors="replace")
        print(f"  The server rejected the attack (HTTP {error.code}): {message[:200]}")
        return None
    except URLError as error:
        print(f"  Playground not reachable ({error.reason}). Is run_linux.sh running?")
        return None
    wall_seconds = time.perf_counter() - start

    result = response["result"]
    return BattleResult(
        stars=result["stars"],
        destruction=result["destruction"],
        final_tick=result["finalTick"],
        finish_second=last_destruction_second(response.get("frames", [])),
        engine_seconds=result.get("simulationMicroseconds", 0) / 1_000_000,
        wall_seconds=wall_seconds,
    )


def score(result: BattleResult) -> float:
    """Return one number per attack, higher is better."""
    if result.finish_second is None:
        time_bonus = 0
    else:
        # Second 0 gives 99, second 180 gives 0
        remaining_share = max(0.0, 1 - result.finish_second / BATTLE_SECONDS)
        time_bonus = round(MAX_TIME_BONUS * remaining_share)
    return result.stars * STAR_WEIGHT + result.destruction * DESTRUCTION_WEIGHT + time_bonus


def main():
    parser = argparse.ArgumentParser(description="Simulate and score a repeated test attack")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--mode", default="minimum", help="defense strength: minimum (default) or max")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    layout = json.loads(args.layout.read_bytes())

    # Test army: 20 balloons at one point of the upper map edge
    composition = {"format_version": 2, "units": [{"id": BALLOON, "level": 10, "count": 20}],
                   "spells": [], "sieges": [], "squads": [], "heroes": []}
    orders = [{"kind": "troop", "source_id": BALLOON, "count": 20, "x": 25, "y": 1, "second": 1}]

    results = []
    for run in range(1, args.runs + 1):
        result = run_battle(layout, composition, orders, th=19, mode=args.mode, server=args.server)
        if result is None:
            return
        results.append(result)
        finish = "-" if result.finish_second is None else f"{result.finish_second:.1f} s"
        print(f"Run {run}: {result.stars} stars, {result.destruction} %, last destruction {finish}, "
              f"score {score(result):.0f}, engine {result.engine_seconds:.2f} s, total {result.wall_seconds:.2f} s")

    # Deterministic: all runs give the same battle result, only the duration may vary
    outcomes = {(r.stars, r.destruction, r.finish_second) for r in results}
    print(f"\nDeterministic: {'yes' if len(outcomes) == 1 else 'NO'}")
    print(f"Mean duration: engine {sum(r.engine_seconds for r in results) / len(results):.2f} s, "
          f"total {sum(r.wall_seconds for r in results) / len(results):.2f} s per simulation")


if __name__ == "__main__":
    main()
