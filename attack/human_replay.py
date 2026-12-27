#!/usr/bin/env python3
"""Replay a recorded attack in the engine and compare its destruction curve with the video.

This measures how closely the engine matches the game. Commands use fixed times from the
video, not a strategy. Reading times and cells from a video is accurate to about 0.1 s and
one cell, so perturbed variants show how sensitive the result is to those errors.

    python attack/human_replay.py --attack data/attacks/base03.json --layout data/bases/Base03.json
"""

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from base_file import load_base
from engine_live import Engine, describe_defenses, ticks
from army_levels import apply_levels, simple

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
EDITOR_OFFSET = 3        # editor cell 0 is engine cell 3
MAP_SIZE = 50
GROUP_OF_KIND = {"unit": "units", "squad": "squads", "spell": "spells", "siege": "sieges"}
ENGINE_KIND = {"unit": "troop"}
# Alternative catalogue names
ALIASES = {"Totem Spell": ["Totem"], "Earthquake": ["Earth Quake"], "Overgrowth": ["Root"]}

def find_source_id(army, catalogue, kind, name):
    """Resolve a name from the attack file to the source ID the engine expects, within this army only."""
    if kind in ("hero", "hero_ability"):
        return name                              # the engine addresses heroes by name
    group = GROUP_OF_KIND[kind]
    names = {row["id"]: row["name"] for row in catalogue["groups"][group]}
    if kind == "siege":
        return army["sieges"][0]["id"]           # an army has a single siege machine
    for candidate in [name, *ALIASES.get(name, [])]:
        for row in army[group]:
            if simple(candidate) in simple(names[row["id"]]):
                return row["id"]
    raise SystemExit(f"'{name}' is not in the army. Available: {[names[row['id']] for row in army[group]]}")


def nearest_cell(battle, x, y):
    """Deployable cell closest to (x, y)."""
    cells = ((cx, cy) for cx in range(MAP_SIZE) for cy in range(MAP_SIZE) if battle.can_deploy(cx, cy))
    return min(cells, key=lambda cell: math.dist(cell, (x, y)))


def wobble(actions, rng, seconds, tiles):
    """Copy the commands with small random errors, doubled for estimated commands.

    A hero ability always stays after the deployment of its hero."""
    result, deployed_at = [], {}
    for action in actions:
        factor = 2 if action.get("estimated") else 1
        action = dict(action)
        action["time"] = max(0.0, action["time"] + rng.uniform(-seconds, seconds) * factor)
        if action["kind"] == "hero":
            deployed_at[action["name"]] = action["time"]
        if action["kind"] == "hero_ability":
            action["time"] = max(action["time"], deployed_at[action["name"]] + 0.05)
        if "x" in action:
            action["x"] += rng.uniform(-tiles, tiles) * factor
            action["y"] += rng.uniform(-tiles, tiles) * factor
        result.append(action)
    return sorted(result, key=lambda action: action["time"])


def snapshot(state):
    """Compact state for the trajectory file."""
    return {"tick": state["tick"], "stars": state["stars"], "destruction": state["destruction"],
            "buildings": {identity: hp for identity, (_, hp, _) in state["buildings"].items()},
            "actors": [[actor["data_id"], actor["team"], round(actor["x"], 1), round(actor["y"], 1), actor["hp"]]
                       for actor in state["actors"] if actor["hp"] > 0]}


def play(engine, setup, source_ids, actions, observe_every=ticks(1.0)):
    """Play one battle on a schedule and return result, curve, trajectory and recording."""
    curve, trajectory, skipped = [], [], []
    with engine.battle(setup) as battle:
        pending = list(actions)
        next_observation = 0
        while not battle.finished():
            done = []
            while pending and ticks(pending[0]["time"]) <= battle.tick:
                action = pending.pop(0)
                kind, source = action["kind"], source_ids[action["kind"], action["name"]]
                entry = {"time": action["time"], "kind": kind, "name": action["name"]}
                try:
                    if kind == "hero_ability":
                        battle.ability(source)
                    else:
                        x, y = action["x"] + EDITOR_OFFSET, action["y"] + EDITOR_OFFSET
                        if kind == "spell":        # spells can also target buildings
                            cell = tuple(min(MAP_SIZE - 1, max(0, round(value))) for value in (x, y))
                        else:
                            cell = nearest_cell(battle, x, y)
                        battle.deploy(ENGINE_KIND.get(kind, kind), source, *cell)
                        entry["cell"] = cell
                    done.append(entry)
                except Exception as error:         # noqa: BLE001  (report the engine error, keep playing)
                    skipped.append(f"{action['time']:.1f} s {action['name']}: {error}")
            # Advance to the next command or the next observation.
            target = battle.tick + 1 if done else next_observation
            if pending:
                target = min(target, ticks(pending[0]["time"]))
            target = max(target, battle.tick + 1)
            before = battle.state
            state = battle.step_to(target)
            for command in state["rejected"]:
                # The engine rejects a hero that is not exactly on the requested cell in the next tick.
                # A hero that is on the map anyway was deployed correctly.
                if any(actor["data_id"] == command["c"]["d"] and actor["team"] == 0 for actor in state["actors"]):
                    continue
                skipped.append(f"{battle.tick / 62.5:.1f} s rejected by the engine: {command}")
            if done:
                trajectory.append({"state": snapshot(before), "actions": done})
            if battle.tick >= next_observation:
                curve.append((battle.tick / 62.5, state["destruction"], state["stars"]))
                next_observation = battle.tick + observe_every
        state = battle.state
        curve.append((battle.tick / 62.5, state["destruction"], state["stars"]))
        result = {"stars": state["stars"], "destruction": state["destruction"], "seconds": round(battle.tick / 62.5, 1)}
        return {"result": result, "curve": curve, "trajectory": trajectory, "skipped": skipped,
                "unplayed": len(pending), "recording": battle.recording()}


def percent_at(curve, seconds):
    """Destruction at the given time (last known value before it)."""
    return max((percent for moment, percent, _ in curve if moment <= seconds + 0.01), default=0)


def main():
    parser = argparse.ArgumentParser(description="Replay a recorded attack in the engine")
    parser.add_argument("--attack", type=Path, default=DATA / "attacks/anton_video_attack.json")
    parser.add_argument("--layout", type=Path, default=DATA / "bases/meine_basis_video.json")
    parser.add_argument("--army", type=Path, default=DATA / "armies/lalo_army.json")
    parser.add_argument("--levels", type=Path, default=DATA / "armies/anton_levels.json")
    parser.add_argument("--defense", type=Path,
                        help="Defense file. Not needed for bases saved by the editor in the AI format")
    parser.add_argument("--modifier", default="legend_three", help='"none" disables the legend league modifier')
    parser.add_argument("--variants", type=int, default=30, help="Number of perturbed runs")
    parser.add_argument("--seconds", type=float, default=0.3, help="Maximum time error per command")
    parser.add_argument("--tiles", type=float, default=1.0, help="Maximum position error per command in tiles")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=REPO / "results/human_replay")
    args = parser.parse_args()
    if args.defense is None and args.layout.name == "meine_basis_video.json":
        args.defense = DATA / "defenses/defense_video.json"      # this layout has no embedded settings
    layout, defense = load_base(args.layout, args.defense)
    args.out.mkdir(parents=True, exist_ok=True)

    attack = json.loads(args.attack.read_text(encoding="utf-8"))
    actions = sorted(attack["actions"], key=lambda action: action["time"])
    with Engine(workers=args.workers) as engine:
        catalogue = engine.library.catalogue()
        army = apply_levels(json.loads(args.army.read_bytes()), json.loads(args.levels.read_bytes()), catalogue)
        setup = engine.prepare(layout, army, th=19, mode="max",
                               modifier=None if args.modifier == "none" else args.modifier,
                               defense_profiles=defense)
        print("Defense settings in the simulation (compare with the real base):")
        for line in describe_defenses(setup["scene"]):
            print("  " + line)
        source_ids = {(action["kind"], action["name"]):
                      find_source_id(setup["army"], catalogue, action["kind"], action["name"]) for action in actions}

        started = time.perf_counter()
        exact = play(engine, setup, source_ids, actions)
        elapsed = time.perf_counter() - started
        again = play(engine, setup, source_ids, actions)
        print(f"\nExact schedule: {exact['result']} (computed in {elapsed:.2f} s)")
        print("Repeated run identical:", "yes" if again["curve"] == exact["curve"] else "NO")
        for text in exact["skipped"]:
            print("  NOT EXECUTED:", text)
        if exact["unplayed"]:
            print(f"  {exact['unplayed']} commands not played because the battle had ended")

        rng = random.Random(args.seed)
        plans = [wobble(actions, rng, args.seconds, args.tiles) for _ in range(args.variants)]
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            runs = list(executor.map(lambda plan: play(engine, setup, source_ids, plan), plans))

    print("\nTime     Video    Exact   Variants (minimum / median / maximum)")
    for seconds, video in attack["video_percent"]:
        values = sorted(percent_at(run["curve"], seconds) for run in runs)
        spread = f"{values[0]:3} / {values[len(values) // 2]:3} / {values[-1]:3} %" if values else "-"
        print(f"{seconds:5.1f} s  {video:3} %    {percent_at(exact['curve'], seconds):3} %    {spread}")

    everything = [exact, *runs]
    best = max(everything, key=lambda run: (run["result"]["stars"], run["result"]["destruction"]))
    if runs:
        stars = [run["result"]["stars"] for run in runs]
        print(f"\n{len(runs)} variants: " + ", ".join(f"{stars.count(number)}x {number} stars" for number in range(4)))
    print(f"Best run: {best['result']}")

    (args.out / "exact_replay.json").write_text(json.dumps(exact["recording"]), encoding="utf-8")
    (args.out / "best_replay.json").write_text(json.dumps(best["recording"]), encoding="utf-8")
    with open(args.out / "trajectories.jsonl", "w", encoding="utf-8") as file:
        for run in everything:
            file.write(json.dumps({key: run[key] for key in ("result", "curve", "skipped", "trajectory")}) + "\n")
    print(f"Saved in {args.out}: exact_replay.json and best_replay.json (playground), trajectories.jsonl")


if __name__ == "__main__":
    main()
