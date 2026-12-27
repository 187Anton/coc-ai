#!/usr/bin/env python3
# Checks the step mode of the engine with a short attack against the town hall 19 test base.
#
# Timing in ticks: queen and Dragon Duke together, both abilities together 1 s later, 4 balloon squads at
# 3 s. The state is observed every 8 ticks and printed every 2 s. The Playground is not needed.
#
# Usage (inside the engine environment):
#     cd /workspaces/clash-battle-engine
#     .tools/clash-playground-linux-venv/bin/python /workspaces/coc-ai/archive/step_test.py

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attack"))
from engine_live import ENGINE_DIR, Engine, ticks

LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"
ARMY = Path(__file__).resolve().parents[1] / "data/armies/lalo_army.json"
BALLOON = 4_000_005            # single balloon (member of a balloon squad)
OBSERVE_EVERY = 8              # ticks
PRINT_EVERY = ticks(2)


def find_entry(battle, scene) -> tuple[int, int]:
    """Return the last free cell when moving down from the middle of the upper edge."""
    buildings = [item for item in scene["objects"] if item["kind"] not in ("wall", "trap") and item["hitpoints"]]
    center_x = round(sum(item["x"] for item in buildings) / len(buildings))
    entry = (center_x, 0)
    for y in range(50):
        if not battle.can_deploy(center_x, y):
            break
        entry = (center_x, y)
    return entry


def balloon_status(state) -> tuple[int, int]:
    """Return (number of living balloons, sum of their health)."""
    balloons = [actor for actor in state.get("actors", []) if actor["data_id"] == BALLOON and actor["hp"] > 0]
    return len(balloons), sum(actor["hp"] for actor in balloons)


def main():
    layout = json.loads(LAYOUT.read_bytes())
    army = json.loads(ARMY.read_bytes())
    squad_id = army["squads"][0]["id"]

    started = time.perf_counter()
    with Engine(workers=1) as engine:
        print(f"Engine started in {time.perf_counter() - started:.1f} s")
        setup = engine.prepare(layout, army, th=19, mode="max")

        battle_started = time.perf_counter()
        steps = 0
        with engine.battle(setup) as battle:
            entry = find_entry(battle, setup["scene"])
            print(f"Entry: cell {entry}")

            # Tick 0: both heroes in the same tick
            battle.deploy("hero", "Archer Queen", *entry)
            battle.deploy("hero", "Dragon Duke", *entry)
            battle.step_to(ticks(1.0))
            # 1 s later: both abilities in the same tick
            battle.ability("Archer Queen")
            battle.ability("Dragon Duke")
            state = battle.step_to(ticks(3.0))
            # 3 s: 4 balloon squads side by side
            for offset in (-3, -1, 1, 3):
                x = min(49, max(0, entry[0] + offset))
                y = entry[1]
                while y > 0 and not battle.can_deploy(x, y):   # move outwards if blocked
                    y -= 1
                battle.deploy("squad", squad_id, x, y)
            state = battle.step_to(battle.tick + 1)
            if state["rejected"]:
                print(f"WARNING: {len(state['rejected'])} commands rejected")

            seen_ids = set()
            last_print, last_hp = battle.tick, balloon_status(state)[1]
            last_change_tick, last_destruction = battle.tick, state["destruction"]
            while not battle.finished():
                state = battle.step_to(battle.tick + OBSERVE_EVERY)
                steps += 1
                # Stop early when all balloons are dead and nothing was destroyed for 10 s
                if state["destruction"] != last_destruction:
                    last_change_tick, last_destruction = battle.tick, state["destruction"]
                if balloon_status(state)[0] == 0 and battle.tick - last_change_tick > ticks(10):
                    print(f"  {battle.tick / 62.5:6.1f} s: no further change, stopping")
                    break
                seen_ids |= {actor["data_id"] for actor in state.get("actors", [])}
                if battle.tick - last_print >= PRINT_EVERY or battle.finished():
                    alive, hp = balloon_status(state)
                    print(f"  {battle.tick / 62.5:6.1f} s: {state['destruction']:3} %, {state['stars']} stars, "
                          f"{alive:2} balloons alive, balloon health lost in 2 s: {max(0, last_hp - hp)}")
                    last_print, last_hp = battle.tick, hp

        elapsed = time.perf_counter() - battle_started
        print(f"\nEnd: {state['stars']} stars, {state['destruction']} % at tick {battle.tick}")
        print(f"Battle in step mode: {elapsed:.2f} s for {steps} observations "
              f"({elapsed / max(1, steps) * 1000:.1f} ms per step)")
        print(f"Observed unit ids: {sorted(seen_ids)}")


if __name__ == "__main__":
    main()
