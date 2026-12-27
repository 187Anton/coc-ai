#!/usr/bin/env python3
"""Check the training environment before training.

1. Play the recorded attack through the environment, which only allows fixed time steps.
2. Repeat the same action list and compare the results.
3. Play perturbed and random games in parallel and report the throughput.
"""

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lalo_env import CELLS, MAP_SIZE, REPO, WAIT_TICKS, LaloEnv     # also adds attack/ to the import path
from base_file import load_base
from engine_live import Engine, ticks
from human_replay import EDITOR_OFFSET, ENGINE_KIND, find_source_id, wobble
from army_levels import apply_levels

DATA = REPO / "data"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def prepare(engine, base=None, defense=None, turn=0):
    """Load base, army and defense settings (paths relative to data/).

    The default is the base of the recorded attack. Editor exports contain their defense
    settings, so defense stays None. turn (0 to 7) rotates or mirrors the base."""
    if base is None:
        base, defense = "bases/meine_basis_video.json", "defenses/defense_video.json"
    layout, profiles = load_base(DATA / base, DATA / defense if defense else None)
    catalogue = engine.library.catalogue()
    army = apply_levels(load("armies/lalo_army.json"), load("armies/anton_levels.json"), catalogue)
    setup = engine.prepare(layout, army, th=19, mode="max", modifier="legend_three",
                           defense_profiles=profiles, turn=turn)
    return setup, catalogue


def human_orders(env, catalogue, attack):
    """Translate recorded commands into (time, card, cell)."""
    orders = []
    for action in attack:
        kind = ENGINE_KIND.get(action["kind"], action["kind"])
        source = find_source_id(env.setup["army"], catalogue, action["kind"], action["name"])
        card = env.card_index[kind, source]
        cell = 0
        if kind != "hero_ability":
            x, y = action["x"] + EDITOR_OFFSET, action["y"] + EDITOR_OFFSET
            rows, columns = np.divmod(np.arange(CELLS), MAP_SIZE)
            distance = np.hypot(columns - x, rows - y)
            distance[~env.cell_mask(card)] = np.inf
            cell = int(distance.argmin())
        orders.append((action["time"], card, cell))
    return orders


def play_human(env, orders):
    """Play recorded orders and wait while the next one is not due."""
    env.reset()
    pending, skipped, total = list(orders), [], 0.0
    while not env.done:
        if pending and env.battle.tick >= ticks(pending[0][0]) - WAIT_TICKS[0] // 2:
            _, card, cell = pending.pop(0)
            if not env.card_mask()[card]:
                skipped.append(env.cards[card]["name"])      # for example an ability of a dead hero
                continue
        else:
            gap = ticks(pending[0][0]) - env.battle.tick if pending else WAIT_TICKS[1]
            card, cell = (1 if gap >= WAIT_TICKS[1] else 0), 0
        _, reward, _, info = env.step((card, cell))
        total += reward
    return {**info, "reward": round(total, 2), "steps": len(env.actions), "actions": list(env.actions),
            "skipped": skipped, "rejected": list(env.rejected)}


def play_random(env, seed):
    """Play random legal actions as a baseline without learning."""
    rng = np.random.default_rng(seed)
    env.reset()
    while not env.done:
        # Mostly wait, otherwise everything is deployed within a few seconds.
        card = int(rng.integers(2)) if rng.random() < 0.7 else int(rng.choice(np.flatnonzero(env.card_mask())))
        cell = int(rng.choice(np.flatnonzero(env.cell_mask(card))))
        _, _, _, info = env.step((card, cell))
    return {**info, "steps": len(env.actions)}


def play_actions(env, actions):
    """Replay a stored action list."""
    env.reset()
    for action in actions:
        _, _, _, info = env.step(action)
    return info


def main():
    parser = argparse.ArgumentParser(description="Check the training environment")
    parser.add_argument("--variants", type=int, default=20, help="perturbed versions of the recorded attack")
    parser.add_argument("--random", type=int, default=20, help="random games")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=REPO / "results/training")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    attack = sorted(load("attacks/anton_video_attack.json")["actions"], key=lambda action: action["time"])

    with Engine(workers=args.workers) as engine:
        setup, catalogue = prepare(engine)
        env = LaloEnv(engine, setup)
        first = env.reset()
        print(f"\nObservation: {first['map'].shape[0]} maps of 50 x 50 cells and {len(first['numbers'])} numbers")
        print("Cards:", ", ".join(f"{card['name']} x{card['count']}" for card in env.cards[2:]))

        human = play_human(env, human_orders(env, catalogue, attack))
        print(f"\n1. Recorded attack in the environment: {human['stars']} stars, {human['destruction']} %, "
              f"{human['steps']} decisions")
        if human["skipped"] or human["rejected"]:
            print("   Not possible:", human["skipped"], "| rejected by the engine:", human["rejected"])

        again = play_actions(env, human["actions"])
        same = all(again[key] == human[key] for key in ("tick", "stars", "destruction"))
        print(f"2. Same action list again: {'identical' if same else 'DIFFERENT'}")
        env.close()

        rng = random.Random(1)
        orders = [human_orders(env, catalogue, wobble(attack, rng, 0.3, 1.0)) for _ in range(args.variants)]

        def run(job):
            worker_env = LaloEnv(engine, setup)
            try:
                kind, value = job
                return play_human(worker_env, value) if kind == "human" else play_random(worker_env, value)
            finally:
                worker_env.close()

        def batch(jobs):
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                results = list(executor.map(run, jobs))
            return results, time.perf_counter() - started

        varied, seconds = batch([("human", order) for order in orders])
        report("3. Recorded attack, perturbed", varied, seconds)
        chaos, seconds = batch([("random", seed) for seed in range(args.random)])
        report("4. Random play", chaos, seconds)

    with open(args.out / "human_variants.jsonl", "w", encoding="utf-8") as file:
        for result in [human, *varied]:
            file.write(json.dumps(result) + "\n")
    print(f"\nSaved: {args.out / 'human_variants.jsonl'}")


def report(title, results, seconds):
    """Print a short summary of several games."""
    if not results:
        return
    percent = sorted(result["destruction"] for result in results)
    stars = [result["stars"] for result in results]
    print(f"{title}: {len(results)} games, " + ", ".join(f"{stars.count(number)}x {number} stars" for number in range(4))
          + f", destruction {percent[0]} / {percent[len(percent) // 2]} / {percent[-1]} % (minimum / median / maximum)")
    print(f"   {seconds / len(results):.2f} s per game, {3600 * len(results) / seconds:.0f} games per hour")


if __name__ == "__main__":
    sys.exit(main())
