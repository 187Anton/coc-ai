#!/usr/bin/env python3
# check_env.py - Prüft die Trainingsumgebung, BEVOR eine KI darin lernt.
#
# Drei Fragen:
#   1. Kommt Antons Video-Angriff auch durch die Umgebung gut an? (direkt in der Engine: 92 %)
#      Die Umgebung erlaubt nur Zeitschritte von 0,1 s bis 1 s. Ginge dabei viel verloren, könnte
#      die KI seinen Angriff gar nicht nachmachen.
#   2. Ergibt dieselbe Aktionsliste wieder genau denselben Kampf? (nötig, um Kämpfe klein zu speichern)
#   3. Hält die Umgebung zufälliges Spielen aus, und wie viele Kämpfe schaffen wir pro Stunde?
#
# Aufruf im Codespace:
#     cd /workspaces/coc-ai
#     bash training/setup.sh                      # nur beim ersten Mal
#     .venv/bin/python training/check_env.py

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from lalo_env import CELLS, MAP_SIZE, REPO, WAIT_TICKS, LaloEnv     # setzt auch den Pfad zu attack/
from base_file import load_base
from engine_live import Engine, ticks
from human_replay import EDITOR_OFFSET, ENGINE_KIND, find_source_id, wobble
from army_levels import apply_levels

DATA = REPO / "data"


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def prepare(engine, base=None, defense=None, turn=0):
    """Basis, Armee und Verteidigung laden (Pfade innerhalb von data/).

    Ohne Angabe: die Basis aus Antons Video. Dateien aus dem Layout-Editor bringen ihre
    Verteidigungs-Einstellungen selbst mit, dann bleibt defense leer. turn (0 bis 7) dreht die Basis."""
    if base is None:
        base, defense = "bases/meine_basis_video.json", "defenses/defense_video.json"
    layout, profiles = load_base(DATA / base, DATA / defense if defense else None)
    catalogue = engine.library.catalogue()
    army = apply_levels(load("armies/lalo_army.json"), load("armies/anton_levels.json"), catalogue)
    setup = engine.prepare(layout, army, th=19, mode="max", modifier="legend_three",
                           defense_profiles=profiles, turn=turn)
    return setup, catalogue


def human_orders(env, catalogue, attack):
    """Antons Befehle in die Sprache der Umgebung übersetzen: Karte + Feld."""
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
            distance[~env.cell_mask(card)] = np.inf          # nur erlaubte Felder
            cell = int(distance.argmin())
        orders.append((action["time"], card, cell))
    return orders


def play_human(env, orders):
    """Antons Angriff spielen. Ist der nächste Befehl noch nicht fällig, wird gewartet."""
    env.reset()
    pending, skipped, total = list(orders), [], 0.0
    while not env.done:
        if pending and env.battle.tick >= ticks(pending[0][0]) - WAIT_TICKS[0] // 2:
            _, card, cell = pending.pop(0)
            if not env.card_mask()[card]:
                skipped.append(env.cards[card]["name"])      # z. B. Fähigkeit, aber der Held ist schon tot
                continue
        else:
            gap = ticks(pending[0][0]) - env.battle.tick if pending else WAIT_TICKS[1]
            card, cell = (1 if gap >= WAIT_TICKS[1] else 0), 0
        _, reward, _, info = env.step((card, cell))
        total += reward
    return {**info, "reward": round(total, 2), "steps": len(env.actions), "actions": list(env.actions),
            "skipped": skipped, "rejected": list(env.rejected)}


def play_random(env, seed):
    """Völlig zufällig spielen (nur erlaubte Aktionen). So "gut" ist eine KI, die noch nichts gelernt hat."""
    rng = np.random.default_rng(seed)
    env.reset()
    while not env.done:
        # Meistens warten, sonst wäre nach wenigen Sekunden alles gesetzt
        card = int(rng.integers(2)) if rng.random() < 0.7 else int(rng.choice(np.flatnonzero(env.card_mask())))
        cell = int(rng.choice(np.flatnonzero(env.cell_mask(card))))
        _, _, _, info = env.step((card, cell))
    return {**info, "steps": len(env.actions)}


def play_actions(env, actions):
    """Eine gespeicherte Aktionsliste noch einmal spielen."""
    env.reset()
    for action in actions:
        _, _, _, info = env.step(action)
    return info


def main():
    parser = argparse.ArgumentParser(description="Trainingsumgebung prüfen")
    parser.add_argument("--variants", type=int, default=20, help="leicht veränderte Fassungen von Antons Angriff")
    parser.add_argument("--random", type=int, default=20, help="zufällige Kämpfe")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=REPO / "results/training")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    attack = sorted(load("attacks/anton_video_attack.json")["actions"], key=lambda action: action["time"])

    with Engine(workers=args.workers) as engine:
        setup, catalogue = prepare(engine)
        env = LaloEnv(engine, setup)
        first = env.reset()
        print(f"\nBeobachtung: {first['map'].shape[0]} Ebenen zu 50 x 50 Feldern und {len(first['numbers'])} Zahlen")
        print("Karten:", ", ".join(f"{card['name']} x{card['count']}" for card in env.cards[2:]))

        # --- 1. Antons Angriff ---
        human = play_human(env, human_orders(env, catalogue, attack))
        print(f"\n1. Antons Angriff in der Umgebung: {human['stars']} Sterne, {human['destruction']} % "
              f"(direkt in der Engine: 2 Sterne, 92 %), {human['steps']} Entscheidungen")
        if human["skipped"] or human["rejected"]:
            print("   Nicht möglich:", human["skipped"], "| von der Engine abgelehnt:", human["rejected"])

        # --- 2. Wiederholung ---
        again = play_actions(env, human["actions"])
        same = all(again[key] == human[key] for key in ("tick", "stars", "destruction"))
        print(f"2. Dieselbe Aktionsliste noch einmal: {'gleich' if same else 'ANDERS, bitte melden!'}")
        env.close()

        # --- 3. Viele Kämpfe parallel ---
        rng = random.Random(1)
        orders = [human_orders(env, catalogue, wobble(attack, rng, 0.3, 1.0)) for _ in range(args.variants)]

        def run(job):
            worker_env = LaloEnv(engine, setup)          # jeder Kampf bekommt seine eigene Umgebung
            try:
                kind, value = job
                return play_human(worker_env, value) if kind == "human" else play_random(worker_env, value)
            finally:
                worker_env.close()                       # Worker immer zurückgeben, auch bei Fehlern

        def batch(jobs):
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                results = list(executor.map(run, jobs))
            return results, time.perf_counter() - started

        varied, seconds = batch([("human", order) for order in orders])
        report("3. Antons Angriff, leicht verändert", varied, seconds)
        chaos, seconds = batch([("random", seed) for seed in range(args.random)])
        report("4. Zufällig gespielt", chaos, seconds)

    with open(args.out / "human_variants.jsonl", "w", encoding="utf-8") as file:
        for result in [human, *varied]:
            file.write(json.dumps(result) + "\n")
    print(f"\nGespeichert: {args.out / 'human_variants.jsonl'}")


def report(title, results, seconds):
    """Kurze Zusammenfassung mehrerer Kämpfe."""
    if not results:
        return
    percent = sorted(result["destruction"] for result in results)
    stars = [result["stars"] for result in results]
    print(f"{title}: {len(results)} Kämpfe, " + ", ".join(f"{stars.count(number)}x {number} Sterne" for number in range(4))
          + f", Prozent {percent[0]} / {percent[len(percent) // 2]} / {percent[-1]} (kleinste / mittlere / größte)")
    print(f"   {seconds / len(results):.2f} s pro Kampf, das sind {3600 * len(results) / seconds:.0f} Kämpfe pro Stunde")


if __name__ == "__main__":
    sys.exit(main())
