#!/usr/bin/env python3
# test_base.py - Wie gut spielt das gelernte Netz auf einer Basis, die es noch NIE gesehen hat?
#
# Das ist die ehrlichste Prüfung: Auf der Trainingsbasis könnte das Netz einfach alles auswendig
# wissen. Auf einer fremden Basis hilft Auswendiglernen nicht.
#
# Verglichen wird jeweils mit zufälligem Spielen. Ist das Netz auf der neuen Basis kaum besser als
# Zufall, hat es nur auswendig gelernt und braucht mehr verschiedene Basen.
#
# Aufruf im Codespace (erst, wenn learn.py fertig ist):
#     .venv/bin/python training/test_base.py

import argparse
import json
import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
from check_env import play_random, prepare
from engine_live import Engine
from lalo_env import REPO, LaloEnv
from policy import LaloNet


def play_net(env, net, seed, temperature):
    """Das Netz spielt einen Kampf. Gibt Ergebnis und Aufnahme zurück."""
    generator = torch.Generator().manual_seed(seed)
    observation = env.reset()
    while not env.done:
        observation, _, _, info = env.step(net.choose(observation, env, generator, temperature))
    return {**info, "recording": env.battle.recording()}


def play_all(engine, setup, workers, jobs):
    """Kämpfe parallel spielen. Jeder Job ist eine Funktion, die eine Umgebung bekommt."""
    envs = queue.Queue()
    for _ in range(workers):
        envs.put(LaloEnv(engine, setup))

    def run(job):
        env = envs.get()
        try:
            return job(env)
        finally:
            env.close()
            envs.put(env)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(run, jobs))


def report(name, games):
    percent = sorted(game["destruction"] for game in games)
    stars = [game["stars"] for game in games]
    print(f"  {name:8} {percent[0]:3} / {percent[len(percent) // 2]:3} / {percent[-1]:3} %   "
          + "  ".join(f"{stars.count(number)}x {number} Sterne" for number in range(4)), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Gelerntes Netz auf einer neuen Basis testen")
    parser.add_argument("--base", default="bases/base01.json", help="neue Basis (Pfad innerhalb von data/)")
    parser.add_argument("--defense", default=None,
                        help="nur für alte Dateien ohne Einstellungen: eigene Verteidigungs-Datei")
    parser.add_argument("--net", type=Path, default=REPO / "results/training/learn/net_best.pt")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="unter 1 = vorsichtiger, weniger Würfeln (0,7 wie beim Training)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=REPO / "results/training/test_base_replay.json")
    args = parser.parse_args()

    saved = torch.load(args.net)
    net = LaloNet(**saved["settings"])
    net.load_state_dict(saved["weights"])
    torch.set_num_threads(1)                             # die Prozessorkerne gehören den Kämpfen
    with Engine(workers=args.workers) as engine:
        bases = [("Trainingsbasis", prepare(engine)[0]), (f"Neue Basis {args.base}", prepare(engine, args.base, args.defense)[0])]
        print("\nProzent: schlechtester / mittlerer / bester Kampf")
        for title, setup in bases:
            env = LaloEnv(engine, setup)
            if (len(env.cards), len(env.channels)) != (net.settings["cards"], net.settings["channels"]):
                raise SystemExit("Das Netz wurde mit einer anderen Armee trainiert und passt hier nicht.")
            print(title)
            report("Zufall", play_all(engine, setup, args.workers,
                                      [lambda env, seed=seed: play_random(env, seed) for seed in range(args.games)]))
            games = play_all(engine, setup, args.workers,
                             [lambda env, seed=seed: play_net(env, net, seed, args.temperature) for seed in range(args.games)])
            report("Netz", games)
    # games enthält jetzt die Kämpfe auf der neuen Basis: den besten zum Ansehen speichern
    best = max(games, key=lambda game: (game["stars"], game["destruction"]))
    args.out.write_text(json.dumps(best["recording"]), encoding="utf-8")
    print(f"\nBester Kampf auf der neuen Basis: {args.out} (im Playground öffnen)")


if __name__ == "__main__":
    main()
