#!/usr/bin/env python3
# human_replay.py - Spielt Antons echten 3-Sterne-Angriff (aus dem Video) in der Engine nach.
#
# WARUM? Bevor eine KI in der Engine lernt, müssen wir wissen: Verhält sich die Engine wie das
# echte Spiel? Der einfachste Test: dieselben Befehle zur selben Zeit am selben Ort geben und
# die Kurve "Zerstörung in Prozent" mit dem Video vergleichen.
#
# Das ist KEINE Strategie, sondern eine Messung. Deshalb stehen hier (und nur hier) feste
# Sekunden. Die spätere KI reagiert auf Ereignisse.
#
# Ablauf:
#   1. anton_video_attack.json lesen (jeder Befehl mit Zeit und Feld)
#   2. Lauf 0: genau so spielen, Kurve neben die Video-Kurve drucken
#   3. Varianten: Zeiten und Felder leicht verwackeln. Warum? Vom Video kann man nur auf etwa
#      0,1 s und 1 Feld genau ablesen. Wenn schon kleine Fehler das Ergebnis stark ändern, sagt
#      ein einzelner Lauf wenig, und wir brauchen die ganze Verteilung.
#   4. Alles speichern: Aufnahme zum Ansehen und die Läufe mit Zuständen (Trainingsdaten)
#
# Aufruf im Codespace:
#     cd /workspaces/coc-ai
#     /workspaces/clash-battle-engine/.tools/clash-playground-linux-venv/bin/python attack/human_replay.py

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from base_file import load_base
from engine_live import Engine, describe_defenses, ticks
from lalo_live import apply_levels

REPO = Path(__file__).resolve().parents[1]      # Hauptordner coc-ai (diese Datei liegt in coc-ai/attack)
DATA = REPO / "data"
EDITOR_OFFSET = 3        # Editor-Feld 0 ist Engine-Feld 3 (rundherum liegen 3 Felder Rand)
MAP_SIZE = 50            # Engine-Felder 0..49
# Zu welcher Gruppe im Engine-Katalog gehört welche Befehlsart?
GROUP_OF_KIND = {"unit": "units", "squad": "squads", "spell": "spells", "siege": "sieges"}
# Wie heißt die Befehlsart in der Engine? Normale Truppen heißen dort "troop".
ENGINE_KIND = {"unit": "troop"}
# Namen, die im Katalog anders heißen können: mehrere Schreibweisen nacheinander probieren
ALIASES = {"Totem Spell": ["Totem"], "Earthquake": ["Earth Quake"], "Overgrowth": ["Root"]}


def simple(name):
    """Name zum Vergleichen: klein und nur Buchstaben/Ziffern."""
    return "".join(char for char in str(name).lower() if char.isalnum())


def find_source_id(army, catalogue, kind, name):
    """Name aus der JSON-Datei -> ID, die die Engine erwartet. Sucht nur in DEINER Armee."""
    if kind in ("hero", "hero_ability"):
        return name                              # Helden werden in der Engine per Name angesprochen
    group = GROUP_OF_KIND[kind]
    names = {row["id"]: row["name"] for row in catalogue["groups"][group]}
    if kind == "siege":
        return army["sieges"][0]["id"]           # es gibt nur eine Belagerungsmaschine
    for candidate in [name, *ALIASES.get(name, [])]:
        for row in army[group]:
            if simple(candidate) in simple(names[row["id"]]):
                return row["id"]
    raise SystemExit(f"'{name}' ist nicht in der Armee. Vorhanden: {[names[row['id']] for row in army[group]]}")


def nearest_cell(battle, x, y):
    """Nächstes erlaubtes Absetzfeld zu (x, y). In der roten Zone darf man nichts absetzen."""
    cells = ((cx, cy) for cx in range(MAP_SIZE) for cy in range(MAP_SIZE) if battle.can_deploy(cx, cy))
    return min(cells, key=lambda cell: math.dist(cell, (x, y)))


def wobble(actions, rng, seconds, tiles):
    """Kopie der Befehle mit kleinen zufälligen Fehlern. Geschätzte Befehle wackeln doppelt so stark.
    Eine Fähigkeit bleibt immer NACH dem Absetzen ihres Helden."""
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
    """Kompakter Zustand für die Trainingsdaten: Was "sieht" die KI in diesem Moment?"""
    return {"tick": state["tick"], "stars": state["stars"], "destruction": state["destruction"],
            "buildings": {identity: hp for identity, (_, hp, _) in state["buildings"].items()},
            "actors": [[actor["data_id"], actor["team"], round(actor["x"], 1), round(actor["y"], 1), actor["hp"]]
                       for actor in state["actors"] if actor["hp"] > 0]}


def play(engine, setup, source_ids, actions, observe_every=ticks(1.0)):
    """Einen Kampf nach Zeitplan spielen. Gibt Ergebnis, Kurve, Verlauf und Aufnahme zurück."""
    curve, trajectory, skipped = [], [], []
    with engine.battle(setup) as battle:
        pending = list(actions)
        next_observation = 0
        while not battle.finished():
            # Alle Befehle einreihen, die jetzt fällig sind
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
                        if kind == "spell":        # Zauber dürfen überall hin, auch auf Gebäude
                            cell = tuple(min(MAP_SIZE - 1, max(0, round(value))) for value in (x, y))
                        else:
                            cell = nearest_cell(battle, x, y)
                        battle.deploy(ENGINE_KIND.get(kind, kind), source, *cell)
                        entry["cell"] = cell
                    done.append(entry)
                except Exception as error:         # noqa: BLE001  (Engine-Regel verletzt: melden, weiterspielen)
                    skipped.append(f"{action['time']:.1f} s {action['name']}: {error}")
            # Bis zum nächsten interessanten Moment rechnen: nächster Befehl oder nächste Beobachtung
            target = battle.tick + 1 if done else next_observation
            if pending:
                target = min(target, ticks(pending[0]["time"]))
            target = max(target, battle.tick + 1)
            before = battle.state
            state = battle.step_to(target)
            for command in state["rejected"]:
                # Die Engine prüft bei Helden nur, ob er sofort genau auf dem Feld steht. Steht er trotzdem
                # auf der Karte, war es ein Fehlalarm (am 22.12. beim Großen Wächter so gesehen).
                if any(actor["data_id"] == command["c"]["d"] and actor["team"] == 0 for actor in state["actors"]):
                    continue
                skipped.append(f"{battle.tick / 62.5:.1f} s von der Engine abgelehnt: {command}")
            if done:                               # Trainingsdaten: Zustand VOR der Aktion + Aktion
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
    """Zerstörung zum Zeitpunkt seconds (letzter bekannter Wert davor)."""
    return max((percent for moment, percent, _ in curve if moment <= seconds + 0.01), default=0)


def main():
    parser = argparse.ArgumentParser(description="Antons Video-Angriff in der Engine nachspielen")
    parser.add_argument("--attack", type=Path, default=DATA / "attacks/anton_video_attack.json")
    parser.add_argument("--layout", type=Path, default=DATA / "bases/meine_basis_video.json")
    parser.add_argument("--army", type=Path, default=DATA / "armies/lalo_army.json")
    parser.add_argument("--levels", type=Path, default=DATA / "armies/anton_levels.json")
    parser.add_argument("--defense", type=Path,
                        help="Verteidigungs-Datei. Nicht nötig bei Basen aus dem Editor (\"Für die KI speichern\")")
    parser.add_argument("--modifier", default="legend_three", help='"none" = ohne Legenden-Modifier')
    parser.add_argument("--variants", type=int, default=30, help="Anzahl verwackelter Läufe")
    parser.add_argument("--seconds", type=float, default=0.3, help="Zeitfehler pro Befehl (+/-)")
    parser.add_argument("--tiles", type=float, default=1.0, help="Ortsfehler pro Befehl in Feldern (+/-)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=REPO / "results/human_replay")
    args = parser.parse_args()
    if args.defense is None and args.layout.name == "meine_basis_video.json":
        args.defense = DATA / "defenses/defense_video.json"      # ältere Basis, Einstellungen liegen extra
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
        print("Verteidigung in der Simulation (bitte mit deiner echten Basis vergleichen):")
        for line in describe_defenses(setup["scene"]):
            print("  " + line)
        source_ids = {(action["kind"], action["name"]):
                      find_source_id(setup["army"], catalogue, action["kind"], action["name"]) for action in actions}

        # --- Lauf 0 zweimal: Die Engine muss zweimal exakt dasselbe liefern ---
        started = time.perf_counter()
        exact = play(engine, setup, source_ids, actions)
        elapsed = time.perf_counter() - started
        again = play(engine, setup, source_ids, actions)
        print(f"\nGenau nach Video: {exact['result']} (Rechenzeit {elapsed:.2f} s)")
        print("Wiederholung identisch:", "ja" if again["curve"] == exact["curve"] else "NEIN, bitte melden!")
        for text in exact["skipped"]:
            print("  NICHT AUSGEFÜHRT:", text)
        if exact["unplayed"]:
            print(f"  {exact['unplayed']} Befehle nicht mehr gespielt, der Kampf war vorher zu Ende")

        # --- Varianten ---
        rng = random.Random(args.seed)
        plans = [wobble(actions, rng, args.seconds, args.tiles) for _ in range(args.variants)]
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            runs = list(executor.map(lambda plan: play(engine, setup, source_ids, plan), plans))

    # --- Vergleich mit dem Video: Wo laufen die Kurven auseinander? ---
    print("\nZeit     Video   Lauf 0   Varianten (kleinste / mittlere / größte)")
    for seconds, video in attack["video_percent"]:
        values = sorted(percent_at(run["curve"], seconds) for run in runs)
        spread = f"{values[0]:3} / {values[len(values) // 2]:3} / {values[-1]:3} %" if values else "-"
        print(f"{seconds:5.1f} s  {video:3} %    {percent_at(exact['curve'], seconds):3} %    {spread}")

    everything = [exact, *runs]
    best = max(everything, key=lambda run: (run["result"]["stars"], run["result"]["destruction"]))
    if runs:
        stars = [run["result"]["stars"] for run in runs]
        print(f"\n{len(runs)} Varianten: " + ", ".join(f"{stars.count(number)}x {number} Sterne" for number in range(4)))
    print(f"Bester Lauf: {best['result']}")

    # --- Speichern ---
    (args.out / "exact_replay.json").write_text(json.dumps(exact["recording"]), encoding="utf-8")
    (args.out / "best_replay.json").write_text(json.dumps(best["recording"]), encoding="utf-8")
    with open(args.out / "trajectories.jsonl", "w", encoding="utf-8") as file:
        for run in everything:
            file.write(json.dumps({key: run[key] for key in ("result", "curve", "skipped", "trajectory")}) + "\n")
    print(f"Gespeichert in {args.out}: exact_replay.json und best_replay.json (im Playground öffnen), trajectories.jsonl")


if __name__ == "__main__":
    main()
