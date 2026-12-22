#!/usr/bin/env python3
# random_search.py - Phase 3, Aufgabe 3.2: Der erste "Planer".
#
# Idee in einem Satz:
#   Der Computer erfindet selbst viele Angriffspläne, simuliert jeden einzelnen
#   und behält den besten. Danach verbessert er den besten Plan Schritt für Schritt.
#
# Das ist schon eine (einfache) KI für den Angriff, und sie braucht KEIN Training:
# Die Engine ist unser "Weltmodell". Wer die Welt exakt nachrechnen kann, muss
# nicht raten, sondern kann einfach ausprobieren. Genau so funktioniert auch die
# spätere schnelle Suche (Phase 5), nur schlauer und schneller.
#
# Ablauf:
#   1. Szene holen (/api/scene): Wo stehen Gebäude? Daraus berechnen wir alle Felder,
#      auf denen man Truppen absetzen darf (alles außerhalb der "roten Zone").
#   2. Phase A "Zufall":      N zufällige Pläne erzeugen und simulieren.
#   3. Phase B "Verbessern":  den besten Plan leicht verändern (Punkt verschieben,
#      Zeit ändern, Truppen umverteilen). Ist die Änderung besser, wird sie behalten.
#      Fachwort: Hill Climbing ("Bergsteigen": immer nur bergauf).
#   4. Alle Ergebnisse in eine CSV schreiben, den besten Plan als JSON speichern.
#
# Voraussetzung: Playground läuft (tools/village-viewer/run_linux.sh in eigenem Terminal).
# Aufruf im Engine-Ordner:
#     cd /workspaces/clash-battle-engine
#     python3 /workspaces/coc-ai/archive/random_search.py
#     python3 /workspaces/coc-ai/archive/random_search.py --random 60 --improve 60 --workers 2
#
# Wie lange dauert das? Etwa 1,5 s pro Simulation geteilt durch die Zahl der Worker.
# Standard: 40 + 40 Simulationen mit 2 Workern = etwa 1 Minute.

import argparse
import copy
import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Unser eigenes Modul aus Aufgabe 3.1 (liegt im selben Ordner wie diese Datei)
from simulator import DEFAULT_LAYOUT, DEFAULT_SERVER, post, run_battle, score

# ---------------------------------------------------------------------------
# Einstellungen
# ---------------------------------------------------------------------------

MAP_SIZE = 50            # Die Karte hat 50 x 50 Felder (Prüfung in local_replay.py)
LAST_DEPLOY_SECOND = 60  # Wir setzen nur in der ersten Minute ab (Suchraum klein halten)

BALLOON = 4_000_005
# Die Armee: Truppen-ID -> (Level, Anzahl). Hier kannst du später deine echte Armee eintragen.
# Ballons Level 10 haben in Phase 2b funktioniert. 30 Stück = 150 Platz.
ARMY = {BALLOON: (10, 30)}
GROUPS = 4               # In wie viele Gruppen die Armee aufgeteilt wird (= Anzahl Absetzpunkte)


# ---------------------------------------------------------------------------
# 1. Erlaubte Absetzfelder
# ---------------------------------------------------------------------------

def deploy_cells(layout: dict, th: int, mode: str, server: str) -> list[tuple[int, int]]:
    """Alle Felder (x, y), auf denen man absetzen darf.

    Die Regel steht in der Engine (attack_plan.py, deployable): Ein Feld ist gesperrt,
    wenn es in einem Gebäude liegt ODER direkt daneben (1 Feld Rand rundherum).
    Wir holen uns die Gebäude über /api/scene und wenden dieselbe Regel an.
    """
    scene = post(server, "/api/scene", {"th": th, "mode": mode, "document": layout})
    blockers = [item for item in scene["objects"] if item["blocksDeployment"]]

    def is_free(x: int, y: int) -> bool:
        # Die Engine prüft die Feldmitte, also x + 0,5 und y + 0,5
        center_x, center_y = x + 0.5, y + 0.5
        for item in blockers:
            width = item["width"] or 1
            height = item["height"] or 1
            if (item["x"] - 1 <= center_x < item["x"] + width + 1
                    and item["y"] - 1 <= center_y < item["y"] + height + 1):
                return False
        return True

    cells = [(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE) if is_free(x, y)]
    # Nur Felder nahe an der Basis sind sinnvoll. Ganz außen am Kartenrand laufen
    # Truppen nur unnötig lange. Wir behalten Felder, die höchstens 3 Felder von einem
    # gesperrten Feld entfernt sind (= am Rand der roten Zone).
    blocked = {(x, y) for x in range(MAP_SIZE) for y in range(MAP_SIZE)} - set(cells)
    near_base = [(x, y) for x, y in cells
                 if any((x + dx, y + dy) in blocked for dx in range(-3, 4) for dy in range(-3, 4))]
    return near_base or cells


# ---------------------------------------------------------------------------
# 2. Pläne erzeugen und verändern
# ---------------------------------------------------------------------------
# Ein Plan ist eine Liste von Gruppen. Jede Gruppe:
#   {"source_id": Truppen-ID, "count": Anzahl, "x": .., "y": .., "second": ..}
# Das ist fast genau das Format der "orders" für die Engine.

def split_count(total: int, parts: int, rng: random.Random) -> list[int]:
    """Eine Anzahl zufällig auf mehrere Gruppen verteilen, jede Gruppe mindestens 1."""
    parts = min(parts, total)
    # Zufällige Trennstellen zwischen 1 und total-1 ziehen, dann Abstände nehmen
    cuts = sorted(rng.sample(range(1, total), parts - 1))
    bounds = [0] + cuts + [total]
    return [bounds[index + 1] - bounds[index] for index in range(parts)]


def random_plan(cells: list, rng: random.Random) -> list[dict]:
    """Einen komplett zufälligen Plan bauen."""
    plan = []
    for source_id, (_level, total) in ARMY.items():
        for count in split_count(total, GROUPS, rng):
            x, y = rng.choice(cells)
            plan.append({"source_id": source_id, "count": count, "x": x, "y": y,
                         "second": rng.randint(1, LAST_DEPLOY_SECOND)})
    return plan


def mutate(plan: list[dict], cells: list, rng: random.Random) -> list[dict]:
    """Eine kleine Änderung an einem Plan. Der alte Plan bleibt unverändert (deepcopy)."""
    new_plan = copy.deepcopy(plan)
    group = rng.choice(new_plan)
    change = rng.choice(("move", "time", "shift_troops"))
    if change == "move":
        # Punkt zu einem nahen erlaubten Feld verschieben (höchstens 4 Felder weit)
        nearby = [(x, y) for x, y in cells if abs(x - group["x"]) <= 4 and abs(y - group["y"]) <= 4]
        group["x"], group["y"] = rng.choice(nearby or cells)
    elif change == "time":
        # Zeitpunkt um bis zu 5 Sekunden verschieben, aber im erlaubten Bereich bleiben
        group["second"] = min(LAST_DEPLOY_SECOND, max(1, group["second"] + rng.randint(-5, 5)))
    else:
        # Eine Truppe von dieser Gruppe in eine andere Gruppe derselben Truppenart schieben
        others = [other for other in new_plan if other is not group and other["source_id"] == group["source_id"]]
        if others and group["count"] > 1:
            group["count"] -= 1
            rng.choice(others)["count"] += 1
    return new_plan


def composition_for_army() -> dict:
    """Die Armee im Format 2 der Engine."""
    units = [{"id": source_id, "level": level, "count": count} for source_id, (level, count) in ARMY.items()]
    return {"format_version": 2, "units": units, "spells": [], "sieges": [], "squads": [], "heroes": []}


def to_orders(plan: list[dict]) -> list[dict]:
    """Plan -> Absetzbefehle für die Engine (zeitlich sortiert)."""
    return [{"kind": "troop", **group} for group in sorted(plan, key=lambda group: group["second"])]


# ---------------------------------------------------------------------------
# 3. Suche
# ---------------------------------------------------------------------------

def evaluate_many(plans, layout, args):
    """Mehrere Pläne gleichzeitig simulieren (der Playground hat mehrere Worker)."""
    composition = composition_for_army()

    def evaluate(plan):
        result = run_battle(layout, composition, to_orders(plan), th=args.th, mode=args.mode, server=args.server)
        return plan, result

    # ThreadPoolExecutor schickt bis zu "workers" Anfragen gleichzeitig ab
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return list(pool.map(evaluate, plans))


def main():
    parser = argparse.ArgumentParser(description="Zufallssuche + Verbessern für einen Angriffsplan")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--th", type=int, default=19)
    parser.add_argument("--mode", default="minimum", help="Verteidigung: minimum oder max")
    parser.add_argument("--random", type=int, default=40, help="Anzahl zufälliger Pläne (Phase A)")
    parser.add_argument("--improve", type=int, default=40, help="Anzahl Verbesserungsversuche (Phase B)")
    parser.add_argument("--workers", type=int, default=2, help="gleichzeitige Simulationen")
    parser.add_argument("--seed", type=int, default=1, help="Zufallsstartwert: gleicher Wert = gleiche Suche")
    parser.add_argument("--out", type=Path, default=Path("search_results"))
    args = parser.parse_args()

    rng = random.Random(args.seed)   # eigener Zufallsgenerator -> Suche ist wiederholbar
    layout = json.loads(args.layout.read_bytes())
    args.out.mkdir(exist_ok=True)
    cells = deploy_cells(layout, args.th, args.mode, args.server)
    print(f"{len(cells)} erlaubte Absetzfelder am Rand der Basis gefunden.")

    history = []          # jede Simulation: (Phase, Nummer, Plan, Ergebnis)
    started = time.perf_counter()

    # --- Phase A: Zufall -------------------------------------------------
    plans = [random_plan(cells, rng) for _ in range(args.random)]
    for number, (plan, result) in enumerate(evaluate_many(plans, layout, args), 1):
        history.append(("zufall", number, plan, result))
    valid = [(plan, result) for _, _, plan, result in history if result is not None]
    if not valid:
        print("Keine einzige Simulation hat geklappt. Fehlermeldungen oben lesen.")
        return
    best_plan, best_result = max(valid, key=lambda item: score(item[1]))
    print(f"Nach Phase A: bester Score {score(best_result):.0f} "
          f"({best_result.stars} Sterne, {best_result.destruction} %)")

    # --- Phase B: Verbessern (immer "workers" Varianten auf einmal) ------
    attempts = 0
    while attempts < args.improve:
        batch = [mutate(best_plan, cells, rng) for _ in range(min(args.workers, args.improve - attempts))]
        for plan, result in evaluate_many(batch, layout, args):
            attempts += 1
            history.append(("verbessern", attempts, plan, result))
            # ">" statt ">=": nur echte Verbesserungen übernehmen
            if result is not None and score(result) > score(best_result):
                best_plan, best_result = plan, result
                print(f"  Versuch {attempts}: neuer Bestwert {score(result):.0f} "
                      f"({result.stars} Sterne, {result.destruction} %)")

    elapsed = time.perf_counter() - started

    # --- Ergebnisse speichern -------------------------------------------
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

    print(f"\nFertig: {len(history)} Simulationen in {elapsed:.0f} s "
          f"({elapsed / len(history):.2f} s pro Simulation im Schnitt).")
    print(f"Bester Plan: {best_result.stars} Sterne, {best_result.destruction} %, Score {score(best_result):.0f}")
    for order in to_orders(best_plan):
        print(f"  Sekunde {order['second']:>2}: {order['count']:>2}x Truppe {order['source_id']} bei ({order['x']}, {order['y']})")
    print(f"Alle Ergebnisse: {args.out / 'history.csv'}, bester Plan: {args.out / 'best_plan.json'}")


if __name__ == "__main__":
    main()
