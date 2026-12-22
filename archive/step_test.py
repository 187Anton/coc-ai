#!/usr/bin/env python3
# step_test.py - Prüft, ob der Schritt-Modus der Engine bei dir im Codespace läuft.
#
# Was getestet wird:
#   1. Startet die Engine direkt aus Python (der Playground muss dafür NICHT laufen).
#   2. Baut deine Lalo-Armee (lalo_army.json) gegen die Rathaus-19-Testbasis.
#   3. Spielt einen kleinen Angriff mit genauem Timing in Ticks:
#        - Königin + Drachenfürst im SELBEN Tick
#        - Riesenpfeil und Raketenrucksack im SELBEN Tick, 1 s später
#        - 4 Ballon-Squads 3 s später
#   4. Beobachtet alle 8 Ticks (0,128 s) den Zustand und gibt alle 2 s aus:
#      Prozent, wie viele Ballons leben, wie viel Leben die Ballons in den letzten
#      2 s verloren haben. Genau dieses Signal braucht später die Regel für den Wälzer.
#   5. Misst, wie lange der ganze Kampf im Schritt-Modus dauert.
#
# Aufruf (Playground in Terminal 1 bitte vorher mit Strg+C beenden, das spart CPU):
#     cd /workspaces/clash-battle-engine
#     .tools/clash-playground-linux-venv/bin/python /workspaces/coc-ai/archive/step_test.py

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attack"))   # dort liegt engine_live.py
from engine_live import ENGINE_DIR, Engine, ticks

LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"
ARMY = Path(__file__).resolve().parents[1] / "data/armies/lalo_army.json"
BALLOON = 4_000_005            # einzelner Ballon (Mitglied der Ballon-Squads)
OBSERVE_EVERY = 8              # alle 8 Ticks hinschauen
PRINT_EVERY = ticks(2)         # alle 2 s eine Zeile ausgeben


def find_entry(battle, scene) -> tuple[int, int]:
    """Einstiegspunkt oben: von der Mitte des oberen Randes nach unten laufen,
    bis das nächste Feld gesperrt ist. Das letzte freie Feld nehmen."""
    buildings = [item for item in scene["objects"] if item["kind"] not in ("wall", "trap") and item["hitpoints"]]
    center_x = round(sum(item["x"] for item in buildings) / len(buildings))
    entry = (center_x, 0)
    for y in range(50):
        if not battle.can_deploy(center_x, y):
            break
        entry = (center_x, y)
    return entry


def balloon_status(state) -> tuple[int, int]:
    """(Anzahl lebender Ballons, Summe ihrer Lebenspunkte)."""
    balloons = [actor for actor in state.get("actors", []) if actor["data_id"] == BALLOON and actor["hp"] > 0]
    return len(balloons), sum(actor["hp"] for actor in balloons)


def main():
    layout = json.loads(LAYOUT.read_bytes())
    army = json.loads(ARMY.read_bytes())
    squad_id = army["squads"][0]["id"]

    started = time.perf_counter()
    with Engine(workers=1) as engine:
        print(f"Engine gestartet in {time.perf_counter() - started:.1f} s")
        setup = engine.prepare(layout, army, th=19, mode="max")

        battle_started = time.perf_counter()
        steps = 0
        with engine.battle(setup) as battle:
            entry = find_entry(battle, setup["scene"])
            print(f"Einstieg: Feld {entry}")

            # Tick 0: beide Helden im selben Tick
            battle.deploy("hero", "Archer Queen", *entry)
            battle.deploy("hero", "Dragon Duke", *entry)
            battle.step_to(ticks(1.0))
            # 1 s später: beide Fähigkeiten im selben Tick
            battle.ability("Archer Queen")
            battle.ability("Dragon Duke")
            state = battle.step_to(ticks(3.0))
            # 3 s: 4 Ballon-Squads nebeneinander
            for offset in (-3, -1, 1, 3):
                x = min(49, max(0, entry[0] + offset))
                y = entry[1]
                while y > 0 and not battle.can_deploy(x, y):   # falls gesperrt: weiter nach außen
                    y -= 1
                battle.deploy("squad", squad_id, x, y)
            state = battle.step_to(battle.tick + 1)
            if state["rejected"]:
                print(f"ACHTUNG: {len(state['rejected'])} Befehle abgelehnt")

            # Kampf laufen lassen und beobachten
            seen_ids = set()
            last_print, last_hp = battle.tick, balloon_status(state)[1]
            last_change_tick, last_destruction = battle.tick, state["destruction"]
            while not battle.finished():
                state = battle.step_to(battle.tick + OBSERVE_EVERY)
                steps += 1
                # Früher aufhören: Alle Ballons tot und seit 10 s keine neue Zerstörung?
                # Dann passiert nichts mehr. Spart viel Rechenzeit (wichtig für die Suche).
                if state["destruction"] != last_destruction:
                    last_change_tick, last_destruction = battle.tick, state["destruction"]
                if balloon_status(state)[0] == 0 and battle.tick - last_change_tick > ticks(10):
                    print(f"  {battle.tick / 62.5:6.1f} s: nichts passiert mehr, Abbruch")
                    break
                seen_ids |= {actor["data_id"] for actor in state.get("actors", [])}
                if battle.tick - last_print >= PRINT_EVERY or battle.finished():
                    alive, hp = balloon_status(state)
                    print(f"  {battle.tick / 62.5:6.1f} s: {state['destruction']:3} %, {state['stars']} Sterne, "
                          f"{alive:2} Ballons leben, Ballon-Leben verloren in 2 s: {max(0, last_hp - hp)}")
                    last_print, last_hp = battle.tick, hp

        elapsed = time.perf_counter() - battle_started
        print(f"\nEnde: {state['stars']} Sterne, {state['destruction']} % bei Tick {battle.tick}")
        print(f"Kampf im Schritt-Modus: {elapsed:.2f} s für {steps} Beobachtungen "
              f"({elapsed / max(1, steps) * 1000:.1f} ms pro Schritt)")
        print(f"Gesehene Einheiten-IDs: {sorted(seen_ids)}")


if __name__ == "__main__":
    main()
