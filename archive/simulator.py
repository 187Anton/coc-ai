#!/usr/bin/env python3
# simulator.py - Phase 3, Aufgabe 3.1: Einen Angriff simulieren und bewerten.
#
# Was diese Datei macht:
#   1. run_battle(...)  schickt einen Angriff an den Playground (/api/inference)
#                       und gibt ein BattleResult zurück (Sterne, %, Zeit, Dauer).
#   2. score(...)       macht aus einem BattleResult EINE Zahl, mit derselben
#                       Rangfolge wie im Spiel: Sterne > Prozent > Zeit.
#   3. Testblock unten  rechnet denselben Angriff 3-mal und prüft, ob die Engine
#                       deterministisch ist, und wie lange eine Simulation dauert.
#
# Voraussetzung: Der Playground läuft im Codespace in einem ZWEITEN Terminal:
#     cd /workspaces/clash-battle-engine
#     tools/village-viewer/run_linux.sh
# (warten, bis er auf Port 8788 lauscht)
#
# Aufruf in einem anderen Terminal (im Engine-Ordner, weil die Basis-Datei dort liegt):
#     cd /workspaces/clash-battle-engine
#     python3 /workspaces/coc-ai/archive/simulator.py
#     python3 /workspaces/coc-ai/archive/simulator.py --mode max      # volle Verteidigung
#
# Wichtige Erkenntnisse aus dem Engine-Code (tools/village-viewer/):
#   - attack_plan.py: TICK_MS = 16  -> 1 Tick = 16 ms -> 62,5 Ticks pro Sekunde.
#                     BATTLE_SECONDS = 180 -> ein Kampf dauert 3 Minuten.
#   - local_replay.py: Sobald man "orders" schickt, rechnet die Engine IMMER die
#     vollen 180 Sekunden. "finalTick" ist deshalb immer 11250 und sagt NICHTS
#     darüber, wann der Angriff fertig war! Die echte Zeit holen wir uns deshalb
#     aus den Sekunden-Schnappschüssen ("frames"): In welcher Sekunde wurde das
#     letzte Gebäude zerstört?
#   - local_replay.py: Das Ergebnis enthält außerdem "simulationMicroseconds",
#     die reine Rechenzeit der Engine (ohne HTTP und JSON drumherum).

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# ---------------------------------------------------------------------------
# Konstanten
# ---------------------------------------------------------------------------

DEFAULT_SERVER = "http://127.0.0.1:8788"   # Adresse des Playgrounds
TICK_MS = 16                               # Länge eines Ticks in Millisekunden (attack_plan.py)
TICKS_PER_SECOND = 1000 / TICK_MS          # = 62,5
BATTLE_SECONDS = 180                       # Kampfdauer im Spiel (attack_plan.py)

# Gewichte für die Bewertung (Erklärung in phase3-anleitung.md, Abschnitt 3)
STAR_WEIGHT = 10_000          # 1 Stern mehr schlägt jeden Prozent-Vorsprung (max. 100 * 100)
DESTRUCTION_WEIGHT = 100      # 1 % mehr schlägt jeden Zeitvorteil (max. 99)
MAX_TIME_BONUS = 99           # Zeitbonus liegt zwischen 0 und 99

# Truppen-IDs für den Testangriff (aus deiner tables.txt)
BALLOON = 4_000_005
# Engine-Ordner im Codespace. Mit festem Pfad klappt der Aufruf aus jedem Ordner.
ENGINE_DIR = Path("/workspaces/clash-battle-engine")
# Eine Rathaus-19-Basis, die mit der Engine mitkommt
DEFAULT_LAYOUT = ENGINE_DIR / "examples/villages/th19-7def0011b94c5d93.json"


# ---------------------------------------------------------------------------
# Datentyp für ein Ergebnis
# ---------------------------------------------------------------------------

@dataclass
class BattleResult:
    """Alles, was wir über einen simulierten Angriff wissen wollen."""
    stars: int                      # 0 bis 3
    destruction: int                # Zerstörung in Prozent, 0 bis 100
    final_tick: int                 # letzter gerechneter Tick (bei uns immer 11250, siehe oben)
    finish_second: float | None     # Sekunde, in der das letzte Gebäude fiel (None = nichts zerstört)
    engine_seconds: float           # reine Rechenzeit der Engine
    wall_seconds: float             # gesamte Dauer des Aufrufs inkl. HTTP und JSON


# ---------------------------------------------------------------------------
# Kommunikation mit dem Playground
# ---------------------------------------------------------------------------

def post(server: str, endpoint: str, payload: dict) -> dict:
    """Eine JSON-Anfrage an den Playground schicken und die JSON-Antwort zurückgeben."""
    # Das Python-Dict wird zu JSON-Text und dann zu Bytes, weil HTTP Bytes überträgt.
    body = json.dumps(payload).encode("utf-8")
    # Request bündelt Adresse, Inhalt und Kopfzeilen. Mit Inhalt wird es automatisch ein POST.
    request = Request(server.rstrip("/") + endpoint, body,
                      headers={"Content-Type": "application/json", "Accept-Language": "de"})
    # timeout: nach 300 s aufgeben, falls die Engine hängt.
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def last_destruction_second(frames: list) -> float | None:
    """Findet die Sekunde, in der zum letzten Mal ein Gebäude zerstört wurde.

    frames kommt aus der Antwort der Engine, ein Eintrag pro Sekunde:
        {"tick": 625, "health": [[placement, hp, max_hp], ...]}
    Ein Gebäude gilt als zerstört, wenn hp == 0 ist.

    Hinweis: Mauern zählen hier mit. Wenn Truppen am Ende nur noch Mauern
    kaputt machen, wirkt der Angriff "langsamer". Für den Anfang reicht das,
    in Aufgabe 3.2 können wir Mauern herausfiltern.
    """
    finish_tick = None              # noch nichts gefunden
    previous_destroyed = 0          # wie viele Gebäude im vorherigen Frame zerstört waren
    for frame in frames:
        # Zählen, wie viele Gebäude in diesem Frame 0 Lebenspunkte haben
        destroyed = sum(1 for _placement, hp, _max_hp in frame["health"] if hp == 0)
        if destroyed > previous_destroyed:
            # In dieser Sekunde ist mindestens ein Gebäude neu gefallen -> merken
            finish_tick = frame["tick"]
        previous_destroyed = destroyed
    if finish_tick is None:
        return None
    return finish_tick / TICKS_PER_SECOND   # Ticks in Sekunden umrechnen


def run_battle(layout: dict, composition: dict, orders: list, th: int = 19, mode: str = "max",
               server: str = DEFAULT_SERVER) -> BattleResult | None:
    """Einen Angriff simulieren.

    layout       Basis als Dict (Inhalt einer examples/villages/*.json)
    composition  Armee im Format 2 der Engine (units, spells, sieges, squads, heroes)
    orders       Absetzbefehle: [{"kind", "source_id", "count", "x", "y", "second"}, ...]
    th           Rathaus-Level des Angreifers
    mode         Stärke der Verteidigung: "max", "minimum", ...
    Gibt None zurück, wenn der Server den Angriff ablehnt (z. B. Feld blockiert).
    """
    payload = {
        "th": th,
        "mode": mode,
        "document": layout,
        "composition": composition,
        "orders": orders,
        # "timeline" = ein Schnappschuss pro Sekunde. Den brauchen wir für die Zeit.
        # ("none" wäre schneller, liefert aber keine Zeit. Das messen wir in 3.4.)
        "snapshots": "timeline",
    }
    start = time.perf_counter()     # Stoppuhr starten (perf_counter = genaueste Uhr in Python)
    try:
        response = post(server, "/api/inference", payload)
    except HTTPError as error:
        # Der Server hat geantwortet, aber mit Fehler (400 = ungültige Eingabe, 503 = Engine-Problem)
        message = error.read().decode("utf-8", errors="replace")
        print(f"  Server lehnt den Angriff ab (HTTP {error.code}): {message[:200]}")
        return None
    except URLError as error:
        # Der Server ist gar nicht erreichbar -> meist läuft run_linux.sh nicht
        print(f"  Playground nicht erreichbar ({error.reason}). Läuft run_linux.sh?")
        return None
    wall_seconds = time.perf_counter() - start   # Stoppuhr anhalten

    result = response["result"]
    return BattleResult(
        stars=result["stars"],
        destruction=result["destruction"],
        final_tick=result["finalTick"],
        finish_second=last_destruction_second(response.get("frames", [])),
        engine_seconds=result.get("simulationMicroseconds", 0) / 1_000_000,
        wall_seconds=wall_seconds,
    )


# ---------------------------------------------------------------------------
# Bewertung
# ---------------------------------------------------------------------------

def score(result: BattleResult) -> float:
    """Eine Zahl pro Angriff: höher = besser. Rangfolge wie im Spiel."""
    if result.finish_second is None:
        time_bonus = 0      # nichts zerstört -> kein Zeitbonus
    else:
        # Je früher fertig, desto mehr Bonus: Sekunde 0 -> 99, Sekunde 180 -> 0
        remaining_share = max(0.0, 1 - result.finish_second / BATTLE_SECONDS)
        time_bonus = round(MAX_TIME_BONUS * remaining_share)
    return result.stars * STAR_WEIGHT + result.destruction * DESTRUCTION_WEIGHT + time_bonus


# ---------------------------------------------------------------------------
# Testblock: derselbe Angriff 3-mal
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Testangriff 3-mal simulieren und bewerten")
    parser.add_argument("--server", default=DEFAULT_SERVER)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--mode", default="minimum", help="Verteidigung: minimum (Standard) oder max")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    layout = json.loads(args.layout.read_bytes())

    # Testarmee: 20 Ballons Level 10, alle an einem Punkt am oberen Kartenrand.
    # (Den Referenz-Angriff aus Phase 1 können wir hier nicht nehmen: er liegt als
    #  fertiges Engine-Dokument vor, nicht als Basis + Armee + Befehle.)
    composition = {"format_version": 2, "units": [{"id": BALLOON, "level": 10, "count": 20}],
                   "spells": [], "sieges": [], "squads": [], "heroes": []}
    orders = [{"kind": "troop", "source_id": BALLOON, "count": 20, "x": 25, "y": 1, "second": 1}]

    results = []
    for run in range(1, args.runs + 1):
        result = run_battle(layout, composition, orders, th=19, mode=args.mode, server=args.server)
        if result is None:
            return      # Fehlermeldung wurde schon ausgegeben
        results.append(result)
        finish = "-" if result.finish_second is None else f"{result.finish_second:.1f} s"
        print(f"Lauf {run}: {result.stars} Sterne, {result.destruction} %, letzte Zerstörung {finish}, "
              f"Score {score(result):.0f}, Engine {result.engine_seconds:.2f} s, gesamt {result.wall_seconds:.2f} s")

    # Deterministisch = alle Läufe liefern dasselbe Spielergebnis (Dauer darf schwanken)
    outcomes = {(r.stars, r.destruction, r.finish_second) for r in results}
    print(f"\nDeterministisch: {'ja' if len(outcomes) == 1 else 'NEIN'}")
    print(f"Mittlere Dauer: Engine {sum(r.engine_seconds for r in results) / len(results):.2f} s, "
          f"gesamt {sum(r.wall_seconds for r in results) / len(results):.2f} s pro Simulation")


if __name__ == "__main__":
    main()
