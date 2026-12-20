  UW PICO 5.09                           New Buffer





















                                  [ New file ]
^G Get Help  ^O WriteOut  ^R Read File ^Y Prev Pg   ^K Cut Text  ^C Cur Pos
^X Exit      ^J Justify   ^W Where is  ^V Next Pg   ^U UnCut Text^T To Spell
  UW PICO 5.09                 File: erkunde_basis.py                 Modified

zaehler = Counter()               # startet leer, jeder unbekannte Schlüssel zä$

# Die for-Schleife nimmt nacheinander jedes Element der Liste und nennt es "obj$
for obj in objekte:
    # Jedes Objekt sieht etwa so aus:
    # {"kind": "building", "data": {"name": "Town Hall", ...}, "x": 23, "y": 23$
    # TODO 2: Lies den Namen aus (er steckt in "data") und speichere ihn in "na$
    name = ...
    zaehler[name] += 1            # Zähler für diesen Namen um 1 erhöhen

# --- 5. Ausgeben ------------------------------------------------------------
# most_common() liefert Paare (Name, Anzahl), sortiert nach Häufigkeit.
for name, anzahl in zaehler.most_common():
    # Ein f-String setzt Variablen direkt in den Text ein.
    # :<25 heißt "linksbündig, 25 Zeichen breit", dadurch stehen die Zahlen in $
    print(f"{name:<25} {anzahl}")

# TODO 3 (Bonus): Zähle zusätzlich nach "kind" (building, trap, ...).
#                 Lege dafür einen zweiten Counter an und gib ihn am Ende aus.


^G Get Help  ^O WriteOut  ^R Read File ^Y Prev Pg   ^K Cut Text  ^C Cur Pos
^X Exit      ^J Justify   ^W Where is  ^V Next Pg   ^U UnCut Text^T To Spell
  UW PICO 5.09                 File: erkunde_basis.py                  Modified

zaehler = Counter()               # startet leer, jeder unbekannte Schlüssel zäh$

# Die for-Schleife nimmt nacheinander jedes Element der Liste und nennt es "obj".
for obj in objekte:
    # Jedes Objekt sieht etwa so aus:
    # {"kind": "building", "data": {"name": "Town Hall", ...}, "x": 23, "y": 23,$
    # TODO 2: Lies den Namen aus (er steckt in "data") und speichere ihn in "nam$
    name = ...
    zaehler[name] += 1            # Zähler für diesen Namen um 1 erhöhen

# --- 5. Ausgeben ------------------------------------------------------------
# most_common() liefert Paare (Name, Anzahl), sortiert nach Häufigkeit.
for name, anzahl in zaehler.most_common():
    # Ein f-String setzt Variablen direkt in den Text ein.
    # :<25 heißt "linksbündig, 25 Zeichen breit", dadurch stehen die Zahlen in e$
    print(f"{name:<25} {anzahl}")

# TODO 3 (Bonus): Zähle zusätzlich nach "kind" (building, trap, ...).
#                 Lege dafür einen zweiten Counter an und gib ihn am Ende aus.


^G Get Help  ^O WriteOut  ^R Read File ^Y Prev Pg   ^K Cut Text  ^C Cur Pos
^X Exit      ^J Justify   ^W Where is  ^V Next Pg   ^U UnCut Text^T To Spell
  UW PICO 5.09                                                               File: erkunde_basis.py                                                                Modified

zaehler = Counter()               # startet leer, jeder unbekannte Schlüssel zählt ab 0

# Die for-Schleife nimmt nacheinander jedes Element der Liste und nennt es "obj".
for obj in objekte:
    # Jedes Objekt sieht etwa so aus:
    # {"kind": "building", "data": {"name": "Town Hall", ...}, "x": 23, "y": 23, "level": null}
    # TODO 2: Lies den Namen aus (er steckt in "data") und speichere ihn in "name".
    name = ...
    zaehler[name] += 1            # Zähler für diesen Namen um 1 erhöhen

# --- 5. Ausgeben ------------------------------------------------------------
# most_common() liefert Paare (Name, Anzahl), sortiert nach Häufigkeit.
for name, anzahl in zaehler.most_common():
    # Ein f-String setzt Variablen direkt in den Text ein.
    # :<25 heißt "linksbündig, 25 Zeichen breit", dadurch stehen die Zahlen in einer Spalte.
    print(f"{name:<25} {anzahl}")

# TODO 3 (Bonus): Zähle zusätzlich nach "kind" (building, trap, ...).
#                 Lege dafür einen zweiten Counter an und gib ihn am Ende aus.



















^G Get Help                 ^O WriteOut                 ^R Read File                ^Y Prev Pg                  ^K Cut Text                 ^C Cur Pos
^X Exit                     ^J Justify                  ^W Where is                 ^V Next Pg                  ^U UnCut Text               ^T To Spell
  UW PICO 5.09                                                                                 File: erkunde_basis.py                                                                                 Modified

# erkunde_basis.py
# Ziel: Eine Basis-Datei der Engine laden und zählen, welche Objekte darin vorkommen.

# "import" holt fertige Werkzeuge aus der Python-Standardbibliothek.
import json                       # liest JSON-Dateien und macht daraus Python-Daten (dict, list)
from collections import Counter   # ein Dictionary, das automatisch zählt
from pathlib import Path          # baut Dateipfade, die auf Mac, Linux und Windows funktionieren

# --- 1. Pfad zur Datei ----------------------------------------------------
# Path(__file__) ist der Pfad DIESES Skripts. .parent ist der Ordner, in dem es liegt (coc-ki).
# Noch ein .parent geht eine Ebene höher, dorthin, wo auch clash-battle-engine liegt.
# Der Operator "/" hängt Ordner an den Pfad an.
ENGINE_ORDNER = Path(__file__).parent.parent / "clash-battle-engine"
BASIS_DATEI = ENGINE_ORDNER / "examples" / "villages" / "th19-2f03efe41b696c5f.json"

# --- 2. Datei laden --------------------------------------------------------
# "with" öffnet die Datei und schließt sie am Ende des Blocks automatisch wieder.
with open(BASIS_DATEI, encoding="utf-8") as datei:
    basis = json.load(datei)      # "basis" ist jetzt ein verschachteltes Dictionary

# --- 3. Zur Objektliste navigieren ----------------------------------------
# In der JSON-Datei liegt die Liste unter: village -> layout -> objects
# Bei Dictionaries greifst du mit eckigen Klammern auf einen Schlüssel zu, z. B. basis["village"].
# TODO 1: Hol dir die Liste und speichere sie in der Variable "objekte".
objekte = basis["village"]["layout"]["objects"]

print("Rathauslevel:", basis["village"]["town_hall_level"])
print("Anzahl Objekte:", len(objekte))    # len() gibt die Länge einer Liste zurück

# --- 4. Zählen -------------------------------------------------------------
zaehler = Counter()               # startet leer, jeder unbekannte Schlüssel zählt ab 0

# Die for-Schleife nimmt nacheinander jedes Element der Liste und nennt es "obj".
for obj in objekte:
    # Jedes Objekt sieht etwa so aus:
    # {"kind": "building", "data": {"name": "Town Hall", ...}, "x": 23, "y": 23, "level": null}
    # TODO 2: Lies den Namen aus (er steckt in "data") und speichere ihn in "name".
    name = ...
    zaehler[name] += 1            # Zähler für diesen Namen um 1 erhöhen

# --- 5. Ausgeben ------------------------------------------------------------
# most_common() liefert Paare (Name, Anzahl), sortiert nach Häufigkeit.
for name, anzahl in zaehler.most_common():
    # Ein f-String setzt Variablen direkt in den Text ein.

^G Get Help                       ^O WriteOut                       ^R Read File                      ^Y Prev Pg                        ^K Cut Text                       ^C Cur Pos
^X Exit                           ^J Justify                        ^W Where is                       ^V Next Pg                        ^U UnCut Text                     ^T To Spell
