# Multi3 · Vergleich der Lalo-Angriffe

Dieses Experiment optimiert konkrete Angriffspläne. Es ändert keine Netzgewichte.
Base07 und Base10 sind bereits bekannte Trainingsbasen. Base20 und Base21 bleiben gesperrt.

## Aufruf im Codespace

Aus dem Projektordner mit eingerichteter Umgebung und Multi2-Checkpoint starten.

```bash
cd /workspaces/coc-ai
.venv/bin/python -u training/multi3.py --batch 2 --generations 1 --out results/training/multi3_probe
```

Der Probelauf spielt 16 Kandidaten und acht Kontroll-Replays. Für den eigentlichen
Vergleich gelten die Standardwerte von drei Blöcken mit je zwölf Angriffen pro
Methode und Basis. Insgesamt werden 288 Kandidaten und acht Kontroll-Replays gespielt.

```bash
set -o pipefail
.venv/bin/python -u training/multi3.py 2>&1 | tee -a results/training/multi3.log
```

Zum Fortsetzen denselben Aufruf mit `--resume` verwenden. Fertige Blöcke bleiben
erhalten. Nach Code- oder Datenänderungen einen neuen Ordner mit `--out` angeben.
Ohne Netz lassen sich die beiden Regelsysteme mit `--methods itzu selinho` vergleichen.
Die Netzvarianten setzen `results/training/multi2/net_best_validation.pt` voraus.

## Methoden

- **itzu** beginnt nach dem Heldenauftakt mit vier bis sieben Squads und räumt seitliche Ziele einzeln ab.
- **selinho** startet bei gefährdetem Drachenfürst früher. Während eines Heldenkampfs
  in der Nähe des Einstiegs bleiben zunächst alle bis auf zwei Squads in Reserve,
  maximal bis Sekunde elf nach dem Start des Lalo.
- **multi2** spielt mit dem gespeicherten Validierungsnetz und Temperatur 0,7.
- **hybrid** beginnt mit einer der beiden Regeln und übergibt 14 Sekunden nach
  Einsatz des Eishunds den aktuellen Spielzustand an Multi2.

Die Ideen stammen aus den Erklärungen von
[iTzu](https://www.youtube.com/watch?v=KXUSYQ5gSR0&t=162s) und
[Marinauls Analyse von Selinho](https://www.youtube.com/watch?v=WsAycpfBFN8&t=252s).
Die Zeitfenster und Schwellenwerte sind experimentelle Annahmen für Antons Armee.
Die Flugwegschätzung verwendet die nächsten fünf Ziele, Abzweigungen und geschätzte
Wirkungswinkel. Sie dient zur Vorauswahl. Der Simulator bestimmt das tatsächliche Ergebnis.
Die Regelvarianten variieren Eröffnung, Eintreffwinkel, Gruppengröße, Abstände und Timing.
Ab dem zweiten Block verändern sie vorwiegend Parameter bisher guter Kandidaten.
Multi2 erhält das gleiche Budget mit frischen Zufallsstarts. Zeitaufwand kann abweichen.

## Auswertung

`results/training/multi3/comparison.json` enthält Kennzahlen pro Basis, Methode
und Block sowie die beste Befehlsfolge. Zeit in moves ist in Ticks zu je 16 ms
angegeben. Koordinaten haben den Engine-Rand von drei Feldern. Bei Fähigkeiten
werden die beiden Platzhalterkoordinaten ignoriert.
In jedem Methodenordner stehen zusätzlich games.json, elite.json, best.json und
best_replay.json für den Playground. Die Datei elite.json enthält auch dann bis
zu zehn Kandidaten, wenn kein Dreisterne-Angriff gelang. Vor Nachahmung prüfen.

Zuerst triples und two_plus, dann damage, best_damage und unique_orders vergleichen.
rejected zählt vom Trainingsumfeld gemeldete Befehlsablehnungen. Die Prüfung
der besten Befehlsfolge vergleicht Sterne, Prozent und Endtick. Sie belegt keine
Robustheit gegen andere Fallen, abweichendes Timing oder neue Layouts.
Die Quote während der adaptiven Suche ist keine unabhängige Erfolgsquote.
