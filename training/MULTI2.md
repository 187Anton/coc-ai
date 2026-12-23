# Training mit 20 Basen

Im Codespace nach Abschluss von multi1 aus dem Projektordner starten. Der Lauf liest
`results/training/multi1/net_best.pt` und übernimmt, sofern vorhanden, den letzten
Kritiker aus `multi1/improve.pt`. Die erste Spiegellektion von multi1 wird nicht wiederholt.
Die ersten zwei Runden trainieren nur den Kritiker. Die Ausgangsmessung in Runde 0
bleibt als Kandidat für das beste Modell erhalten.

```bash
cd /workspaces/coc-ai
set -o pipefail
.venv/bin/python training/multi2.py --check &&
.venv/bin/python -u training/multi2.py --minutes 120 2>&1 | tee -a results/training/multi2.log
```

Die Dateiprüfung kontrolliert Nummern, JSON-Struktur, Inventar, identische Layouts,
Startfelder und wichtige Verteidigungseinstellungen. Base01 ist eine ältere Referenz
mit unvollständigen Einstellungen. Vollständige Spielfähigkeit zeigt erst die Engine.
Neue Nummern ab 22 bleiben bis zur Zuordnung in `multi_data.py` außen vor.
Änderungen an den Eingabedateien erfordern einen neuen Ausgabeordner.

| Gruppe | Basen | Kämpfe |
|---|---|---|
| Training | bisherige sieben und Base04 bis Base16 | 160 pro Runde, je acht Lagen |
| Validierung | Base01, RH19 Test, Base17 bis Base19 | 80 pro Prüfung, je zwei pro Lage |
| Abschlusstest | Base20 und Base21 | je 40 nur auf ausdrücklichen Aufruf |

Die Ausgangsmessung umfasst 240 Kämpfe und zählt zur Laufzeit. Danach folgt alle fünf
Runden und am Laufende eine Validierung mit denselben Zufallsstarts. Zeitangaben
begrenzen den Beginn neuer Runden. Laufende Runden und Prüfungen werden beendet.
Die Auswahl verwendet die mittlere Belohnung über alle fünf Validierungsbasen,
gleich gewichtet. Pro Angriff zählen Zerstörung geteilt durch 100 plus 0,5 pro Stern.
Bei Gleichstand bleibt das frühere Modell erhalten.

Unter `results/training/multi2/` liegen der vollständige letzte Stand in `improve.pt`,
das beste Validierungsnetz in `net_best_validation.pt` und identisch in `net_best.pt`,
das beste Trainingsnetz in `net_best_train.pt` sowie das beste Trainingsreplay.
`report.html` lokal im Browser öffnen. Die Grafik stellt die Leistung beim Spielen
vor dem jeweiligen Lernschritt der anschließenden Validierung gegenüber.
`baseline.json` und `history.json` enthalten auch Einzelergebnisse nach Basis und Lage.
Für einen neuen Versuch mit anderen Daten `--out results/training/multi3` verwenden.

## Fortsetzen

```bash
.venv/bin/python -u training/multi2.py --resume --minutes 360 2>&1 | tee -a results/training/multi2.log
```

Bei einer Unterbrechung vor dem ersten Checkpoint den Startbefehl wiederholen.
Mit Checkpoint lädt --resume auch beide Beststände und die Optimierer.

## Abschluss

Erst nach endgültiger Auswahl des Modells ausführen. Nach diesem Test ist das weitere
Training im gleichen Ordner gesperrt. Die Ergebnisse stehen in `final_test.json`.

```bash
.venv/bin/python -u training/multi2.py --final-test
```

Für den Integrationstest mit künstlichen Kämpfen im Codespace
`.venv/bin/python training/test_multi2.py -v` ausführen.
