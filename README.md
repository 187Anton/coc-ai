# COC-AI

Wo sollte ein Lalo-Angriff auf einer unbekannten Rathaus-19-Basis beginnen? Lohnt es sich, zuerst das Rathaus auszuschalten, oder öffnet ein früher Angriff auf die Luftabwehr den besseren Weg für Lavahunde und Ballons?

Das Ziel ist eine KI, die solche Entscheidungen in Clash of Clans allein anhand des Bildschirms trifft und während des Angriffs auf den Kampfverlauf reagiert. **Aktuell trainiert sie offline in der Clash Battle Engine.** Der Layout-Editor erkennt Basen aus Bildern. Die laufende Schlacht über Bildschirmbilder zu verfolgen und zu steuern ist noch offen.

## Was V4 lernt

1. Der [Planer](training/continuous_strategy.py) erzeugt mögliche Angriffe. Er variiert unter anderem die Einstiegsseite, das erste Ziel und die Flugroute der Ballons.
2. Ein Modell lernt aus den Ergebnissen früherer Angriffe, welche Pläne zum sichtbaren Aufbau der Basis passen. Bei der Validierung wählt es standardmäßig aus 18 Vorschlägen. Wir messen sowohl die erste Wahl allein als auch eine Suche mit zwei Simulationen.
3. Ein regelbasierter [Controller](training/observe_plans.py) führt den gewählten Plan aus und reagiert auf das Kampfgeschehen. Die Engine liefert dafür eine vereinfachte Sicht auf die Schlacht. Verdeckte Fallen und noch unsichtbare Teslas bleiben der Steuerung verborgen.

## Wie gut funktioniert die Auswahl?

Der [Datensatz](training/multi_data.py) umfasst **18 Grundlayouts** für V4. Base04 bis Base16 dienen zum Lernen, Base17 bis Base19 zur laufenden Validierung. Base20 und Base21 bleiben für den Abschlusstest reserviert.

Zwischenstand von `run04` nach 20 Runden auf denselben drei Validierungsbasen, jeweils mit zwei Simulationen pro Auswahl. Beide Verfahren verwenden denselben Controller.

| Auswahl der simulierten Pläne | Ø Zerstörung | Ø Sterne |
| --- | ---: | ---: |
| V4 nach Modellbewertung | 68,48 % | 1,52 |
| Zufällige Auswahl | 64,33 % | 1,67 |

V4 erreichte **4,15 Prozentpunkte mehr Zerstörung, aber 0,15 Sterne weniger**. Für die Spielwertung zählen zuerst die Sterne. Ein Vorteil auf unbekannten Basen ist damit bisher nicht belegt. Die 20 Runden zeigen, wie sich das Modell auf drei Layouts entwickelt hat. Sie ergeben keine 60 unabhängigen Tests.

Seit dieser Messung kombiniert der Planer jedes der sechs Angriffsziele mit beiden Angriffsstilen. Zwei weitere Vergleiche prüfen einen einzelnen zufälligen Plan und eine Zufallssuche, die beide Planarten berücksichtigt. Wie sich diese Änderungen auswirken, ist noch offen.

**Nächster Versuch** → [V4 auf zehn neuen RH19-Basen gegen die Zufallssuche prüfen (#1)](https://github.com/187Anton/coc-ai/issues/1)

## Eine Basis hinzufügen

```sh
python3 training/multi_data.py
python3 editor/server.py --open
```

Der erste Befehl prüft die vorhandenen Datensätze und zeigt die Gruppen. Der zweite öffnet den [Layout-Editor](editor/README.md). Beides funktioniert ohne Battle Engine.

Ein OpenLayout-Link liefert eine ID. Exakte Positionen kann der Editor übernehmen, wenn lokal bereits ein passender Datensatz vorliegt. Für die Bilderkennung werden private Vorlagen in `drafts/vorlagen.js` benötigt. [Layout Bridge fürs iPad](iPad/README.md) bündelt Link und Screenshots für die Übertragung zum Mac. Die [Anleitung für neue Basen](docs/NEUE-BASIS.md) erklärt, was vor dem Export zu prüfen ist.

## V4 im Codespace starten

Das Training setzt die separat eingerichtete [Engine-Umgebung](docs/SETUP.md) mit dem privaten Squads-Fork voraus. Nach der einmaligen Einrichtung mit `bash training/setup.sh` startet dieser Befehl einen neuen Lauf in einem freien Ausgabeordner.

```sh
.venv/bin/python training/continuous.py --minutes 120 --seed 2405 \
  --budget 4 --strategy-budget 4 --search-budget 2 \
  --out results/training/continuous/run05
```

Im Ausgabeordner stehen die Runden in `report.json` und die Zusammenfassung in `summary.json`. Für `--resume` müssen Code, Engine und Konfiguration zum gespeicherten Lauf passen. Für einen Versionswechsel siehe [Trainingsverfahren](docs/PLANNER_VNEXT.md).

Die [Angriffslogik](attack/), das [Training](training/), die [Basis- und Angriffsdaten](data/) und die [Tests](tests/) sind getrennt abgelegt. Frühere Versuche und ausgewählte Ergebnisse liegen im [Archiv](archive/).
