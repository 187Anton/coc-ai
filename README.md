# coc-ai

Eine KI, die Lalo-Angriffe für Clash of Clans plant. Geübt wird offline in der Clash Battle Engine (private Fork mit Squads).

## Was liegt wo?

| Ordner | Inhalt |
|---|---|
| [attack/](attack) | Der Angriff. **Hier passiert die eigentliche Arbeit.** |
| [training/](training) | Die Trainingsumgebung, in der die KI lernen soll |
| [data/](data) | Eingaben als JSON: Basen, Armeen, Verteidigungs-Einstellungen, Angriffe |
| [editor/](editor) | Basen aus Screenshots nachbauen, [Anleitung](editor/README.md) |
| [results/](results) | Ergebnisse der Läufe |
| [tools/](tools) | Kleine Helfer: Level auf Maximum setzen, Spieltabellen lesen |
| [docs/](docs) | **[Neue Basis hinzufügen](docs/NEUE-BASIS.md)**, [Einrichtung](docs/SETUP.md) und [Übergabe zu Base01](docs/UEBERGABE-COC-AI.md) |
| [engine_patches/](engine_patches) | Änderung an der Engine, die noch nicht in der Fork steckt |
| [archive/](archive) | Frühere Lernschritte. Wird nicht mehr gebraucht, zum Nachlesen. |

### attack/

| Datei | Aufgabe |
|---|---|
| `human_replay.py` | Spielt Antons 3-Sterne-Angriff aus dem Video nach und vergleicht mit dem Video |
| `engine_live.py` | Verbindung zur Engine: Kampf starten, Schritt für Schritt rechnen, Befehle geben |
| `lalo_live.py` | Der bisherige Planer mit festen Regeln und Suche |
| `hero_planner.py` | Teil des Planers: Auftakt mit den Helden |
| `base_map.py` | Was wir über eine Basis wissen: Reichweiten, Werte, Absetzfelder |
| `base_file.py` | Lädt eine Basis aus dem Editor: Layout und Einstellungen aus einer Datei |
| `defense_spec.py` | Übersetzt die Verteidigungs-Einstellungen für die Engine |

### training/

| Datei | Aufgabe |
|---|---|
| `lalo_env.py` | Der Kampf als Spiel für die KI: Beobachtung, Aktionen, Belohnung |
| `check_env.py` | Prüft die Umgebung mit Antons Angriff und mit zufälligen Kämpfen |
| `policy.py` | Das neuronale Netz: wählt erst die Karte, dann das Feld |
| `learn.py` | Die Lernschleife: Anton nachahmen, selbst spielen, aus den besten Kämpfen lernen |
| `improve.py` | Danach: Das Netz lernt aus seinen eigenen Kämpfen, ohne Vorbild, auf vielen Basen |
| `bases.py` | Liste der Übungsbasen und der Prüfungsbasen. Eigene Basen hier eintragen |
| `test_base.py` | Prüft das gelernte Netz auf einer Basis, die es noch nie gesehen hat |
| `setup.sh` | Richtet einmalig die Python-Umgebung `.venv` ein |

### data/

| Datei | Inhalt |
|---|---|
| `bases/meine_basis_video.json` | Antons Basis, abgeglichen mit dem Video. **Diese benutzen.** |
| `bases/base01.json` | Zweite Basis aus dem Screenshot-Editor (Stand v4). Testbasis, nicht zum Trainieren. |
| `bases/meine_basis.json`, `meine_basis_max.json` | Älterer Stand, mit dem die 491 alten Läufe entstanden sind |
| `armies/lalo_army.json`, `anton_levels.json` | Die Lalo-Armee und Antons echte Level |
| `defenses/defense_video.json` | Einstellungen wie im Video. **Diese benutzen.** |
| `defenses/defense_anton.json` | Älterer Stand mit Helden auf Maximallevel |
| `attacks/anton_video_attack.json` | Die 50 Befehle aus dem Video |
| `attacks/drehbuch_anton.json` | Drehbuch für den alten Planer |

## Neue vorausschauende Planung

[Engine-Benchmark, GameState, Lookahead und Vergleich im Codespace](docs/LOOKAHEAD.md). Zuerst die native Laufzeit messen, noch kein neues Training starten.

## Starten (im Codespace)

```sh
cd /workspaces/coc-ai
/workspaces/clash-battle-engine/.tools/clash-playground-linux-venv/bin/python attack/human_replay.py
```

Die Ergebnisse landen in `results/human_replay/`.

Die Trainingsumgebung prüfen:

```sh
bash training/setup.sh                    # nur beim ersten Mal
.venv/bin/python training/check_env.py
```

Die KI lernen lassen (Abbruch mit Strg+C, weiter mit `--resume`):

```sh
.venv/bin/python training/learn.py --minutes 60
```

Die Ergebnisse landen in `results/training/learn/`. Wichtig ist die Spalte „Netz“: Sie zeigt, was die KI allein schafft. Die Spalte „daneben“ zeigt, wie weit das Netz im Schnitt neben den Vorbildern liegt, in Feldern (F) und Sekunden (s).

Ein Lauf mit einer älteren Version von `training/` lässt sich nicht fortsetzen. Nimm dann einen neuen Ordner, zum Beispiel `--out results/training/learn2`.

Danach lernt das Netz aus seinen eigenen Kämpfen weiter (Abbruch und `--resume` wie oben):

```sh
# Nur Antons Video-Basis, aber in allen 8 Lagen:
.venv/bin/python training/improve.py --start results/training/learn3 --out results/training/improve1 --bases Video --minutes 120
# Alle Übungsbasen. Wichtig ist hier die Zeile „Prüfung“: Auf diesen Basen wird nie gelernt.
.venv/bin/python training/improve.py --start results/training/improve1 --out results/training/multi1 --minutes 480
```

Hier zählt die Spalte „Schnitt“. Das beste Netz liegt danach in `net_best.pt` im `--out`-Ordner.

### Kontinuierliches Training (V1)

`python training/continuous.py --minutes 120 --out results/training/continuous/run01`
startet Suche, Erfahrungsspeicher, Kandidatenbewertung und reaktives
Imitationslernen mit getrennten Validierungsmetriken. Fortsetzen mit denselben
Parametern und `--resume`. Details und Grenzen in [PLANNER_VNEXT.md](docs/PLANNER_VNEXT.md#continuous-learning-v1).
