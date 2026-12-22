# coc-ai

Eine KI, die Lalo-Angriffe für Clash of Clans plant. Geübt wird offline in der Clash Battle Engine (private Fork mit Squads).

## Was liegt wo?

| Ordner | Inhalt |
|---|---|
| [attack/](attack) | Der Angriff. **Hier passiert die eigentliche Arbeit.** |
| [data/](data) | Eingaben als JSON: Basen, Armeen, Verteidigungs-Einstellungen, Angriffe |
| [editor/](editor) | Basen aus Screenshots nachbauen, [Anleitung](editor/README.md) |
| [results/](results) | Ergebnisse der Läufe |
| [tools/](tools) | Kleine Helfer: Level auf Maximum setzen, Spieltabellen lesen |
| [docs/](docs) | [Einrichtung](docs/SETUP.md) und [Übergabe zu Base01](docs/UEBERGABE-COC-AI.md) |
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
| `defense_spec.py` | Übersetzt die Verteidigungs-Einstellungen für die Engine |

### data/

| Datei | Inhalt |
|---|---|
| `bases/meine_basis_video.json` | Antons Basis, abgeglichen mit dem Video. **Diese benutzen.** |
| `bases/meine_basis.json`, `meine_basis_max.json` | Älterer Stand, mit dem die 491 alten Läufe entstanden sind |
| `armies/lalo_army.json`, `anton_levels.json` | Die Lalo-Armee und Antons echte Level |
| `defenses/defense_video.json` | Einstellungen wie im Video. **Diese benutzen.** |
| `defenses/defense_anton.json` | Älterer Stand mit Helden auf Maximallevel |
| `attacks/anton_video_attack.json` | Die 50 Befehle aus dem Video |
| `attacks/drehbuch_anton.json` | Drehbuch für den alten Planer |

## Starten (im Codespace)

```sh
cd /workspaces/coc-ai
/workspaces/clash-battle-engine/.tools/clash-playground-linux-venv/bin/python attack/human_replay.py
```

Die Ergebnisse landen in `results/human_replay/`.
