# COC-AI | Projektübergabe für Base01 und den Layout-Editor

> Hinweis: Seit dem Aufräumen am 22.12.2026 liegen die Dateien in Ordnern. Welche Datei wo liegt, steht in der [README](../README.md).
> Base01 ist eine andere Basis als die in Antons 3-Sterne-Video (das ist `data/bases/meine_basis_video.json`).

Stand 22. Dezember 2026 · RH19 · Spieldaten 19.32.4 · Editor-Commit `cf9b09f`

## Womit du anfangen solltest

Öffne `editor/index.html` aus dem Branch `feature/layout-editor` direkt im Browser. Lade über **JSON öffnen** die Datei `Base01-v4.draft.json`. Die vier Aufnahmen, die Kalibrierung und 500 Einträge sind enthalten. Die gespeicherte Ansicht entspricht Antons markiertem Screenshot. Bei 90° Aufnahme und drei Linksdrehungen steht die Heldenhalle oben links neben dem Armeelager.

**Base01 ist ein geprüfter Import, aber noch keine vollständig verifizierte Trainingsbasis.** Der wichtigste nächste Schritt ist die Kontrolle der Hütten und der geschätzten Level und der tatsächlich simulierten Verteidigungsmodi. Einen nativen Kampf mit v4 hat es bisher nicht gegeben.

## Projekt und Ablage

Anton entwickelt eine Angriffsoptimierung mit Squads und deren Fähigkeiten. Die private Engine-Fork erweitert die ursprüngliche Clash Battle Engine um die dafür benötigte Unterstützung. Die Bildverarbeitung läuft lokal im Browser. So verbraucht sie keine Rechenzeit im GitHub Codespace.

| Ort | Inhalt |
|---|---|
| `/Users/anton/Projekte/coc-ai` | **Das Original, hier arbeiten.** Lokaler Checkout von `187Anton/coc-ai`. Das GitHub-Repository ist öffentlich. Der Arbeitsbranch wurde lokal geändert und nicht gepusht. |
| `/Users/anton/Documents/ChatGPT/COC-AI/clash-battle-engine` | Private Fork `187Anton/clash-battle-engine-squads`, geprüft auf `328d1d6`. |
| `/Users/anton/Documents/ChatGPT/COC-AI/local-test` | Lokale Eingabebilder und Ergebnisse außerhalb der Git-Repositories. Bei Übergabe auf einen anderen Rechner separat mitgeben. |
| `/workspaces/coc-ai` und `/workspaces/clash-battle-engine` | Erwartete Pfade im Codespace. Bestehende Engine vor Änderungen anhand von `git remote get-url origin` prüfen. |

Die Datei im Downloads-Ordner kann eine ältere Version sein. Der aktuelle Editor hat den Abschnitt **Verteidigungsmodi**. Die Android-Laufzeit, APKs und Bilder bleiben lokal. Details zur Einrichtung stehen in `SETUP.md`.

### Welche Dateien zusammengehören

| Datei im Ordner `local-test` | Verwendung |
|---|---|
| `Base01-v4.draft.json` | Bearbeitbarer Entwurf mit allen vier Bildern und beiden Modusmarkierungen. Rund 34 MiB. |
| `Base01-v4.json` | Layout für den Engine-Importer und `--layout`. Enthält Typ, Position und Level. |
| `Base01-v4-defense.json` | Separates Profil für `--defense`. Setzt den Multi-Gear-Tower auf `fast_attack`. |
| `Base01_0.PNG`, `Base01_90.PNG`, `Base01_180.PNG`, `Base01_270.PNG` | Unveränderte Originale mit jeweils 2360 × 1640 Pixeln. |
| `Base01.json` und `Base01.draft.json` | Vorheriger Stand mit 470 Einträgen. Für Vergleiche aufbewahrt. |

Die ältere Datei `defense_anton.json` wählt `long_range` und weitere eigene Einstellungen. Für diesen Stand das v4-Profil verwenden. Es setzt nur den Turm. Die Engine ergänzt fehlende Werte je nach Typ. Das kann vom Originalangriff abweichen.

## Korrekturen von Base01 auf v3

Neun Gebäude wurden umklassifiziert und neun Objekte ergänzt. Die 350 Mauerfelder sind einschließlich Level identisch geblieben. Alle Koordinaten unten sind die linke obere Zelle im ungedrehten Editor-JSON. Die Anzeige unter dem Raster verwendet ebenfalls diese Koordinaten. Der Engine-Importer addiert pro Achse drei Felder. Beim Bearbeiten des JSON keinen Offset hinzufügen.

| X / Y | Änderung | Begründung oder Prüfhinweis |
|---|---|---|
| 15 / 41 | Helper Hut → Blacksmith | Schmiede links, von Anton identifiziert |
| 0 / 28 | Blacksmith → Helper Hut | Gegenstelle aus Bild und Bestand abgeleitet, noch zu bestätigen |
| 15 / 15 und 21 / 28 | Bomb Tower → Firespitter | Beide zentralen Verteidigungen |
| 21 / 31 | Giga Bomb ergänzt | Rotes Fass mit Totenkopf |
| 23 / 32 | Bomb ergänzt | Schwach sichtbar, genaue Zelle unsicher |
| 18 / 19 und 21 / 19 | Guardian Building und Crafting Station ergänzt | Beschützer über dem Kuchen. Die konkrete saisonale Wirkung bleibt offen. |
| 38 / 41 und 31 / 0 | Bomb Tower ergänzt | Beide äußeren Türme |
| 41 / 41 | Barracks → Laboratory | Labor unten links |
| 0 / 11 | Laboratory → Dark Barracks | Aus Totenkopf und Gebäudebestand abgeleitet, noch zu bestätigen |
| 41 / 13 | Barracks ergänzt | Kaserne neben dem dreirohrigen Mörser |
| 41 / 10 | Air Defense → Mortar | Im Entwurf als Multi-Mörser gekennzeichnet |
| 36 / 16 | Air Defense ergänzt | Level 1 explizit gesetzt und im Engine-Import geprüft |
| 34 / 21 | Builders Hut ergänzt | Links oberhalb der kleinen Luftabwehr |
| 35 / 36 | Multi Gear Tower → Ricochet Cannon | Neben dem linken Bombenturm |
| 24 / 28 | Ricochet Cannon → Multi Gear Tower | Vier Rohre, schneller Modus |

**Level beachten.** Bis auf die Luftabwehr auf Level 1 stammen die Level weitgehend aus der RH19-Maximalannahme des früheren Entwurfs. `max_levels.py` würde die explizite Ausnahme überschreiben. Für ein Maximal-Szenario eine getrennte Variante anlegen.

## Stand der Daten und offene Fragen

| Kategorie | v4 | Zwei RH19-Beispielbasen, jeweils |
|---|---:|---:|
| Gebäude inklusive Heldenflaggen | 101 | 101 |
| Mauern | 350 | 350 |
| Fallen | 49 | 49 |
| Gesamt | 500 | 500 |

### Änderungen von v3 auf v4

Die folgenden Koordinaten beziehen sich auf das sichtbare Raster ab 0 mit Heldenhalle oben links. Für eine quadratische Fläche mit Seitenlänge s gilt im Export X = Zeile und Y = 44 − Spalte − s.

| Objekt | Position als (Spalte, Zeile) |
|---|---|
| Luftbomben | (25,23), (26,23), Spalten 24 bis 28 in Zeile 24 sowie (24,25) |
| Kleine Bomben | (12,23), (25,20), (26,20), (35,17), (35,18), (40,25), (43,27) |
| Riesenbomben | (25,21), (36,17) |
| Tornadofalle, Skelettfalle, Sprungfalle | (24,15), (4,24), (39,28) |
| Bauhütte | (27,22) ergänzt. Die ältere Hütte bei (12,18) vorläufig als B.O.B.s Hütte klassifiziert. |

Die vier Blickwinkel stützen die Positionen. Für die acht Luftbomben liegt die rote Ballongruppe in jeder Aufnahme passend über den jeweiligen Feldern. Die suchende Luftmine bei (20,34) und die Skelettfalle bei (19,35) waren bereits erfasst. Alle Mauern blieben unverändert. Die Stückzahlen aller Typen entsprechen den beiden RH19-Beispielen. Daraus folgt keine Garantie für Positionen, Level oder Modi.

**Offene Kontrolle im Spiel** B.O.B.s Hütte und die zentrale Bauhütte antippen und die Zuordnung prüfen. Für neue Fallen verwendet der Editor die hinterlegten Maximallevel. Die acht Luftbomben und die beiden kleinen Bomben über dem Rathaus vor dem Training stichprobenartig prüfen.

## So funktioniert der Editor

- **Bildserie laden** erwartet den bisherigen Bildausschnitt und eine 0°-Aufnahme. Die weiteren Aufnahmen entstehen durch Rechtsdrehungen im Spiel. Der Editor bringt sie auf dasselbe 44 × 44-Raster. Ein gleicher Bildmaßstab allein garantiert keine deckungsgleiche Kameraposition.
- **Aufnahme** wechselt das tatsächliche Bild. **90° links** dreht nur die Ansicht. Zum Abgleich Grundflächen und Mauerlinien verwenden, da Dächer perspektivisch versetzt sind.
- **Mauern suchen** vergleicht freie Felder mit 24 aus Base01 gewonnenen Farbprofilen. Der kleinste Fehler über die verfügbaren Ansichten zählt. Einzelne Treffer per Rechtsklick ausschließen und die übrigen gemeinsam übernehmen.
- **Ähnliche finden** arbeitet mit einem platzierten Beispiel in der gerade gewählten Aufnahme. Gelbe Vorschläge einzeln bestätigen. Die Änderungen an v3 und v4 sind manuelle Korrekturen. Sie trainieren kein Modell.
- **Umschalt + Klick** ersetzt ein Objekt gleicher Grundfläche. Zuerst Typ und Level wählen. Für abweichende Größen das alte Objekt entfernen und das neue setzen. **Zurück** stellt den vorherigen Zustand wieder her.
- **Verteidigungsmodi** speichert beide Varianten im Entwurf. Der Turm kann zwischen `fast_attack` und `long_range` wechseln. Nach einer Änderung Entwurf, Layout und gegebenenfalls Turmprofil neu speichern.

Beim Test mit leerem Raster und Toleranz 22 ergaben sich 232 Mauervorschläge mit 0°, 285 mit 0° und 90°, 284 mit 0° und 180° und 321 mit allen vier Bildern. Die übrigen Mauerfelder wurden manuell abgeglichen. Die Messung auf derselben Basis wie die Farbprofile ist kein unabhängiger Genauigkeitstest. Für Base02 alle vier Perspektiven aufnehmen und ohne Anpassung der Profile gegen ein manuell kontrolliertes Layout prüfen.

## Engine und technische Grenzen

`editor/index.html` ist die eigenständige Anwendung. `editor/catalogue.py` aktualisiert die Palette aus der vorbereiteten Engine-Datenbank. `engine_live.py` bereitet das Layout für `lalo_live.py` vor. Die Datei `defense_spec.py` übersetzt das Regelprofil in die Platzierungs-IDs der jeweiligen Szene.

Der Layout-Importer `tools/village-viewer/village_editor.py` übernimmt die normalen Gebäudefelder. Im getesteten Pfad bietet `defense_profile.py` für den Multi-Gear-Tower einen Modusschalter. Die geprüfte Szene lieferte für diesen Turm `attack_mode=True`. Platzierungs-IDs können sich nach erneutem Bearbeiten ändern. Das Profil bindet deshalb an die Rolle.

Für den Mörser gab es in der erzeugten Szene keine entsprechende Einstellmöglichkeit. Er wird als `Mortar` importiert. Die dreirohrige Darstellung ist im Entwurf markiert. Ob die native Simulation die Salve nachbildet, ist ungeklärt. Auch für die sichtbare Kuchen-Variante der Crafting Station wurde kein passender Effekt erzwungen. Ausrichtung der Firespitter, Guardian-Typ, Helden, Clanburg und weitere Modi sind nicht aus den Aufnahmen verifiziert.

### Geprüft und reproduzierbar

1. Im Browser die vier eingebetteten Bilder, 90° Aufnahme und die Ausrichtung geladen. Umschalt-Ersetzung, beide Turmeinstellungen, Mörserauswahl und Rückgängig geprüft.
2. Erneut gespeicherten Entwurf, Layout und Profil als JSON mit den gelieferten Dateien verglichen. Alle drei Inhalte waren identisch.
3. Über `serve.document_village`, `visual_scene`, `fill_defenses`, `defense_spec.build_document` und `defense_for_replay` alle 500 Einträge, den Positionsversatz und die Modusübersetzung geprüft. Keine native Kampfsimulation gestartet.

Lokaler Dateitest aus dem Repository, ohne APK oder Browserinstallation

```sh
python3 editor/test_base01.py
```

Der Test erwartet die v3- und v4-Dateien in `../local-test`. Für andere Ordner `COC_BASE01_DIR` setzen. Ein übersprungener Test bedeutet, dass die Dateien fehlen. Weitere Browsertests liegen in `editor/test_roundtrip.py` und `editor/test_views.py`. Sie benötigen Playwright mit Chromium und teilweise die vorbereitete Fork.

### Nächster Lauf im eingerichteten Codespace

Die beiden kleinen Dateien `Base01-v4.json` und `Base01-v4-defense.json` in den Ordner `/workspaces/coc-ai` übertragen. Den Bildentwurf dafür lokal lassen. Der folgende Aufruf ist für einen ersten Suchlauf gedacht und wurde in diesem Arbeitsschritt nicht ausgeführt.

```sh
cd /workspaces/coc-ai
git -C /workspaces/clash-battle-engine remote get-url origin
/workspaces/clash-battle-engine/.tools/clash-playground-linux-venv/bin/python attack/lalo_live.py \
  --layout Base01-v4.json \
  --defense Base01-v4-defense.json \
  --workers 1 --random 1 --improve 0 --lines 1 --seed 1 \
  --out results/base01-v4
```

Vor längeren Trainingsläufen den konkreten Replay mit der Bildserie vergleichen. Zuerst klären, wie Multi-Mörser, Crafting Station und die Hüttenvarianten die Ergebnisse beeinflussen. Anschließend die Erkennung auf einer unabhängigen Basis messen. Vier Drehungen derselben Basis gehören gemeinsam in denselben Trainings- oder Testsatz.
