# coc-ai
## RH19-Layout-Editor

[editor/index.html](editor/index.html) herunterladen und im Browser öffnen. Die HTML-Datei läuft offline ohne Installation. Im Codespace alternativ im Projektverzeichnis `python3 -m http.server 8789 --directory editor` starten und den privaten Port 8789 öffnen.

1. **Screenshot laden** und die vier äußeren Ecken des bebaubaren Rasters oben, rechts, unten und links anklicken. Alle Ecken müssen sichtbar sein. Die Korrektur richtet den Boden aus. Gebäudedächer können durch die Perspektive versetzt erscheinen.
2. Objekte wählen und ihre linke obere Rasterzelle anklicken. Für Mauern waagerecht oder senkrecht ziehen. Rechtsklick entfernt ein Objekt. Für Korrekturen das Objekt entfernen und neu setzen.
3. **Entwurf sichern** speichert das Bild samt Eckpunkten und Objekten als lokale Datei. Mit **JSON öffnen** fortsetzen. Entwürfe mit Screenshots privat halten.
4. **JSON exportieren** erzeugt ein Home-Layout für den Playground oder `lalo_live.py --layout <Datei>`. Im bestehenden Codespace die exportierte Datei in den Projektordner ziehen. Erst ein Rathaus setzen, dann exportieren.

Der Editor akzeptiert auch aufgelöste RH19-JSONs aus der Engine. Fehlende Level werden wie bei `max_levels.py` ergänzt. Der Import übernimmt Positionen und Typen, keine zusätzlichen Kampfzustände. Die Prüfung umfasst Rastergrenzen, Überschneidungen, Level und Rathaus. Sie garantiert weder Vollständigkeit noch die im Spiel zulässigen Stückzahlen. Verdeckte Fallen und unbekannte Objekte werden nicht aus dem Bild abgeleitet.

### Entwicklung

Mit vorbereiteter Datenbank in der benachbarten Squads-Fork aktualisiert `python3 editor/catalogue.py` die eingebettete Palette. Der optionale Integrationstest `python3 editor/test_roundtrip.py` benötigt zusätzlich Python Playwright mit Chromium und vergleicht die Exporte im Engine-Importer mit den Originaldateien. Für die normale Nutzung ist beides entbehrlich.

### Lavabasis und experimentelle Mauersuche

Zuerst über **JSON öffnen** den [manuellen Entwurf](editor/examples/lava-entwurf.json) laden, anschließend über **Screenshot laden** das unbeschnittene Bild auswählen. **Lavabasis · Raster anwenden** nutzt geschätzte Ecken für genau diesen Bildausschnitt. Ist der Bildausschnitt anders, die vier Ecken manuell markieren. Der Entwurf enthält 332 geschätzte Mauerfelder und 75 weitere Einträge einschließlich Flaggen. Typen und Positionen sind ungeprüft, RH19 und Maximallevel angenommen. Fallen fehlen vollständig. Nur zur Korrektur im Editor verwenden.

**Mauermuster wählen** vergleicht die Farben um die sichtbare Mauerkrone mit anderen Rasterfeldern. Nacheinander auf die Bodenfelder verschiedener Mauerstücke klicken. Ein Rechtsklick schließt einen Vorschlag aus, ein zweiter nimmt ihn wieder auf. Gelbe Vorschläge mit dem Toleranzregler prüfen. Belegte Felder sind ausgeschlossen. **Übernehmen** setzt die Vorschläge gemeinsam, **Zurück** entfernt die gesamte Gruppe. Unterschiedliche Mauertypen, Gelände, Schatten und Verdeckungen können zu Fehltreffern führen. Zur unabhängigen Erkennung mit einem leeren Raster beginnen. Mit dem lokalen Testbild kann der Ablauf über `COC_LAVA_PNG=/pfad/zur/datei.png python3 editor/test_lava.py` geprüft werden. Der Test misst die Bedienung und die Anzahl der Vorschläge, keine Erkennungsgenauigkeit.
