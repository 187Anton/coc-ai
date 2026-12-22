# RH19-Layout-Editor

[index.html](index.html) herunterladen und im Browser öffnen. Die HTML-Datei läuft offline ohne Installation. Im Codespace alternativ im Projektverzeichnis `python3 -m http.server 8789 --directory editor` starten und den privaten Port 8789 öffnen.

1. **Screenshot laden** und die vier äußeren Ecken des bebaubaren Rasters oben, rechts, unten und links anklicken. Alle Ecken müssen sichtbar sein. Die Korrektur richtet den Boden aus. Gebäudedächer können durch die Perspektive versetzt erscheinen.
2. Objekte wählen und ihre linke obere Rasterzelle anklicken. Für Mauern waagerecht oder senkrecht ziehen. Rechtsklick entfernt ein Objekt. Für Korrekturen das Objekt entfernen und neu setzen.
3. **Entwurf sichern** speichert das Bild samt Eckpunkten und Objekten als lokale Datei. Mit **JSON öffnen** fortsetzen. Entwürfe mit Screenshots privat halten.
4. **Für die KI speichern** erzeugt eine Datei mit Layout und Verteidigungs-Einstellungen. Der ganze Weg steht in [Neue Basis hinzufügen](../docs/NEUE-BASIS.md). Erst ein Rathaus setzen, dann speichern.

Der Editor akzeptiert auch aufgelöste RH19-JSONs aus der Engine. Fehlende Level werden wie bei `max_levels.py` ergänzt. Der Import übernimmt Positionen und Typen, keine zusätzlichen Kampfzustände. Die Prüfung umfasst Rastergrenzen, Überschneidungen, Level und Rathaus. Sie garantiert weder Vollständigkeit noch die im Spiel zulässigen Stückzahlen. Verdeckte Fallen und unbekannte Objekte werden nicht aus dem Bild abgeleitet.

### Basis erkennen

**Basis erkennen** setzt Gebäude, Mauern und sichtbare Fallen aus den geladenen Bildern auf freie Felder. Bereits gesetzte Objekte bleiben unberührt, **Zurück** nimmt den ganzen Schritt zurück. Es geht mit einer Bildserie oder mit einem einzelnen Screenshot. Das Raster findet der Editor bei einer Bildserie selbst, bei einem einzelnen Bild über **Raster automatisch finden** oder über die vier Ecken. Zoom und Ausschnitt dürfen beliebig sein, solange die ganze Basis zu sehen ist. Vier Drehungen sind besser, weil hohe Gebäude Mauern und Fallen verdecken. Der Ordner `editor` muss vollständig sein, die Rechnung steht in `recognize.js`.

Die Erkennung vergleicht das Bild mit Vorlagen, die sie aus fertig beschrifteten Basen ausgeschnitten hat. Sie liegen in `drafts/vorlagen.js` und bleiben privat, weil sie Bildausschnitte enthalten. **Aus dieser Basis lernen** ergänzt sie um die gerade geöffnete Basis. Dafür nur Bilder ohne Texte und Truppen über der Basis nehmen.

Gemessen am 22.12.2026 an einer Basis, die nicht zum Lernen benutzt wurde (ein Standbild aus Antons Angriffsvideo, gelernt nur aus Base01, Bereich ohne die Texteinblendung):

| | richtig | falsch gesetzt oder vorgeschlagen |
|---|---:|---:|
| Gebäude | 79 von 82, davon 5 als gelber Vorschlag | 1 |
| Mauern | 278 von 300 | 13 |

Danach an Base03, vier Bilder mit anderem Zoom, bevor daraus gelernt wurde (geprüft durch Vergleich mit den Bildern):

| | richtig | falsch gesetzt |
|---|---:|---:|
| Gebäude | 101 von 101, davon 9 als gelber Vorschlag | 0 |
| Mauern | 333 von 350 | 4 |
| Fallen | 41 von 49 | 0 |

Dieselbe Basis aus der Angriffsansicht mit grüner Landschaft, nur ein Bild, Texte und Truppenleiste im Bild (wieder ohne Base03 in den Vorlagen):

| | richtig | falsch gesetzt oder vorgeschlagen |
|---|---:|---:|
| Gebäude | 90 von 101, davon 11 als gelber Vorschlag. 5 der fehlenden sind versteckte Teslas | 1 |
| Mauern | 313 von 350 | 37 |

Fallen sind im Angriff unsichtbar und fehlen dort immer.

Im Standbild waren keine Fallen sichtbar. Alle drei Basen haben überwiegend dieselben Skins und Level. Für andere Accounts ist die Genauigkeit noch nicht gemessen.

Was ein Held, eine Truppe oder eingeblendeter Text verdeckt, findet die Erkennung meist nicht. Die Meldung nennt am Ende, welche Gebäude laut RH19-Vergleich fehlen. Am besten Bilder aus dem Editor des Spiels nehmen, dort steht nichts davor.

Grenzen: Unbekannte Skins und Level werden nicht oder falsch erkannt. Das Level stammt aus der Vorlage und ist keine Messung. Das Raster wird an der Grenze zwischen Wiese und Umgebung gefunden. Getestet sind die Lava-Landschaft und eine grüne Landschaft. Bei fremder Bodenfarbe färbt der Editor den Boden vor dem Vergleich um. Von Hand markierte Ecken dürfen höchstens etwa eine halbe Kachel daneben liegen.

`python3 editor/test_recognize.py` prüft den Ablauf im Browser. Der Test lernt und erkennt dieselbe Basis und sagt deshalb nichts über fremde Basen.

### Entwicklung

Mit vorbereiteter Datenbank in der benachbarten Squads-Fork aktualisiert `python3 editor/catalogue.py` die eingebettete Palette. Der optionale Integrationstest `python3 editor/test_roundtrip.py` benötigt zusätzlich Python Playwright mit Chromium und vergleicht die Exporte im Engine-Importer mit den Originaldateien. Für die normale Nutzung ist beides entbehrlich.

### Lavabasis und experimentelle Mauersuche

Zuerst über **JSON öffnen** den [manuellen Entwurf](examples/lava-entwurf.json) laden, anschließend über **Screenshot laden** das unbeschnittene Bild auswählen. **Lavabasis · Raster anwenden** nutzt geschätzte Ecken für genau diesen Bildausschnitt. Ist der Bildausschnitt anders, die vier Ecken manuell markieren. Der Entwurf enthält 332 geschätzte Mauerfelder und 75 weitere Einträge einschließlich Flaggen. Typen und Positionen sind ungeprüft, RH19 und Maximallevel angenommen. Fallen fehlen vollständig. Nur zur Korrektur im Editor verwenden.

**Mauermuster wählen** vergleicht die Farben um die sichtbare Mauerkrone mit anderen Rasterfeldern. Nacheinander auf die Bodenfelder verschiedener Mauerstücke klicken. Ein Rechtsklick schließt einen Vorschlag aus, ein zweiter nimmt ihn wieder auf. Gelbe Vorschläge mit dem Toleranzregler prüfen. Belegte Felder sind ausgeschlossen. **Übernehmen** setzt die Vorschläge gemeinsam, **Zurück** entfernt die gesamte Gruppe. Unterschiedliche Mauertypen, Gelände, Schatten und Verdeckungen können zu Fehltreffern führen. Zur unabhängigen Erkennung mit einem leeren Raster beginnen. Mit dem lokalen Testbild kann der Ablauf über `COC_LAVA_PNG=/pfad/zur/datei.png python3 editor/test_lava.py` geprüft werden. Der Test misst die Bedienung und die Anzahl der Vorschläge, keine Erkennungsgenauigkeit.

### Wiederkehrende Gebäude und Fallen

Im kalibrierten Bild **Ähnliche finden** wählen und auf ein bereits platziertes Objekt klicken. Der Editor vergleicht Bildausschnitte auf dem ungedrehten Raster und markiert freie, ähnlich aussehende Flächen gelb. Ein Klick übernimmt Typ und Level des Musters. Rechtsklick verwirft den Vorschlag. **Suche beenden** entfernt die übrigen Markierungen. Vorschläge gelangen erst nach Bestätigung in den Export. Unterschiedliche Ausrichtungen, Level, verdeckte Objekte und kleine Fallen können die Suche beeinträchtigen.

**RH19-Vergleich** zeigt pro Typ die platzierte Stückzahl und die Zahl aus den beiden mitgelieferten RH19-Beispielen. Ein Klick auf eine Zeile wählt den Typ zum Platzieren aus. Abweichungen sind Hinweise. Die Prüfung bewertet weder Positionen noch die Richtigkeit der Klassifikation.

### Bildserie

**Bildserie laden** öffnet eine Auswahl für bis zu vier Aufnahmen derselben Basis. Dateinamen wie `Base01_0.PNG`, `Base01_90.PNG`, `Base01_180.PNG` und `Base01_270.PNG` verwenden. Die 0°-Aufnahme ist der Bezugspunkt. Winkel bezeichnen Drehungen im Spiel im Uhrzeigersinn. Das Seitenverhältnis muss wie bei Base01 sein (2360 × 1640), Zoom und Ausschnitt sind frei. Nur **Mauern suchen** braucht genau den Ausschnitt von Base01. Die alte Taste „Lavabasis“ ist für den früheren Einzelbildausschnitt.

1. Bei einer anderen Basis erst **Neu** wählen. Eine Serie kann auch zu einem bereits geöffneten Layout hinzugefügt werden.
2. Unter **Aufnahme** wechseln und prüfen, ob Gebäudegrundflächen und Mauern am selben Ort bleiben. Die Bildperspektive ändert sich, das Layout bleibt fest.
3. **Mauern suchen** prüft freie Felder gegen 24 Farbprofile von Base01 und kombiniert pro Feld die beste Übereinstimmung aller Aufnahmen. Gelbe Vorschläge kontrollieren und mit **Übernehmen** platzieren. Die Toleranz startet bei 22. Ein Ansichtswechsel beendet die Suche.
4. **Entwurf sichern** enthält die Bilder. Der Engine-Export enthält nur das Layout. Screenshots und Entwürfe mit Bildern privat halten.

Auf Base01 ergab der Browserlauf 232 Vorschläge mit 0°, 285 mit 0° und 90°, 284 mit 0° und 180° und 321 mit allen vier Aufnahmen. Die Profile stammen aus der 0°-Aufnahme derselben Basis. Das ist eine Funktionsprüfung, keine unabhängige Messung der Genauigkeit. Wiederkehrende Gebäude und Fallen werden nur auf Anforderung in der ausgewählten Ansicht verglichen.

### Korrekturen und Verteidigungsmodi

Mit **Umschalt + Klick** ersetzt der gewählte Typ ein gleich großes Objekt an derselben Stelle. Vorher das Level wählen. **Zurück** stellt Typ, Level und Modus wieder her.

Unter **Verteidigungs-Einstellungen** stehen alle Gebäude, deren Einstellung man im Layout nicht sieht: Infernos, X-Bögen, Zaubertürme, Multi-Gear-Tower, Beschützer, Werkstation, Helden auf den Bannern, Richtungen, Skelettfallen und die Clanburg. Was offen bleibt, würfelt die Engine aus. **Für die KI speichern** legt Layout und Einstellungen in eine Datei. **Nur Layout** ist für den Playground, der die Einstellungen nicht lesen kann. Der Kuchen fehlt in dieser Engine-Version, am nächsten kommt laut Anton die Rocket Artillery. Die Multi-Mörser-Markierung dient nur der Sichtprüfung.

`editor/test_settings.py` prüft diese Felder im Browser.

Für die lokale Prüfung von Base01 v3 mit Python genügt `python3 editor/test_base01.py`. Bei abweichendem Speicherort `COC_BASE01_DIR` auf den Ordner der JSON-Dateien setzen. Weitere Details stehen in [der Projektübergabe](../docs/UEBERGABE-COC-AI.md).
