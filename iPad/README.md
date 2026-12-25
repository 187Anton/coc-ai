# Layout Bridge für iPad und iPhone

Die App öffnet einen RH19-OpenLayout-Link im Spiel und erstellt eine lokale JSON-Datei für den Mac. Sie fragt keine Supercell-Zugangsdaten ab. Die Layout-ID ist ein Verweis. Für eine unbekannte ID braucht der Mac zusätzlich aufgelöste Daten oder Screenshots.

## Auf dem Gerät starten

1. Auf dem Mac **LayoutBridge.xcodeproj** mit Xcode öffnen. Ein vorhandenes Projekt braucht kein XcodeGen.
2. Unter **Xcode → Settings → Accounts** den eigenen Apple Account hinzufügen, falls nötig. Im Projekt beim Target **LayoutBridge → Signing & Capabilities** das eigene Team wählen. **Automatically manage signing** aktiviert lassen. Falls die Bundle-ID vergeben ist, eine eigene eindeutige ID wählen.
3. Das entsperrte iPad mit dem Mac verbinden und als Ziel auswählen. Falls iPadOS dazu auffordert, den Entwicklermodus auf dem Gerät aktivieren. Mit **⌘R** installieren und starten. Mindestversion ist iPadOS 17.
4. Bei einem kostenlosen Personal Team läuft das Profil nach sieben Tagen ab. Das Gerät erneut verbinden und die App über Xcode wieder installieren.

## Eine Basis übertragen

1. Im Katalog eine Basis auswählen oder einen vollständigen RH19-Link einfügen. Für einen ersten Test mit bekannten Koordinaten **Verteidigung 10** oder **Krieg 1** wählen. In diesem Fall reichen die ID und die lokalen Beispieldateien der Engine.
2. Für einen eigenen Link **In Clash öffnen** wählen. Bei Bedarf im Spiel anmelden. Das Betriebssystem kann zuerst die Supercell-Webseite öffnen. Dort den Spielbutton auswählen.
3. Im Layout-Editor des Spiels eine vollständige Aufnahme im Querformat machen. Optional weitere Aufnahmen nach jeweils 90° Drehung im Uhrzeigersinn hinzufügen. Nicht die fertigen Fotos rotieren. Zurück in Layout Bridge die Bilder den Winkeln zuordnen. Das erste Bild gehört immer nach 0°. Die Screenshots werden erst nach deiner Auswahl übernommen.
4. **Export vorbereiten → Per AirDrop teilen** wählen und den Mac auswählen. Die Datei enthält die ID und die gewählten Bilder. Sie enthält keine aus dem Spiel ausgelesenen Positionen. Bei einem reinen ID-Export bleiben die Bilder leer.
5. Auf dem Mac **editor/Layout-Editor.command** starten. Über **JSON öffnen** die Datei mit der Endung `.coccapture.json` auswählen. Die Bilderkennung läuft lokal. Bei einem Export ohne Bilder sucht der Editor die ID im lokalen Bestand und gegebenenfalls das zugeordnete Katalogbild.
6. Im Editor zwischen den Aufnahmen wechseln und Vorschläge prüfen. Korrekturen über **Entwurf sichern** behalten. Erst nach Prüfung für die KI exportieren. In der App mit **Neue Basis** die aktuelle Auswahl zurücksetzen. Nur der zuletzt eingefügte Link bleibt nach einem Neustart automatisch erhalten.

## Daten und Tests

Der private Katalog in `Resources/open-layout-index.json` ist optional und von Git ausgenommen. Bei einer frischen Kopie im Projektverzeichnis zuerst `python3 editor/update_index.py` ausführen und dann `cp drafts/open-layout-index.json iPad/Resources/`. Anschließend die App neu bauen. Das Projekt funktioniert auch ohne Katalog mit eingefügten Links. Keine Zugangsdaten oder weiteren privaten Dateien im Ordner Resources ablegen.

Falls aufgelöste JSON-Dateien vom Engine-Autor vorliegen, diese auf dem Mac im Projektverzeichnis mit `python3 editor/import_resolved.py /Pfad/zum/Ordner` einlesen. Unterstützt sind Einzeldateien und JSON-Listen im Format der Engine-Beispiele. Der Import prüft ID, Objekttypen, Rathaus, Rastergrenzen und Überlappungen. Er überschreibt keine vorhandenen Einträge. Gespeichert wird in `drafts/resolved/`. Der Vorgang fügt keine Trainingsbasen hinzu.

Für den lokalen Test im Projektverzeichnis:

```sh
swiftc iPad/Sources/Capture.swift iPad/Tests/main.swift -o /tmp/coc-test-bridge
/tmp/coc-test-bridge /tmp/coc-bridge-fixtures ../local-test
node editor/test_capture.cjs /tmp/coc-bridge-fixtures/*.json
python3 -B -m unittest editor.test_open_layout editor.test_server editor.test_import_resolved
```

Der zweite Parameter von `coc-test-bridge` ist optional. Er erwartet die vier lokalen PNG-Dateien von Base01. Die Testdatei mit Bildern enthält eine synthetische Layout-ID und ist ausschließlich zur Prüfung des Imports bestimmt.

[Apple zur kostenlosen Bereitstellung](https://developer.apple.com/help/account/basics/about-your-developer-account/) · [App-Sandbox auf dem iPad](https://support.apple.com/guide/security/security-of-runtime-process-sec15bfe098e/web)
