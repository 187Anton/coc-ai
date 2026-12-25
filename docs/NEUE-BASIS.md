# Eine RH19-Basis hinzufügen

## 1. Layout laden

Im Projektordner mit `python3 editor/server.py --open` den [Editor](../editor/README.md) öffnen. Für einen neuen Entwurf gibt es drei Wege.

- **OpenLayout-Link** unter **Basis per Link** einfügen. Bei einem exakten ID-Treffer stammen die Positionen aus einem lokalen Datensatz. Fehlende Level können durch Maximalwerte ersetzt worden sein.
- **iPad** mit [Layout Bridge](../iPad/README.md) verwenden und den Export mit der Endung `.coccapture.json` über **JSON öffnen** laden.
- **Bildserie** mit möglichst vier vollständigen Ansichten laden. Im Spiel nach jeder Aufnahme 90° im Uhrzeigersinn drehen. Passende Dateinamen sind etwa `Base22_0.PNG`, `Base22_90.PNG`, `Base22_180.PNG` und `Base22_270.PNG`. Die Erkennung benötigt die lokalen Vorlagen in `drafts/vorlagen.js`.

## 2. Gegen das Original prüfen

1. Raster und Bildränder kontrollieren. Gelbe Vorschläge einzeln prüfen. Fehlende oder verdeckte Bereiche anhand weiterer Ansichten ergänzen.
2. Im RH19-Vergleich die Objektzahlen prüfen. Das aktuelle Trainingsformat erwartet 500 Objekte, davon 350 Mauern. Die Anzahl allein bestätigt weder Positionen noch Typen.
3. Level, Infernos, X-Bögen, Zaubertürme, Beschützer, Helden, Richtungen von Luftfegern und Feuerspuckern sowie Clanburg prüfen. Herkunft und angenommene Werte festhalten.
4. Über **Entwurf sichern** eine private Kopie in `drafts/` ablegen. Erst nach der Prüfung mit **Für die KI speichern** exportieren. Für die Basissammlung ist kein Angriffsvideo erforderlich.

## 3. Datensatz zuordnen

Eine freie Nummer wählen, beispielsweise `data/bases/Base22.json`. Nur geprüfte Exporte, die öffentlich sein dürfen, ins Repository aufnehmen. Screenshots, Entwürfe und iPad-Pakete bleiben lokal.

Vor der Zuordnung nach Dubletten suchen, auch nach Drehungen und Spiegelungen. Die zusätzlichen Basen aus [Issue #1](https://github.com/187Anton/coc-ai/issues/1) bleiben für den unabhängigen Vergleich außerhalb der bisherigen Gruppen.

```sh
python3 training/multi_data.py
```

Das Skript prüft die bereits zugeordneten Basen und die Referenzdateien. Es meldet neue Nummern ohne Gruppe und überspringt deren Inhalt. Erst eine explizite Zuordnung in [GROUPS](../training/multi_data.py) nimmt eine Basis in die reguläre Prüfung auf. Base20 und Base21 bleiben für den Abschlusstest reserviert.
