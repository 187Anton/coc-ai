# Eine neue Basis hinzufügen

So kommt eine Basis vom Spiel bis zur KI. `Base02` steht für den Namen deiner Basis, ohne Leerzeichen.

## 1. Im Spiel

- Vier Screenshots machen: ungedreht, dann im Spiel jeweils um 90° nach rechts drehen. Die ganze Basis muss zu sehen sein, der Zoom ist egal. Dateinamen: `Base02_0.PNG`, `Base02_90.PNG`, `Base02_180.PNG`, `Base02_270.PNG`.
- Einstellungen notieren: Infernos, X-Bögen, Zaubertürme, Beschützer, Helden mit Level, Richtung der Luftfeger und Feuerspucker, Truppen in der Clanburg.
- Die Basis angreifen und den Angriff (oder die Wiederholung) als Video aufnehmen. Die Truppenleiste muss sichtbar sein.

## 2. Im Layout-Editor

1. `editor/index.html` im Browser öffnen, **Bildserie laden**, alle vier Bilder wählen. Das Raster findet der Editor selbst. Es muss genau auf dem Rand der Wiese liegen.
2. **Basis erkennen** klicken und etwa eine halbe Minute warten. Der Editor setzt Gebäude, Mauern und sichtbare Fallen selbst. Gelbe Kästen sind unsicher: Klick übernimmt, Rechtsklick verwirft. Danach alles kurz prüfen, besonders die Level. Unter **RH19-Vergleich** siehst du, was noch fehlt, das setzt du von Hand.
3. **Verteidigungs-Einstellungen** aufklappen und ausfüllen. Was offen bleibt, würfelt die Engine aus.
4. **Entwurf sichern**. Er enthält deine Bilder und bleibt privat, am besten im Ordner `drafts/`. Git lädt diesen Ordner nicht hoch.
5. Stimmt alles, unter **Vorlagen für die Erkennung** auf **Aus dieser Basis lernen** klicken. Die neue `vorlagen.js` ersetzt die alte im Ordner `drafts/`. So kennt der Editor beim nächsten Mal auch neue Skins und Level.
6. **Für die KI speichern**. Das ergibt `Base02.base.json` mit Layout und Einstellungen.

## 3. In das Projekt

Auf dem Mac die Datei nach `data/bases/base02.json` legen und hochladen. Das Repository ist öffentlich, die Basis wird damit sichtbar.

```sh
cd /Users/anton/Projekte/coc-ai
git add data/bases/base02.json
git commit -m "Base02 hinzugefügt"
git push
```

## 4. Prüfen im Codespace

```sh
cd /workspaces/coc-ai
git pull
.venv/bin/python training/test_base.py --base bases/base02.json
```

Oben steht, welche Einstellungen noch ausgewürfelt werden. Darunter spielt das Netz auf der neuen Basis, zum Vergleich auch der Zufall.

## 5. Den Angriff dazu

Damit die KI von deinem Angriff lernt, muss aus dem Video eine Befehlsliste werden (`data/attacks/base02.json`, Aufbau wie `anton_video_attack.json`). Das macht im Moment Claude aus dem Video. Danach prüfen, ob der Angriff in der Engine ähnlich läuft:

```sh
.venv/bin/python attack/human_replay.py --layout data/bases/base02.json --attack data/attacks/base02.json
```

`learn.py` lernt bisher nur auf der Basis aus dem ersten Video. Mehrere Basen gleichzeitig kommen als Nächstes.

**Training oder Test?** `base01.json` ist die Testbasis und wird nie zum Trainieren benutzt. Alle Basen mit eigenem Angriff sind zum Trainieren da.
