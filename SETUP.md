# SETUP – COC-KI Entwicklungsumgebung

Stand: 22.12.2026 · Engine: private Squads-Fork · Spielversion 19.32.4

## Überblick: Was liegt wo?

| Was | Wo | Bleibt erhalten bei … |
|---|---|---|
| Mein Code (`coc-ai`) | `/workspaces/coc-ai` + GitHub | immer (GitHub) |
| Engine (fremder Code) | `/workspaces/clash-battle-engine` | Stop/Start, Rebuild – **nicht** beim Löschen |
| APK 19.32.4 + NDK r30 | `/workspaces/assets/` | Stop/Start, Rebuild – **nicht** beim Löschen |
| Android-Userland-Archiv | `/workspaces/clash-battle-engine/.tools/game-runtime/android-api34-x86_64.tar` | wie oben – **Sicherung auf dem Mac!** |
| Android SDK + Emulator | `~/android-sdk` | Stop/Start – **nicht** beim Rebuild (wird aber nicht mehr gebraucht) |
| Mit `apt-get` installierte Pakete | System | Stop/Start – **nicht** beim Rebuild |

Fingerabdrücke (SHA-256) zum Prüfen:
- APK: `99b5441d2a85602801d3eedb14f37240641716f6e295c1c8a8dac5809d210bb0`
- Userland-Archiv: `a31e07ee1dda16ae381867e3dcf6136754f2f80face7aebb28191448740a8642`

Prüfen mit `sha256sum DATEI` (Linux) bzw. `shasum -a 256 DATEI` (Mac).

---

## Alltag: Codespace öffnen, arbeiten, stoppen

**Öffnen:** [github.com/codespaces](https://github.com/codespaces) → beim Codespace von `187Anton/coc-ai` auf den Namen klicken (oder „…“ → *Open in browser*). Ein gestoppter Codespace startet dabei automatisch, das dauert ca. 30 Sekunden.

**Engine starten (Weboberfläche):**
```sh
cd /workspaces/clash-battle-engine
bash tools/village-viewer/run_linux.sh --apk /workspaces/assets/clash-19.32.4.apk
```
→ Reiter **Ports** → Port 8788 → Globus-Symbol. Beenden mit `Ctrl+C`.

**Stoppen (nach jeder Session!):**
- Im Codespace: `Cmd+Shift+P` → `Codespaces: Stop Current Codespace`, **oder**
- [github.com/codespaces](https://github.com/codespaces) → „…“ → **Stop codespace**.

Warum: Ein laufender Codespace verbraucht Freistunden (120 Core-Stunden/Monat = 60 h mit 2 Kernen), auch wenn man nichts tut. Er stoppt zwar nach 30 Minuten Leerlauf selbst, aber das kostet jedes Mal eine halbe Stunde.

Achtung: Gestoppte Codespaces, die **30 Tage** nicht benutzt werden, löscht GitHub automatisch. Dann sind APK, NDK und Archiv weg (siehe „Neu aufsetzen“).

Verbrauch prüfen: [github.com/settings/billing](https://github.com/settings/billing) → Codespaces.

---

## Neu aufsetzen (falls der Codespace gelöscht wurde)

### 1. Codespace erstellen
Den Branch mit der aktualisierten Devcontainer-Konfiguration auswählen. Beim Erstellen den Lesezugriff auf die private Squads-Fork erlauben. Das Setup installiert Python 3.12 und Docker und klont die Fork nach `/workspaces/clash-battle-engine`. Ein vorhandenes Engine-Verzeichnis bleibt unverändert. Bei einem abweichenden Git-Ursprung stoppt das Skript mit einem Hinweis.

Bei einem bestehenden Codespace zunächst mit `git -C /workspaces/clash-battle-engine remote get-url origin` prüfen, welche Engine verwendet wird. Lokale Änderungen, APK und Laufzeitarchiv vor einem Wechsel separat sichern. Der Editor funktioniert unabhängig davon.

Prüfen:
```sh
uname -m                     # x86_64
docker run --rm hello-world  # Hello from Docker!
```

### 2. Dateien bereitstellen
```sh
mkdir -p /workspaces/assets
```
- **APK** (vom Mac per Drag & Drop in den Explorer, dann verschieben):
  `mv /workspaces/coc-ai/*.apk /workspaces/assets/clash-19.32.4.apk` → Hash prüfen.
  Quelle: Link in `tools/village-viewer/README.md`, Abschnitt „Start the full application“ (APKMirror, universal APK 19.32.4).
- **NDK r30:**
  ```sh
  cd /workspaces/assets
  wget https://dl.google.com/android/repository/android-ndk-r30-linux.zip
  unzip -q android-ndk-r30-linux.zip && rm android-ndk-r30-linux.zip
  ```
- **Userland-Archiv** (Sicherung vom Mac per Drag & Drop hochladen):
  ```sh
  mkdir -p /workspaces/clash-battle-engine/.tools/game-runtime
  mv /workspaces/coc-ai/android-api34-x86_64.tar /workspaces/clash-battle-engine/.tools/game-runtime/
  ```
  → Hash prüfen. **Ohne Sicherung:** siehe Anhang „Archiv neu erzeugen“.

### 3. Engine prüfen (Referenzkampf)
```sh
cd /workspaces/clash-battle-engine
python3 -B tools/clash-replay/verify_reference.py \
  --apk /workspaces/assets/clash-19.32.4.apk \
  --ndk /workspaces/assets/android-ndk-r30 \
  --resident-runtime .tools/game-runtime/android-api34-x86_64.tar
```
Erwartet: `{"reference": {"stars": 3, "destruction": 100, "finalTick": 1316}, "repeatRuns": 3, ...}`

### 4. Engine-Updates holen
```sh
cd /workspaces/clash-battle-engine && git pull
```
Danach Schritt 3 wiederholen. Bei einer neuen APK-Version braucht es die neue APK.

---

## Anhang: Archiv neu erzeugen (nur wenn die Sicherung fehlt)

Braucht KVM (hat Codespaces) und einen einmaligen Android-Emulator.

```sh
# KVM freigeben (nach jedem Neustart nötig)
sudo chmod 666 /dev/kvm

# Java + Bibliotheken für den Emulator
sudo apt-get update
sudo apt-get install -y openjdk-21-jdk-headless unzip libx11-6 libx11-xcb1 libxcb1 libxkbfile1 \
  libxcomposite1 libxcursor1 libxdamage1 libxi6 libxrandr2 libxtst6 libxshmfence1 libdrm2 \
  libgbm1 libgl1 libegl1 libnss3 libpulse0 libfontconfig1

# Android Command-line Tools (Dateiname mit Unterstrich!)
mkdir -p ~/android-sdk/cmdline-tools && cd ~/android-sdk/cmdline-tools
wget https://dl.google.com/android/repository/commandlinetools-linux_latest.zip
unzip commandlinetools-linux_latest.zip && mv cmdline-tools latest
echo 'export ANDROID_HOME=$HOME/android-sdk' >> ~/.bashrc
echo 'export PATH=$ANDROID_HOME/cmdline-tools/latest/bin:$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH' >> ~/.bashrc
source ~/.bashrc

# Emulator + Android 14 (google_apis = Root möglich)
sdkmanager --licenses
sdkmanager "platform-tools" "emulator" "system-images;android-34;google_apis;x86_64"
echo "no" | avdmanager create avd -n clash_api34 -k "system-images;android-34;google_apis;x86_64"

# Starten (headless, im Hintergrund)
adb start-server
emulator -avd clash_api34 -no-window -no-audio -no-boot-anim -gpu swiftshader_indirect -no-snapshot &
adb wait-for-device
until [ "$(adb shell getprop sys.boot_completed)" = "1" ]; do echo "bootet noch..."; sleep 5; done

# Offline schalten (kurz warten, bis "none" erscheint)
adb shell cmd connectivity airplane-mode enable
adb shell svc wifi disable
adb shell svc data disable
adb shell dumpsys connectivity | grep "Active default network"

# Exportieren und Emulator beenden
cd /workspaces/clash-battle-engine
python3 tools/clash-replay/export_bionic.py --android-serial emulator-5554
adb emu kill
```

---

## Gelernte Stolperfallen

| Problem | Ursache | Lösung |
|---|---|---|
| Recovery Mode beim Erstellen | `python:3.12`-Image = Debian trixie, „moby“ nicht verfügbar | `"moby": false` in der devcontainer.json |
| `unzip` findet nichts | Glob `linux-*` vs. Dateiname `linux_latest` | Tab-Vervollständigung benutzen |
| Emulator: Segmentation fault | Grafikbibliotheken fehlen im Container | `apt-get install` (siehe Anhang) |
| `Unable to connect to adb daemon` | adb-Server lief nicht | `adb start-server` |
| `Active default network: 100` | Flugmodus braucht einen Moment | kurz warten; Exporter prüft selbst |
| Text ins Terminal statt in nano | zsh will alles ausführen | Dateien im Editor (VS Code/PyCharm) bearbeiten |

## Bekannte Grenzen der Engine
- Squads können ausgewählt, aber (noch) nicht abgesetzt werden → Phase 2b.
- Keine Spielgrafiken (Supercell-Eigentum, optional über `--sprite-archive`).
- Heldenfähigkeit: abgesetzte Helden-Karte erneut anklicken → „Activate ability“.

## Nie committen
`*.apk`, `*.tar`, `*.zip`, `.idea/` – stehen in der `.gitignore`.
