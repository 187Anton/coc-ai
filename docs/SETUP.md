# Engine setup in a Codespace

The [layout editor](../editor/README.md) and the tests of the data files work without the engine. Battles and training need the private Squads fork of the Clash Battle Engine, game version 19.32.4, on Linux x86-64.

## Files

| Content | Location | Kept after a rebuild |
| --- | --- | --- |
| This repository | `/workspaces/coc-ai` | Yes |
| Engine fork | `/workspaces/clash-battle-engine` | Yes |
| APK 19.32.4 and NDK r30 | `/workspaces/assets/` | Yes |
| Android userland archive | `/workspaces/clash-battle-engine/.tools/game-runtime/android-api34-x86_64.tar` | Yes |
| Android SDK and emulator | `~/android-sdk` | No, only needed to create the archive |

Deleting the Codespace removes everything that is not on GitHub, including checkpoints in `results/`. Keep a copy of the userland archive and important results elsewhere. GitHub deletes stopped Codespaces after 30 days without use by default.

SHA-256 checksums, checked with `sha256sum FILE` on Linux or `shasum -a 256 FILE` on macOS:

- APK: `99b5441d2a85602801d3eedb14f37240641716f6e295c1c8a8dac5809d210bb0`
- Userland archive: `a31e07ee1dda16ae381867e3dcf6136754f2f80face7aebb28191448740a8642`

## Create the environment

### 1. Codespace

Create a Codespace for this repository and allow read access to the private fork. The [setup script](../.devcontainer/setup-engine.sh) clones the fork to `/workspaces/clash-battle-engine`. It leaves an existing engine folder unchanged and stops if that folder has a different origin.

```sh
uname -m                     # x86_64
docker run --rm hello-world
```

### 2. Engine files

Upload the APK and the userland archive to `/workspaces/coc-ai`, then move them. The source of the APK is linked in the engine's `tools/village-viewer/README.md`.

```sh
mkdir -p /workspaces/assets /workspaces/clash-battle-engine/.tools/game-runtime
mv /workspaces/coc-ai/*.apk /workspaces/assets/clash-19.32.4.apk
mv /workspaces/coc-ai/android-api34-x86_64.tar /workspaces/clash-battle-engine/.tools/game-runtime/

cd /workspaces/assets
wget https://dl.google.com/android/repository/android-ndk-r30-linux.zip
unzip -q android-ndk-r30-linux.zip && rm android-ndk-r30-linux.zip
```

Without a copy of the archive, follow [Create the userland archive](#create-the-userland-archive).

### 3. Reference battle

```sh
cd /workspaces/clash-battle-engine
python3 -B tools/clash-replay/verify_reference.py \
  --apk /workspaces/assets/clash-19.32.4.apk \
  --ndk /workspaces/assets/android-ndk-r30 \
  --resident-runtime .tools/game-runtime/android-api34-x86_64.tar
```

The output should contain `"stars": 3, "destruction": 100, "finalTick": 1316`. Repeat this check after updating the engine.

### 4. Web interface and Python environment

```sh
cd /workspaces/clash-battle-engine
bash tools/village-viewer/run_linux.sh --apk /workspaces/assets/clash-19.32.4.apk
```

Open port 8788 from the **Ports** tab and stop the server with Ctrl+C. The first start also creates the engine's Python environment, which the next script uses.

```sh
cd /workspaces/coc-ai
bash training/setup.sh
.venv/bin/python training/check_env.py
```

## Stopping the Codespace

Run `Codespaces: Stop Current Codespace` from the command palette or use [github.com/codespaces](https://github.com/codespaces). A running Codespace uses the monthly quota even when idle. Stopping it also ends any active training run.

## Create the userland archive

This is only needed if no copy of the archive exists. It requires KVM and a temporary Android emulator.

```sh
sudo chmod 666 /dev/kvm   # required again after each restart

sudo apt-get update
sudo apt-get install -y openjdk-21-jdk-headless unzip libx11-6 libx11-xcb1 libxcb1 libxkbfile1 \
  libxcomposite1 libxcursor1 libxdamage1 libxi6 libxrandr2 libxtst6 libxshmfence1 libdrm2 \
  libgbm1 libgl1 libegl1 libnss3 libpulse0 libfontconfig1

mkdir -p ~/android-sdk/cmdline-tools && cd ~/android-sdk/cmdline-tools
wget https://dl.google.com/android/repository/commandlinetools-linux_latest.zip
unzip commandlinetools-linux_latest.zip && mv cmdline-tools latest
export ANDROID_HOME=$HOME/android-sdk
export PATH=$ANDROID_HOME/cmdline-tools/latest/bin:$ANDROID_HOME/platform-tools:$ANDROID_HOME/emulator:$PATH

sdkmanager --licenses
sdkmanager "platform-tools" "emulator" "system-images;android-34;google_apis;x86_64"
echo "no" | avdmanager create avd -n clash_api34 -k "system-images;android-34;google_apis;x86_64"

adb start-server
emulator -avd clash_api34 -no-window -no-audio -no-boot-anim -gpu swiftshader_indirect -no-snapshot &
adb wait-for-device
until [ "$(adb shell getprop sys.boot_completed)" = "1" ]; do sleep 5; done

# Disconnect the emulator. The last command should report "none" after a moment.
adb shell cmd connectivity airplane-mode enable
adb shell svc wifi disable
adb shell svc data disable
adb shell dumpsys connectivity | grep "Active default network"

cd /workspaces/clash-battle-engine
python3 tools/clash-replay/export_bionic.py --android-serial emulator-5554
adb emu kill
```

## Troubleshooting

| Problem | Solution |
| --- | --- |
| Codespace starts in recovery mode | Keep `"moby": false` in `.devcontainer/devcontainer.json`. The package is not available for this image |
| Emulator ends with a segmentation fault | Install the graphics libraries listed above |
| `Unable to connect to adb daemon` | Run `adb start-server` |
| `Active default network: 100` | Wait a moment. The export script checks the connection again |
