# Layout Bridge for iPad and iPhone

The app opens a Town Hall 19 OpenLayout link in the game and packages the link with screenshots for the Mac. It does not ask for game credentials or read positions from the game.

## Install

1. Open `LayoutBridge.xcodeproj` in Xcode.
2. Add your Apple account under **Xcode → Settings → Accounts**. Select your team for the **LayoutBridge** target under **Signing & Capabilities** and keep **Automatically manage signing** enabled. Choose another bundle ID if the existing one is taken.
3. Connect the unlocked device, select it as the destination and press **⌘R**. Enable Developer Mode if the device asks for it. iPadOS or iOS 17 is required.

With a [free developer account](https://developer.apple.com/help/account/basics/about-your-developer-account/), the app has to be installed again after seven days.

## Transfer a base

1. Choose a base from the catalog or paste a complete Town Hall 19 link. **Defense 10** and **War 1** are suitable for a first test because their positions are included with the engine.
2. For other links, open the layout in Clash and take a complete landscape screenshot in the layout editor. For more views, rotate the base 90° clockwise in the game before each capture. Do not rotate the finished images.
3. Return to the app and assign the images to their angles. The first image must be 0°.
4. Select **Prepare export**, then **Share with AirDrop**.
5. On the Mac, start the [layout editor](../editor/README.md) and open the `.coccapture.json` file with **Open JSON**. Check the suggestions before exporting the base.

**New base** clears the current selection. Only the last link is kept after restarting the app.

## Optional catalog

The app works without a catalog. To include one, run these commands in the repository root and build the app again:

```sh
python3 editor/update_index.py
cp drafts/open-layout-index.json iPad/Resources/
```

The catalog is ignored by Git. Do not put credentials or other private files in `Resources`.

## Tests

Run from the repository root on a Mac:

```sh
swiftc iPad/Sources/Capture.swift iPad/Tests/main.swift -o /tmp/coc-test-bridge
/tmp/coc-test-bridge /tmp/coc-bridge-fixtures ../local-test
node editor/test_capture.cjs /tmp/coc-bridge-fixtures/*.json
```

The second argument is optional and expects the four private Base01 screenshots. The test files use a synthetic layout ID.
