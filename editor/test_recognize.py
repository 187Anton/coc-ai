"""Browser test of the detection: learn from Base01, clear it and detect it again.

Requires Playwright and the private draft drafts/Base01.draft.json. The test checks the complete workflow.
It does NOT measure the detection of other bases, because learning and detection use the same base.
"""
import base64
import json
import os
import tempfile
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "drafts/Base01.draft.json"
TEMPLATES = os.environ.get("COC_TEMPLATES_OUT")  # optional: keep the learned file


@unittest.skipUnless(DRAFT.exists(), "drafts/Base01.draft.json is missing")
class RecognizeTest(unittest.TestCase):
    def test_learn_and_detect(self):
        draft = json.loads(DRAFT.read_bytes())
        truth = draft["layout"]["boards"][0]["items"]
        with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.environ.get("CHROME"))
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("dialog", lambda dialog: dialog.accept())
            # Start without saved templates, so the test does not depend on the drafts folder
            page.route("**/vorlagen.js", lambda route: route.abort())
            page.goto((ROOT / "editor/index.html").as_uri())
            page.set_input_files("#json", DRAFT)
            page.wait_for_function("items.length === 500")
            self.assertTrue(page.is_disabled("#detect"))

            # Learning creates the file vorlagen.js
            page.click("summary:has-text('Detection templates')")
            with page.expect_download(timeout=120_000) as download:
                page.click("#teach")
            text = download.value.path().read_text()
            self.assertIn("window.COC_TEMPLATES", text)
            if TEMPLATES:
                Path(TEMPLATES).write_text(text)

            # Open the same images without objects and detect them
            draft["layout"]["boards"][0]["items"] = []
            empty = Path(folder) / "empty.draft.json"
            empty.write_text(json.dumps(draft))
            page.set_input_files("#json", empty)
            page.wait_for_function("items.length === 0")
            page.click("#detect")
            page.wait_for_function("!busy && items.length > 0", timeout=180_000)
            print(page.inner_text("#msg"))
            found = {(i["key"], i["x"], i["y"]) for i in page.evaluate("items")}
            expected = {(i["key"], i["x"], i["y"]) for i in truth}
            buildings = {i for i in expected if page.evaluate("k => !['wall','trap'].includes(palette[k].group)", i[0])}
            self.assertEqual(buildings - found, set())
            self.assertGreater(len(found & expected), 470)
            self.assertLess(len(found - expected), 15)

            # Accept the suggestions, then undo everything at once
            if page.is_visible("#takeall"):
                guesses = page.evaluate("proposals.length")
                before = page.evaluate("items.length")
                page.click("#takeall")
                self.assertEqual(page.evaluate("items.length"), before + guesses)
                page.click("#undo")
            page.click("#undo")
            self.assertEqual(page.evaluate("items.length"), 0)
            page.click("#redo")

            # The adjusted grid must survive saving and opening
            grids = page.evaluate("views.map(v => v.geo)")
            with page.expect_download() as download:
                page.click("#save")
            saved = Path(folder) / "new.draft.json"
            download.value.save_as(saved)
            page.set_input_files("#json", saved)
            page.wait_for_function("!dirty && historyBack.length === 0")
            self.assertEqual(page.evaluate("views.map(v => v.geo)"), grids)

            # Different zoom and position: the grid must be found automatically
            zoom, left, top = 1.07, 90, 60
            before = page.evaluate("geoOf(0)")
            url = page.evaluate(
                """([zoom, left, top]) => {
                  const c = document.createElement("canvas"), img = views[0].img;
                  [c.width, c.height] = [img.width, img.height];
                  c.getContext("2d").drawImage(img, -left, -top, img.width * zoom, img.height * zoom);
                  return c.toDataURL("image/png");
                }""",
                [zoom, left, top],
            )
            zoomed = Path(folder) / "Zoom_0.png"
            zoomed.write_bytes(base64.b64decode(url.split(",")[1]))
            page.set_input_files("#frames", zoomed)
            page.wait_for_function("views.length === 1 && views[0].geo")
            after = page.evaluate("views[0].geo")
            tile = before["dx"] * zoom
            self.assertAlmostEqual(after["dx"], tile, delta=tile * 0.01)
            self.assertLess(abs(after["x"] - (before["x"] * zoom - left)), tile / 3)
            self.assertLess(abs(after["y"] - (before["y"] * zoom - top)), tile / 3)

            # Other scenery: smooth bright green ground, surrounded by rough meadow of the same color
            result = page.evaluate(
                """() => {
                  const width = 1200, height = 900, geo = { x: 610, y: 130, dx: 9, dy: 6.75 };
                  const rgba = new Uint8ClampedArray(4 * width * height);
                  let seed = 7;
                  for (let y = 0; y < height; y++)
                    for (let x = 0; x < width; x++) {
                      const p = (x - geo.x) / geo.dx, q = (y - geo.y) / geo.dy;
                      const inside = p + q > 0 && q - p > 0 && p + q < 88 && q - p < 88;
                      seed = (seed * 16807) % 2147483647;
                      const noise = inside ? 0 : (seed % 61) - 30;
                      rgba.set([50 + noise, 85 + noise, 21 + noise, 255], 4 * (y * width + x));
                    }
                  return { geo, found: createVision().findGrid({ rgba, width, height }) };
                }"""
            )
            # The fine adjustment (refine) handles half a tile, here 9 pixels, so center and side corner
            # must be at least that accurate.
            found, true = result["found"], result["geo"]
            self.assertLess(abs(found["x"] - true["x"]), 5)
            self.assertLess(abs(found["y"] + 44 * found["dy"] - true["y"] - 44 * true["dy"]), 5)
            self.assertLess(44 * abs(found["dx"] - true["dx"]), 6)
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
