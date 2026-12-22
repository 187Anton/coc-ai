"""Browser-Test der Erkennung: aus Base01 lernen, Base01 leeren, wieder erkennen lassen.

Braucht Playwright und den privaten Entwurf drafts/Base01.draft.json. Der Test prüft, dass alles
zusammenspielt. Er misst NICHT, wie gut fremde Basen erkannt werden, denn gelernt und geprüft wird
hier dieselbe Basis.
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
TEMPLATES = os.environ.get("COC_TEMPLATES_OUT")  # optional: gelernte Datei behalten


@unittest.skipUnless(DRAFT.exists(), "drafts/Base01.draft.json fehlt")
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
            # Ohne gespeicherte Vorlagen starten, damit der Test nicht vom Ordner drafts abhängt
            page.route("**/vorlagen.js", lambda route: route.abort())
            page.goto((ROOT / "editor/index.html").as_uri())
            page.set_input_files("#json", DRAFT)
            page.wait_for_function("items.length === 500")
            self.assertTrue(page.is_disabled("#detect"))

            # Lernen erzeugt die Datei vorlagen.js
            page.click("summary:has-text('Vorlagen für die Erkennung')")
            with page.expect_download(timeout=120_000) as download:
                page.click("#teach")
            text = download.value.path().read_text()
            self.assertIn("window.COC_TEMPLATES", text)
            if TEMPLATES:
                Path(TEMPLATES).write_text(text)

            # Dieselben Bilder ohne Objekte öffnen und erkennen lassen
            draft["layout"]["boards"][0]["items"] = []
            empty = Path(folder) / "leer.draft.json"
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

            # Vorschläge annehmen, dann alles auf einmal zurücknehmen
            if page.is_visible("#takeall"):
                guesses = page.evaluate("proposals.length")
                before = page.evaluate("items.length")
                page.click("#takeall")
                self.assertEqual(page.evaluate("items.length"), before + guesses)
                page.click("#undo")
            page.click("#undo")
            self.assertEqual(page.evaluate("items.length"), 0)
            page.click("#redo")

            # Das nachgezogene Raster muss Speichern und Öffnen überstehen
            grids = page.evaluate("views.map(v => v.geo)")
            with page.expect_download() as download:
                page.click("#save")
            saved = Path(folder) / "neu.draft.json"
            download.value.save_as(saved)
            page.set_input_files("#json", saved)
            page.wait_for_function("!dirty && historyBack.length === 0")
            self.assertEqual(page.evaluate("views.map(v => v.geo)"), grids)

            # Anderer Zoom und verschoben: Das Raster muss sich von allein finden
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
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
