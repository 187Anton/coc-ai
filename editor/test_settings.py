"""Browser test for the defence settings: set, reject, undo, save, reopen. Needs Playwright."""
import json
import os
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/bases/base01.json"


class SettingsTest(unittest.TestCase):
    def test_settings(self):
        original = json.loads(BASE.read_bytes())
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.environ.get("CHROME"))
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("dialog", lambda dialog: dialog.accept())
            page.goto((ROOT / "editor/index.html").as_uri())
            page.set_input_files("#json", BASE)
            page.wait_for_function("items.length === 500")
            page.click("#modesummary")

            def row(text):
                return page.locator("#settings > .setting", has=page.locator("small", has_text=text)).first

            def save(button):
                with page.expect_download() as download:
                    page.click(button)
                return json.loads(download.value.path().read_bytes())

            # Unveraendert gespeichert kommt genau dieselbe Basis heraus
            self.assertEqual(save("#base"), original)
            # Alle X-Boegen auf einmal, danach zuruecknehmen
            row("Alle: X-Bogen").locator("select").select_option("ground")
            self.assertEqual(list(save("#base")["defense"]["positions"].values()).count("ground"), 4)
            page.click("#undo")
            self.assertEqual(save("#base"), original)
            # Die Clanburg nimmt nicht mehr als 60 Plaetze an
            page.select_option("#troop", "Dragon")
            page.click("#addtroop")
            self.assertIn("passt nicht", page.inner_text("#msg"))
            self.assertEqual(save("#base"), original)
            # Pfeile drehen sich mit der Ansicht, die gespeicherte Richtung bleibt gleich
            page.click("#left")
            self.assertEqual(save("#base"), original)
            # Nur Layout: keine Einstellungen in der Datei fuer den Playground
            self.assertEqual(save("#export"), original["layout"])
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
