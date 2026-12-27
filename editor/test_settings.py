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

            # Saving without changes returns exactly the same base
            self.assertEqual(save("#base"), original)
            # Set all X-Bows at once, then undo
            row("All: X-Bow").locator("select").select_option("ground")
            self.assertEqual(list(save("#base")["defense"]["positions"].values()).count("ground"), 4)
            page.click("#undo")
            self.assertEqual(save("#base"), original)
            # The clan castle holds at most 60 housing spaces
            page.select_option("#troop", "Dragon")
            page.click("#addtroop")
            self.assertIn("does not fit", page.inner_text("#msg"))
            self.assertEqual(save("#base"), original)
            # The arrows rotate with the view, the stored direction stays the same
            page.click("#left")
            self.assertEqual(save("#base"), original)
            # Layout only: no settings in the file for the Playground
            self.assertEqual(save("#export"), original["layout"])
            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
