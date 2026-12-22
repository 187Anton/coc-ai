"""Optional regression test with a local, untracked screenshot of the lava base."""
import base64
import hashlib
import json
import os
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
IMAGE = Path(os.environ.get("COC_LAVA_PNG", HERE.parents[1] / "local-test/COC-Basis-Test.png"))
SHA = "363c9dc60d58f4f90b0b129c7625b60238d3e8eaee9e82aff4215e5e7439dfc2"


@unittest.skipUnless(IMAGE.is_file(), "Set COC_LAVA_PNG to the local test PNG")
class LavaTest(unittest.TestCase):
    def test_multi_sample(self):
        raw = IMAGE.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), SHA)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto((HERE / "index.html").as_uri())
            page.set_input_files("#file", IMAGE)
            page.click("#lava")
            page.click("#scan")
            canvas = page.locator("#grid")
            tile = canvas.bounding_box()["width"] / 44

            def click(x, y, button="left"):
                canvas.click(position={"x": (x + .5)*tile, "y": (y + .5)*tile}, button=button)

            click(17, 25)
            first = page.evaluate("suggestions().length")
            for x, y in [(12, 32), (15, 37), (40, 22), (9, 16), (13, 17), (29, 18), (34, 15)]:
                click(x, y)
            combined = page.evaluate("suggestions().length")
            self.assertGreater(combined, first)
            click(17, 25, "right")
            self.assertEqual(page.evaluate("suggestions().length"), combined - 1)
            click(17, 25, "right")
            page.locator("#tolerance").evaluate(
                "e => {e.value=27;e.dispatchEvent(new Event('input'))}"
            )
            page.click("#accept")
            accepted = page.evaluate("items.length")
            self.assertGreaterEqual(accepted, combined)
            page.click("#undo")
            self.assertEqual(page.evaluate("items.length"), 0)
            with page.expect_download() as save:
                page.click("#save")
            draft = json.loads(save.value.path().read_bytes())
            self.assertEqual(base64.b64decode(draft["photo"].split(",")[1]), raw)
            print("Single / multiple / tolerance 27:", first, combined, accepted)
            browser.close()


if __name__ == "__main__":
    unittest.main()
