"""Optional Base01 integration test. The four local screenshots stay outside Git."""
import json
import os
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
DIR = Path(os.environ.get("COC_BASE01_DIR", HERE.parents[1] / "local-test"))
FILES = [DIR / f"Base01_{angle}.PNG" for angle in (270, 90, 180, 0)]


@unittest.skipUnless(all(p.is_file() for p in FILES), "Set COC_BASE01_DIR to the PNG folder")
class ViewsTest(unittest.TestCase):
    def test_views(self):
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto((HERE / "index.html").as_uri())
            page.set_input_files("#frames", FILES)
            page.click("#auto")
            self.assertEqual(page.evaluate("views.map(v=>v.n)"), [0, 1, 2, 3])
            self.assertEqual(page.evaluate("items.length"), 0)
            counts = page.evaluate("""() => [[0],[0,1],[0,2],[0,1,2,3]].map(ns =>
                Array.from(views[0].errors.keys()).filter(k =>
                    ns.some(n=>views[n].errors[k]<=22)).length)""")
            print("Base01 0, 0+90, 0+180, all:", counts)
            self.assertGreater(min(counts[1:3]), counts[0])
            self.assertGreater(counts[3], max(counts[1:3]))
            page.click("#accept")
            items = page.evaluate("items")
            self.assertEqual(len(items), counts[3])
            for n in (1, 2, 3, 0):
                page.select_option("#angle", str(n))
                self.assertEqual(page.evaluate("items"), items)
            with page.expect_download() as save:
                page.click("#save")
            draft = json.loads(save.value.path().read_bytes())
            self.assertEqual(len(draft["series"]), 3)
            self.assertEqual(draft["layout"]["boards"][0]["items"], items)
            browser.close()


if __name__ == "__main__":
    unittest.main()
