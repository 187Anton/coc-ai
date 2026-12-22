"""Integration test: browser export -> Squads home_village -> original coordinates."""
import json
import sys
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT.parent / "clash-battle-engine"
sys.path.insert(0, str(ENGINE / "tools/village-viewer"))
from village_editor import home_village


def positions(objects):
    return [(o["data"]["global_id"], o["x"], o["y"]) for o in objects]


class EditorTest(unittest.TestCase):
    def test_roundtrip(self):
        samples = sorted((ENGINE / "examples/villages").glob("th19-*.json"))
        self.assertGreaterEqual(len(samples), 2)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page()
            page.goto((ROOT / "editor/index.html").as_uri())
            for path in [*samples, ROOT / "data/bases/meine_basis_max.json"]:
                with self.subTest(path=path):
                    page.reload()
                    page.set_input_files("#json", path)
                    page.wait_for_function("items.length > 0", timeout=5000)
                    with page.expect_download(timeout=5000) as export:
                        page.click("#export")
                    doc = json.loads(export.value.path().read_bytes())
                    objects = home_village(doc, 19)["village"]["layout"]["objects"]
                    original = json.loads(path.read_bytes())
                    if path in samples:
                        self.assertEqual(positions(objects), positions(
                            original["village"]["layout"]["objects"]))
                    else:
                        self.assertEqual(doc, original)
            page.reload()
            grid = page.locator("#grid")
            tile = grid.bounding_box()["width"] / 44
            for expected in [[1, 2], [38, 1], [39, 38], [2, 39]]:
                grid.click(position={"x": 1.5 * tile, "y": 2.5 * tile})
                self.assertEqual(page.evaluate("items.map(i => [i.x, i.y])"), [expected])
                grid.click(button="right", position={"x": 4.5 * tile, "y": 5.5 * tile})
                self.assertEqual(page.evaluate("items.length"), 0)
                page.click("#left")
            page.evaluate("dirty = false")
            page.set_input_files("#json", ROOT / "editor/examples/lava-entwurf.json")
            page.wait_for_function("items.length === 407", timeout=5000)
            result = page.evaluate("""async () => {
                const c = document.createElement('canvas');
                c.width = 2048; c.height = 1423;
                const g = c.getContext('2d');
                g.fillStyle = 'green'; g.fillRect(0,0,c.width,c.height);
                g.fillStyle = 'gray';
                for (let k=0;k<6;k++) {
                    const x=976+(6+k)*877/44, y=55+(10+k)*658/44;
                    g.fillRect(x-14,y-12,28,24);
                }
                calibrate(await image(c.toDataURL()));
                $('lava').click();
                scanWalls({x:8,y:2});
                const free = suggestions().map(i => i.x);
                $('accept').click();
                const after = items.length;
                $('undo').click();
                const before = items.length;
                items = [];
                scanWalls({x:8,y:2});
                return [free, after, before, suggestions().map(i => i.x)];
            }""")
            self.assertEqual(result, [[8, 12], 409, 407, [8, 9, 10, 11, 12, 13]])
            # Repeated objects should require confirmation and respect occupied tiles.
            result = page.evaluate("""() => {
                clearMatches();
                const g = background.getContext("2d");
                g.fillStyle = "black";
                g.fillRect(0,0,S,S);
                for(const col of [3,15,27]){
                    g.fillStyle = "red";
                    g.fillRect(col*T-13,6*T-12,3*T,3*T);
                }
                items = [{x:3,y:6,key:"Spiky Tower",level:2},
                         {x:28,y:7,key:"Wall",level:1}];
                $("find").click();
                review({x:4,y:7},false);
                const before = [items.length, proposals.map(i => [i.x,i.y])];
                review({x:16,y:7},true);
                const afterReject = items.length;
                review({x:4,y:7},false);
                review({x:16,y:7},false);
                const accepted = items.at(-1);
                $("undo").click();
                return [before, afterReject, accepted, items.length];
            }""")
            self.assertEqual(result, [[2, [[15, 6]]], 2,
                                      {"x":15,"y":6,"key":"Spiky Tower","level":2}, 2])
            browser.close()


if __name__ == "__main__":
    unittest.main()
