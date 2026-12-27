"""Browser test for the English and German search of buildings and clan castle troops. Needs Playwright."""
import json
import os
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/bases/base01.json"

BUILDINGS = {
    "Town Hall": ("town hall", "TH", "Rathaus", "RH"),
    "Wall": ("wall", "Mauer"),
    "Air Defense": ("AIR DEFENSE", "Luftabwehr"),
    "Clan Castle": ("clan castle", "clanburg"),
    "Inferno Tower": ("Inferno", "Infernoturm"),
    "X-Bow": ("x-bow", "xbow", "X-Bogen"),
    "Mortar": ("mortar", "Mörser", "morser"),
    "Builders Hut": ("Builders Hut", "Bauhütte", "BAUHUTTE"),
    "Hero Hall": ("hero hall", "Heldenhalle"),
    "Dark Spell Factory": ("Dark SF", "Dunkle Zauberfabrik", "Dunkle ZF"),
    "EmptyHeroFlag": ("Hero flag", "Flagge"),
    "Giga Bomb": ("giga bomb", "Gigabombe"),
    "Skeleton Trap": ("skeleton", "Skelettfalle"),
}
TROOPS = {
    "Balloon": ("Balloon", "Ballon", "BALLON"),
    "Ice Golem": ("Ice Golem", "icegolem", "Eisgolem"),
    "Archer": ("Archer", "Bogenschützin", "bogenschutzin"),
    "Headhunter": ("headhunter", "Kopfjägerin"),
    "Witch": ("witch", "Hexe"),
    "Valkyrie": ("Valkyrie", "Walküre"),
    "Hog Rider": ("hog rider", "Schweinereiter"),
    "Super Dragon": ("super dragon", "Superdrache"),
}


class SearchTest(unittest.TestCase):
    def setUp(self):
        playwright = sync_playwright().start()
        self.addCleanup(playwright.stop)
        browser = playwright.chromium.launch(executable_path=os.environ.get("CHROME"))
        self.addCleanup(browser.close)
        self.page = browser.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("dialog", lambda dialog: dialog.accept())
        self.page.goto((ROOT / "editor/index.html").as_uri())
        self.page.set_input_files("#json", BASE)
        self.page.wait_for_function("items.length === 500")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def shown_buildings(self):
        return self.page.evaluate(
            "[...document.querySelectorAll('#list button span')].map(e => e.textContent)")

    def save(self):
        with self.page.expect_download() as download:
            self.page.click("#base")
        return json.loads(download.value.path().read_bytes())

    def test_buildings(self):
        everything = self.shown_buildings()
        for name, terms in BUILDINGS.items():
            for term in terms:
                with self.subTest(term):
                    self.page.fill("#search", term)
                    shown = self.shown_buildings()
                    self.assertIn(name, shown)
                    self.assertLess(len(shown), len(everything))
        self.page.fill("#search", "Unbekannt")
        self.assertEqual(self.shown_buildings(), [])
        self.page.fill("#search", "")
        self.assertEqual(self.shown_buildings(), everything)

    def test_troops(self):
        self.page.click("#modesummary")
        for name, terms in TROOPS.items():
            for term in terms:
                with self.subTest(term):
                    self.page.fill("#troopsearch", term)
                    options = self.page.eval_on_selector_all("#troop option", "all => all.map(o => [o.value, o.text])")
                    self.assertIn(name, [value for value, _ in options])
                    for value, text in options:
                        self.assertTrue(text.startswith(value + " · "), text)

    def test_every_alias_belongs_to_a_known_object(self):
        unknown = self.page.evaluate(
            "Object.keys(germanAliases).filter(name => !(name in palette) && !(name in troops))")
        self.assertEqual(unknown, [])
        missed = self.page.evaluate(
            "Object.entries(germanAliases).filter(([name, terms]) => "
            "![terms].flat().every(term => matchesSearch(term, name)))")
        self.assertEqual(missed, [])

    def test_german_search_saves_the_english_name(self):
        original = self.save()
        self.page.click("#modesummary")
        castle = next(value for value in original["defense"]["positions"].values() if isinstance(value, list))
        for name, term in (("Archer", "Bogenschützin"), ("Witch", "Hexe")):
            self.assertIn(name, [troop["name"] for troop in castle])
            self.page.fill("#troopsearch", term)
            self.page.select_option("#troop", name)
            self.page.fill("#troopcount", "1")
            self.page.click("#addtroop")
        saved = self.save()
        castle = next(value for value in saved["defense"]["positions"].values() if isinstance(value, list))
        counts = {troop["name"]: troop["count"] for troop in castle}
        self.assertEqual((counts["Archer"], counts["Witch"]), (1, 1))
        self.assertEqual(saved["layout"], original["layout"])


if __name__ == "__main__":
    unittest.main()
