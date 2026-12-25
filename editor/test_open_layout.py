"""Offline checks for exact ID matching, missing layouts and stale pages."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import quote

if __package__:
    from . import open_layout as ol
    from .server import import_base
else:
    import open_layout as ol
    from server import import_base


class OpenLayoutTest(unittest.TestCase):
    token = "TH19:HV:" + "A" * 31 + "Z"
    path = "/plans/th_19/defence_10.html"
    picture = "/pics/th19_plans/defence/original/th19_defence_10.jpg"
    url = "https://link.clashofclans.com/de?action=OpenLayout&id=" + quote(token)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.index = root / "index.json"
        self.index.write_text(json.dumps({self.token: self.path}))
        self.root = root
        for key, value in (("PRIVATE", root), ("ENGINE", root/"examples"), ("INDEX", self.index)):
            ctx = patch.object(ol, key, value)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.page = ('<a href="' + self.url.replace("&", "&amp;") + '">Open</a>' + self.picture).encode()

    def test_links(self):
        self.assertEqual(ol.identifier(self.url), self.token)
        self.assertEqual(ol.identifier("https://link.clashofclans.com/?id=" + self.token +
                                       "&action=OpenLayout"), self.token)
        for link in (self.url + "&id=other", self.url.replace("19", "18"),
                     self.url.replace(".com", ".com.evil"), self.url.replace("https:", "http:"),
                     self.url.replace("OpenLayout", "OpenClan"), self.url[:-1]):
            with self.subTest(link=link), self.assertRaises(ValueError):
                import_base(link)

    @patch.object(ol, "fetch")
    def test_exact_record_precedes_web(self, fetch):
        v = dict(town_hall_level=19, village_type="home", layout=dict(objects=[{"x":3}]))
        data = dict(input=dict(normalized_identifier=self.token), resolution=dict(status="resolved"), village=v)
        (self.root/"test.json").write_text(json.dumps(data))
        self.assertEqual(import_base(self.url)["record"]["village"], v)
        fetch.assert_not_called()

    @patch.object(ol, "fetch")
    def test_missing_is_local_and_case_sensitive(self, fetch):
        self.assertTrue(import_base(self.url[:-1] + "z")["missing"])
        self.index.write_text(json.dumps({self.token:"/plans/th_19/../../other"}))
        self.assertTrue(import_base(self.url)["missing"])
        fetch.assert_not_called()

    @patch.object(ol, "fetch")
    def test_changed_page_rejected(self, fetch):
        fetch.return_value = self.page.replace(b'Z"', b'X"')
        with self.assertRaisesRegex(ValueError, "veraltet"):
            import_base(self.url)
        fetch.assert_called_once_with(self.path, 2_000_000, ol.GALLERY)

    @patch.object(ol, "fetch")
    def test_image_link_and_localized_page(self, fetch):
        for url in (self.url, "https://" + ol.GALLERY + "/de" + self.path):
            fetch.side_effect = [self.page, b"\xff\xd8\xffjpg"]
            result = import_base(url)
            self.assertEqual(result["layoutId"], self.token)
            self.assertEqual(result["source"], "https://" + ol.GALLERY + self.path)
            self.assertEqual(len(result["images"]), 1)
            fetch.assert_called_with(self.picture, 8_000_000, ol.GALLERY)


if __name__ == "__main__":
    unittest.main()
