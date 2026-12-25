"""Offline regression tests for the local web import."""
import unittest
from unittest.mock import patch

if __package__:
    from . import server
else:
    import server


class LinkTest(unittest.TestCase):
    page = "https://clash-bases.com/base/th19-example-0123456789abcdef"
    path = "/uploads/bases/th19/base_0123456789abcdef_"
    image = b"RIFF1234WEBPdata"

    @patch.object(server, "fetch")
    def test_gallery(self, fetch):
        html = (self.path + "0_sm.webp " + self.path + "0.webp " +
                self.path.replace("/", r"\/") + "1.webp " +
                self.path.replace("0123456789abcdef", "1111111111111111") + "0.webp")
        fetch.side_effect = [html.encode(), self.image, self.image]
        result = server.import_base(self.page + "?utm_source=test#foo")
        self.assertEqual(len(result["images"]), 2)
        self.assertEqual(result["source"], self.page)
        self.assertEqual([c.args[0] for c in fetch.call_args_list][1:],
                         [self.path+"0.webp",self.path+"1.webp"])

    @patch.object(server, "fetch")
    def test_not_a_proxy(self, fetch):
        for url in ("http://127.0.0.1", self.page.replace(".com", ".com.evil.example"),
                    self.page.replace("https://", "https://me@"),
                    "https://link.clashofclans.com/en?action=OpenLayout&id=TH19",
                    "https://clash-bases.com/base/copy/base_0123456789abcdef",
                    self.page.replace("https:", "http:")):
            with self.subTest(url=url), self.assertRaises(ValueError):
                server.import_base(url)
        fetch.assert_not_called()

    @patch.object(server, "fetch")
    def test_main_only_and_jpeg_fallback(self, fetch):
        fetch.side_effect = [(self.path+"0.jpg").encode(), ValueError(), b"\xff\xd8\xffimage"]
        result = server.import_base(self.page)
        self.assertEqual(len(result["images"]), 1)
        self.assertTrue(result["images"][0].startswith("data:image/jpeg;base64,"))

    @patch.object(server, "fetch")
    def test_direct_and_wrong_type(self, fetch):
        fetch.return_value = self.image
        direct = "https://clash-bases.com" + self.path + "0_lg.webp"
        self.assertEqual(len(server.import_base(direct)["images"]), 1)
        fetch.return_value = b"<html>not an image</html>"
        with self.assertRaises(ValueError):
            server.import_base(direct)
        with self.assertRaises(ValueError):
            server.import_base(self.page)


if __name__ == "__main__":
    unittest.main()
