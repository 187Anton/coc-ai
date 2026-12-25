import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import import_resolved as ingest
else:
    import import_resolved as ingest


class ImportTest(unittest.TestCase):
    def setUp(self):
        self.table = ingest.palette()
        self.token = "TH19:HV:" + "A" * 32
        self.hall = next(gid for gid, spec in self.table.items() if spec["group"] == "hall")
        self.base = dict(input=dict(normalized_identifier=self.token), resolution=dict(status="resolved"),
                         village=dict(village_type="home", town_hall_level=19,
                                      layout=dict(objects=[dict(x=3, y=3, data=dict(global_id=self.hall))])))

    def test_import_lookup_repeat_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ingest.layouts, "PRIVATE", Path(tmp)), \
                patch.object(ingest.layouts, "ENGINE", Path(tmp)/"absent"), patch.object(ingest.layouts, "fetch") as fetch:
            self.assertEqual(ingest.install(self.base, self.table)[0], "hinzugefügt")
            self.assertEqual(ingest.install(self.base, self.table)[0], "bekannt")
            self.base["village"]["layout"]["objects"][0]["x"] = 4
            with self.assertRaises(ValueError):
                ingest.install(self.base, self.table)
            row = ingest.layouts.lookup("https://link.clashofclans.com/?action=OpenLayout&id="+self.token)
            self.assertEqual(row["record"]["village"]["layout"]["objects"][0]["x"], 3)
            fetch.assert_not_called()

    def test_invalid_records(self):
        with self.assertRaises(ValueError):
            ingest.validate({"format":"coc-ai-capture"}, self.table)
        for override in (dict(x=44), dict(y=2), dict(level=1), dict(data={"global_id":-1})):
            sample = json.loads(json.dumps(self.base))
            sample["village"]["layout"]["objects"][0].update(override)
            with self.assertRaises(ValueError):
                ingest.validate(sample, self.table)
        self.base["village"]["layout"]["objects"] *= 2
        with self.assertRaises(ValueError):
            ingest.validate(self.base, self.table)
