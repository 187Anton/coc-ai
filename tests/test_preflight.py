"""Checks that run before continuous training starts, resumes or inherits an archive."""
import contextlib
import hashlib
import io
import json
import sys
import unittest
from unittest.mock import patch

import support
import continuous
import continuous_preflight
from continuous_store import Store
from test_dataset import DatasetCase, exchange, load, turned


class PreflightTests(DatasetCase):
    """No engine is started and no output changes unless every check passes."""

    def setUp(self):
        super().setUp()
        self.out = self.root / "run"
        self.engine_started = False
        for target, name, value in (
                (continuous_preflight, "BASES_FOLDER", self.bases),
                (continuous, "revision", lambda root: "fixed"),
                (continuous.multi3, "Engine", self.engine)):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    @contextlib.contextmanager
    def engine(self, workers):
        self.engine_started = True
        yield None

    def run_main(self, *extra):
        argv = ["continuous", "--out", str(self.out), "--history", str(self.root / "history"), *extra]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            continuous.main()

    def assert_blocked(self, message, *extra):
        def snapshot():
            return {str(p.relative_to(self.root)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in self.root.rglob("*") if p.is_file() and not p.name.endswith(("-shm", "-wal"))}
        before = snapshot()
        with patch.object(continuous, "train") as train, self.assertRaisesRegex(SystemExit, message):
            self.run_main(*extra)
        train.assert_not_called()
        self.assertFalse(self.engine_started)
        self.assertEqual(snapshot(), before)

    def archive(self, folder, dataset=True, **changes):
        """An archive as written by a completed round, without results."""
        with patch.object(sys, "argv", ["continuous", "--out", str(folder)]):
            config = dict(continuous.run_config(continuous.parse_arguments()), **changes)
        folder.mkdir()
        store = Store(folder / "experience.sqlite", config, self.inspect() if dataset else None)
        store.report(1, dict(cycle=1))
        (folder / "report.json").write_text(json.dumps([dict(cycle=1)]))
        return store

    def test_valid_dataset_starts_training(self):
        with patch.object(continuous, "train") as train:
            self.run_main()
        self.assertTrue(self.engine_started)
        dataset = train.call_args.args[2]
        self.assertEqual(dataset["Base20"]["group"], "test")

    def test_invalid_dataset_blocks_a_new_run(self):
        self.save("Base20", turned(load("Base04"), 6))
        self.assert_blocked("Preflight failed, nothing was changed.*same layout")
        self.assertFalse(self.out.exists())
        self.save("Base20", load("Base20"))
        (self.bases / "Base05.json").unlink()
        self.assert_blocked("Missing bases")
        self.assertFalse(self.out.exists())

    def test_invalid_dataset_blocks_resume_and_inheritance(self):
        self.archive(self.out).close()
        self.archive(self.root / "source").close()
        self.save("Base19", turned(load("Base11"), 1))
        self.assert_blocked("same layout", "--resume")
        self.out = self.root / "next"
        self.assert_blocked("same layout", "--from-run", str(self.root / "source"))
        self.assertFalse(self.out.exists())

    def test_resume_requires_the_same_dataset_and_settings(self):
        self.archive(self.out).close()
        with patch.object(continuous, "train") as train:
            self.run_main("--resume")
        train.assert_called_once()
        self.engine_started = False
        self.assert_blocked("budget .saved 6, now 5", "--resume", "--budget", "5")
        self.save("Base18", exchange(load("Base18"), "Town Hall", "Army Camp"))
        self.assert_blocked(r"other versions of \['Base18'\]", "--resume")

    def test_inheritance_requires_the_same_training_bases(self):
        source = self.root / "source"
        self.archive(source).close()
        # A corrected validation base does not affect the inherited training data.
        self.save("Base18", exchange(load("Base18"), "Town Hall", "Army Camp"))
        with patch.object(continuous, "train") as train:
            self.run_main("--from-run", str(source))
        train.assert_called_once()
        self.engine_started = False
        self.save("Base08", exchange(load("Base08"), "Town Hall", "Army Camp"))
        self.assert_blocked(r"other versions of \['Base08'\]", "--from-run", str(source))

    def test_inheritance_requires_the_same_split_and_a_completed_round(self):
        source = self.root / "source"
        self.archive(source, bases=dict(training=["Base04", "Base17"])).close()
        self.assert_blocked("Inherited archive does not match this run: bases", "--from-run", str(source))
        self.assert_blocked("No training archive", "--from-run", str(self.root / "missing"))
        (self.root / "empty").mkdir()
        self.archive(self.root / "partial").close()
        (self.root / "partial/report.json").unlink()
        self.assert_blocked("no readable report.json", "--from-run", str(self.root / "partial"))

    def test_archive_without_fingerprint_uses_its_setups(self):
        source = self.root / "source"
        store = self.archive(source, dataset=False)
        env, _ = support.fixture("Base04")
        store.setup("s", "Base04", env.setup)
        store.close()
        with patch.object(continuous, "train") as train:
            self.run_main("--from-run", str(source))
        train.assert_called_once()
        self.engine_started = False
        self.save("Base04", exchange(load("Base04"), "Town Hall", "Army Camp"))
        self.assert_blocked(r"other versions of \['Base04'\]", "--from-run", str(source))

    def test_archive_with_results_of_another_group(self):
        store = self.archive(self.out)
        with store.db:
            store.db.execute("INSERT INTO batches VALUES(1,'strategy:Base17',x'00',1)")
        store.close()
        self.assert_blocked(r"batches contains bases of another group: \['Base17'\]", "--resume")

    def test_history_with_a_held_out_base(self):
        folder = self.root / "history/search"
        folder.mkdir(parents=True)
        manifest = dict(status="completed", privileged=True, split="training", engine="fixed",
                        bases={"Base04": {}, "Base20": {}})
        (folder / "summary.json").write_text(json.dumps(manifest))
        self.assert_blocked(r"marked as training but contains \['Base20'\]")

    def test_existing_output_is_kept(self):
        self.archive(self.out).close()
        self.assert_blocked("already exists")

    def test_changed_battle_setup_blocks_before_writing(self):
        store = self.archive(self.out)
        store.add("a", "Base04", "old setup", {}, dict(valid=False))
        store.close()
        with patch.object(continuous, "train") as train, \
                patch.object(continuous, "setup_for", return_value=(None, None, "new setup")), \
                self.assertRaisesRegex(SystemExit, "battle setup of Base04 has changed"):
            self.run_main("--resume")
        train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
