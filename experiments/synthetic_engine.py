"""Engine connection that uses synthetic_worker.py instead of the native worker.

The setup, army, command compilation, transport and all Python observation code
are the real ones. Only the worker process is replaced. Battle results are
synthetic and must not be compared with native results.
"""
import hashlib
import json
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import _paths  # noqa: F401  (import paths)

import serve
from clash_sim import encode_document
from engine_live import Engine, building_profiles

WORKER = Path(__file__).resolve().with_name("synthetic_worker.py")
TRAP_OFFSET = 503_000_000
BUILDING_OFFSET = 500_000_000


def manifest(scene):
    """Objects of a scene in the form the synthetic worker reads."""
    profiles = building_profiles(scene)
    objects = []
    for item in scene["objects"]:
        if item["kind"] not in ("building", "wall", "trap"):
            continue
        trap = item["kind"] == "trap"
        profile = profiles.get(item["id"], {})
        objects.append(dict(
            native=(TRAP_OFFSET if trap else BUILDING_OFFSET) + item["id"],
            data_id=1_000_000 + zlib.crc32(item["name"].encode()) % 1000,
            name=item["name"], kind=item["kind"], level=max(1, int(item.get("level") or 1)),
            hp=-1 if trap else int(item.get("hitpoints") or 1000),
            x=item["x"] + (item.get("width") or 1) / 2, y=item["y"] + (item.get("height") or 1) / 2,
            dps=float(profile.get("dps", 0)), range=float(profile.get("range", 0)),
            air=bool(profile.get("air")), ground=bool(profile.get("ground"))))
    return dict(objects=objects)


class SyntheticEngine(Engine):
    """Drop-in replacement for engine_live.Engine with synthetic battles.

    tick_us emulates native processor time per simulated tick (0 disables it).
    """

    def __init__(self, workers=1, tick_us=0.0):
        super().__init__(workers)
        self.tick_us = tick_us

    def __enter__(self):
        self.sprites = serve.Sprites(serve.DERIVED / "village-viewer/assets", None)
        self.library = serve.CompositionLibrary(serve.DERIVED / "village-viewer/compositions", self.sprites)
        self.manifests = Path(tempfile.mkdtemp(prefix="synthetic-engine-"))
        self.resources.callback(shutil.rmtree, self.manifests, ignore_errors=True)
        command = ["env", f"SYNTHETIC_TICK_US={self.tick_us}", sys.executable, "-B", str(WORKER),
                   str(self.manifests)]
        self.pool = self.resources.enter_context(serve.ReplayPool(self.workers, worker_command=command))
        return self

    def prepare(self, *args, **kwargs):
        setup = super().prepare(*args, **kwargs)
        self.register(setup)
        return setup

    def register(self, setup):
        """Write the manifest for a setup prepared elsewhere (for example by a cache)."""
        digest = hashlib.sha256(encode_document(setup["document"])).hexdigest()
        path = self.manifests / f"{digest}.json"
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(manifest(setup["scene"])))
            temporary.replace(path)
        return setup
