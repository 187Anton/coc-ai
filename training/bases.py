"""Training and test bases of improve.py and multi2.py.

A network trained on a single base memorises it, so training uses several bases in all eight
orientations. Besides data/bases/ this includes villages shipped with the engine, which are
played as Town Hall 19 at maximum level. The names are stored in run files and must not change.
"""

import contextlib
import copy
import io

from check_env import prepare
from engine_live import ENGINE_DIR
from lalo_env import LaloEnv

VIDEO = "bases/meine_basis_video.json"            # base of the recorded attack used by learn.py
TRAINING = {
    "Video": VIDEO,
    "Base03": "bases/Base03.json",
    "RH16": "th16-52fb465a38439851",
    "RH17": "th17-76f4e8ad7e7993e8",
    "RH18a": "th18-9117ac9f11d4cb08",
    "RH18b": "th18-f3b402dc5280b013",
    "RH19": "th19-2f03efe41b696c5f",
}
# Never used for training
TEST = {
    "Base01": "bases/base01.json",
    "RH19 Test": "th19-7def0011b94c5d93",
}
TURNS = 8


class BaseBook:
    """Create environments on first use and cache them."""

    def __init__(self, engine, sources=None, cache_limit=None):
        self.engine = engine
        self.ready = {}
        self.sources = sources if sources is not None else {**TRAINING, **TEST}
        self.cache_limit = cache_limit

    def env(self, name, turn=0):
        """Fresh environment for a base in one of the eight orientations."""
        if (name, turn) not in self.ready:
            source = self.sources[name]
            defense = "defenses/defense_video.json" if source == VIDEO else None
            path = source if source.endswith(".json") else ENGINE_DIR / "examples/villages" / f"{source}.json"
            with contextlib.redirect_stdout(io.StringIO()):
                setup, _ = prepare(self.engine, path, defense, turn)
            if self.cache_limit and len(self.ready) >= self.cache_limit:
                del self.ready[next(iter(self.ready))]
            self.ready[name, turn] = LaloEnv(self.engine, setup)
        # The copy shares the static maps but has its own battle, so battles can run in parallel.
        return copy.copy(self.ready[name, turn])
