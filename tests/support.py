"""Import paths and a synthetic engine fixture shared by the tests.

The fixture uses real layouts, the real army and the real command translation.
Battle states are synthetic, so it does not verify native combat results.
"""
import contextlib
import io
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
for folder in ("attack", "training", "experiments"):
    sys.path.insert(0, str(REPOSITORY / folder))

import multi3
import serve
from engine_live import Battle


class FixtureBattle(Battle):
    def __enter__(self):
        self.actors = []
        return self

    def __exit__(self, *errors):
        pass

    def deploy(self, kind, source, x, y):
        super().deploy(kind, source, x, y)
        if kind in ("hero", "squad", "troop"):
            if kind == "hero":
                source = self.engine.library.groups["heroes"][source]["nativeId"]
            if kind == "squad":
                source = 4000005
            self.actors.append(dict(team=0, data_id=source, x=x, y=y, hp=100, max_hp=100,
                                    id=1+len(self.actors)))

    def step_to(self, tick):
        self.tick = min(tick, self.end_tick)
        actors = self.actors.copy()
        if self.tick < 2400:
            for a in self.actors:
                if a["data_id"] == 4000005:
                    actors.append(dict(a, team=1, data_id=28000001, id=900))
                    break
        self.state = dict(actors=actors, buildings={}, stars=0, destruction=0,
                          tick=self.tick, rejected=[], finished=self.tick >= self.end_tick)
        self.queued.clear()
        return self.state


class FixtureEngine(multi3.Engine):
    def battle(self, setup):
        return FixtureBattle(self, setup)


def fixture(name):
    engine = FixtureEngine()
    engine.sprites = serve.Sprites(serve.DERIVED / "village-viewer/assets", None)
    engine.library = serve.CompositionLibrary(serve.DERIVED / "village-viewer/compositions", engine.sprites)
    with contextlib.redirect_stdout(io.StringIO()):
        setup, _ = multi3.prepare(engine, f"bases/{name}.json")
    env = multi3.LaloEnv(engine, setup)
    return env, multi3.Layout(env)
