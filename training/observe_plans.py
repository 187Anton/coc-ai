"""Paired open-loop versus observation-driven control of the existing simulator.

The same policy, public layout and starting parameters are used in both paths.
The live policy sees only the filtered EngineStateProvider projection, not the
evaluation environment. No training, hidden-state search or native snapshots.
"""
import argparse
from copy import deepcopy
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import lookahead
import multi3 as m
from base_map import center, BUILDING_ID_OFFSET
from engine_probe import BASES, ENGINE_DIR, revision
from game_state import EngineStateProvider
from lalo_env import CELLS, TROOP_KINDS


class PublicView:
    """Compatibility interface for Controller, independent of the actual battle."""

    def __init__(self, public):
        if public.setup.get("public_hypothesis") not in BASES:
            raise ValueError("Require public setup")
        self.cards = deepcopy(public.cards)
        self.heroes = list(public.heroes)
        self.buildings = deepcopy(public.buildings)
        if any(b["name"] == "Hidden Tesla" or b["kind"] == "trap" for b in self.buildings):
            raise ValueError("Private buildings in public view")
        self.native_ids = [BUILDING_ID_OFFSET + b["id"] for b in self.buildings]
        self.is_tesla = np.zeros(len(self.buildings), dtype=bool)
        self.seen_tesla = self.is_tesla.copy()
        self.deploy_cells = public.deploy_cells.copy()
        self._types = {hero: public._hero_type(hero) for hero in self.heroes}
        self.battle = SimpleNamespace(tick=0, state={})
        self._remaining = None

    def _hero_type(self, hero):
        return self._types[hero]

    @staticmethod
    def _health(state, native_id):
        return state["buildings"].get(native_id, (0, 1, 1))[1]

    def update(self, observation):
        if observation.privileged:
            raise ValueError("Private observation not allowed")
        if observation.army.remaining is None:
            raise ValueError("Incomplete army observation")
        self._remaining = observation.army
        # Match by visible geometry, not by native IDs (the IDs differ between
        # the public and full scenes). Unknown building HP is assumed intact.
        visible = {(b.name, b.x, b.y): b for b in observation.buildings
                   if b.visible is True and b.name != "Hidden Tesla" and b.kind != "trap"}
        buildings = {}
        for native_id, item in zip(self.native_ids, self.buildings):
            b = visible.get((item["name"], *center(item)))
            hp = 1.0 if b is None or b.hp_fraction is None else b.hp_fraction
            if b is not None and b.hp != 0:
                hp = max(.01, hp)  # a rounded zero bar is not a destruction event
            elif b is not None and b.hp == 0:
                hp = 0.
            buildings[native_id] = (0, hp, 1.)
        # Own units only: current public provider has no verified enemy
        # visibility or Tesla-reveal signal. Never forward exact HP or targets.
        actors = [dict(id=u.id, data_id=u.data_id, team=0, x=u.x, y=u.y,
                       hp=max(.01, u.hp_fraction if u.hp_fraction is not None else 1.),
                       max_hp=1.) for u in observation.units
                  if u.team == 0 and u.visible is True and u.hp != 0]
        self.battle.tick = observation.tick
        self.battle.state = dict(actors=actors, buildings=buildings, tick=observation.tick)

    def card_mask(self):
        alive = {a["data_id"] for a in self.battle.state["actors"]}
        return np.array([c["kind"] == "wait" or
                         (self._remaining.count(c["kind"], c["source"]) > 0 and
                          (c["kind"] != "hero_ability" or self._hero_type(c["source"]) in alive))
                         for c in self.cards], dtype=bool)

    def cell_mask(self, card):
        return self.deploy_cells if self.cards[card]["kind"] in TROOP_KINDS else np.ones(CELLS, dtype=bool)


def reactive(actual, public, layout, params):
    """Run controller with only projected observations; actual is execution only."""
    if actual.cards != public.cards:
        raise ValueError("Different action space")
    view = PublicView(public)
    policy = m.Controller(view, layout, deepcopy(params))
    actions, skipped = [], []
    planning_s = 0.
    try:
        actual.reset()
        provider = EngineStateProvider(actual.battle)
        while not actual.done:
            start = perf_counter()
            view.update(provider.observe())
            card, cell = map(int, policy.choose())
            planning_s += perf_counter() - start
            actions.append((card, cell))
            unavailable = not actual.card_mask()[card] or not actual.cell_mask(card)[cell]
            if unavailable:
                skipped.append([actual.battle.tick, card, cell])
                card, cell = 0, 0
            _, _, _, info = actual.step((card, cell), skipped_placement=unavailable)
        return dict(info, planned=actions, rejected=list(actual.rejected), skipped=skipped,
                    planning_s=planning_s)
    finally:
        actual.close()


def metrics(row):
    return {k: row[k] for k in ("stars", "destruction", "tick")} | {
        "skipped": len(row["skipped"]), "rejected": len(row["rejected"])}


def compare(engine, name, args):
    public = m.LaloEnv(engine, lookahead.public_setup(engine, name))
    layout = m.Layout(public)
    full, _ = m.prepare(engine, "bases/"+name+".json")
    actual = m.LaloEnv(engine, full)
    rows = []
    for style in args.methods:
        for seed, params in m.candidates(style, len(layout.openings), args, 0, []):
            prediction = reactive(public, public, layout, params)
            blind = lookahead.evaluate(actual, prediction["planned"])
            live = reactive(actual, public, layout, params)
            row = dict(method=style, seed=seed, params=params,
                       predicted=metrics(prediction), blind=metrics(blind), reactive=metrics(live),
                       star_delta=live["stars"]-blind["stars"],
                       destruction_delta=live["destruction"]-blind["destruction"],
                       planning_s=live["planning_s"], public_actions=prediction["planned"],
                       reactive_actions=live["planned"])
            rows.append(row)
            print(name, style, seed, {k: row[k] for k in ("predicted", "blind", "reactive",
                                                         "star_delta", "destruction_delta", "planning_s")}, flush=True)
    summary = dict(pairs=len(rows), mean_star_delta=mean(r["star_delta"] for r in rows),
                   mean_destruction_delta=mean(r["destruction_delta"] for r in rows),
                   reactive_wins=sum((r["star_delta"], r["destruction_delta"]) > (0, 0) for r in rows),
                   reactive_losses=sum((r["star_delta"], r["destruction_delta"]) < (0, 0) for r in rows),
                   blind_two_plus=sum(r["blind"]["stars"] >= 2 for r in rows),
                   reactive_two_plus=sum(r["reactive"]["stars"] >= 2 for r in rows))
    print(name, "summary", summary, flush=True)
    return dict(rows=rows, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bases", nargs="+", choices=BASES, default=BASES)
    parser.add_argument("--methods", nargs="+", choices=("itzu", "selinho"), default=["itzu"])
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    if args.batch < 1 or len(set(args.methods)) != len(args.methods) or len(set(args.bases)) != len(args.bases):
        parser.error("Require positive batch and unique methods/bases")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(status="running", engine=revision(ENGINE_DIR), project=revision(m.REPO),
                  methods=args.methods, seed=args.seed, batch=args.batch, bases={})
    with args.out.open("x") as file:
        import json
        json.dump(result, file)
    try:
        m.torch.set_num_threads(1)
        with m.Engine(1) as engine:
            for name in args.bases:
                result["bases"][name] = compare(engine, name, args)
                m.write_json(args.out, result)
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        m.write_json(args.out, result)


if __name__ == "__main__":
    main()
