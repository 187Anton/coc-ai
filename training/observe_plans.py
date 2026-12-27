"""Paired open-loop versus observation-driven control of the existing simulator.

The same policy, public layout and starting parameters are used in both paths.
The live policy sees only the filtered EngineStateProvider projection, not the
evaluation environment. No training, hidden-state search or native snapshots.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import lookahead
import multi3
from base_map import center, BUILDING_ID_OFFSET
from engine_probe import BASES, ENGINE_DIR, revision
from game_state import EngineStateProvider
from lalo_env import CELLS, TROOP_KINDS
from engine_live import building_profiles


class PublicView:
    """Compatibility interface for Controller, independent of the actual battle."""

    def __init__(self, public, *, visible_combat=False):
        if public.setup.get("public_hypothesis") not in (*lookahead.TRAINING_BASES, *lookahead.VALIDATION_BASES):
            raise ValueError("Require public setup")
        self.visible_combat = visible_combat
        self._revealed = {}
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
        self._building_keys = []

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
        if self.visible_combat:
            for b in observation.buildings:
                if b.name != "Hidden Tesla" or b.kind != "building" or b.visible is not True:
                    continue
                if b.id not in self._revealed:
                    # No private object IDs, positions or exact level. A conservative
                    # catalogue-max threat profile is attached only after observation.
                    item = dict(id=-b.id, name=b.name, kind="building",
                                x=b.x-1, y=b.y-1, width=2, height=2, level=999)
                    self._revealed[b.id] = item
                    self.buildings.append(item)
                    self.native_ids.append(BUILDING_ID_OFFSET+item["id"])
                    self.is_tesla = np.append(self.is_tesla, True)
                    self.seen_tesla = np.append(self.seen_tesla, True)
                visible[(b.name, b.x, b.y)] = b
        buildings = {}
        for native_id, key in self._keys():
            b = visible.get(key)
            hp = 1.0 if b is None or b.hp_fraction is None else b.hp_fraction
            if b is not None and b.hp != 0:
                hp = max(.01, hp)  # a rounded zero bar is not a destruction event
            elif b is not None and b.hp == 0:
                hp = 0.
            buildings[native_id] = (0, hp, 1.)
        # Only explicitly displayed enemy units in the opt-in projection.
        # Never pass exact HP or native target IDs.
        actors = [dict(id=u.id, data_id=u.data_id, team=u.team, x=u.x, y=u.y,
                       hp=max(.01, u.hp_fraction if u.hp_fraction is not None else 1.),
                       max_hp=1.) for u in observation.units
                  if (u.team == 0 or (self.visible_combat and u.team == 1))
                  and u.visible is True and u.hp != 0]
        self.battle.tick = observation.tick
        self.battle.state = dict(actors=actors, buildings=buildings, tick=observation.tick)

    def _keys(self):
        """(native ID, geometry key) per building. Buildings are only appended."""
        if len(self._building_keys) != len(self.buildings):
            self._building_keys = [(native_id, (item["name"], *center(item)))
                                   for native_id, item in zip(self.native_ids, self.buildings)]
        return self._building_keys

    def sync_revealed(self, layout):
        """Attach only observed dynamic targets to a battle-local layout."""
        for item in self._revealed.values():
            if item["id"] not in layout.edge_for:
                layout.edge_for[item["id"]] = layout.base.nearest_cell(center(item))
                layout.base.profiles.update(building_profiles({"objects": [item]}))


    def card_mask(self):
        alive = {a["data_id"] for a in self.battle.state["actors"] if a["team"] == 0}
        return np.array([c["kind"] == "wait" or
                         (self._remaining.count(c["kind"], c["source"]) > 0 and
                          (c["kind"] != "hero_ability" or self._hero_type(c["source"]) in alive))
                         for c in self.cards], dtype=bool)

    def cell_mask(self, card):
        return self.deploy_cells if self.cards[card]["kind"] in TROOP_KINDS else np.ones(CELLS, dtype=bool)


def policy_memory(policy):
    """Only policy bookkeeping, without references to views, layouts or engines."""
    return deepcopy({k: v for k, v in vars(policy).items() if k not in ("env", "layout", "base")})


def first_difference(left, right):
    """First differing requested non-wait command (including its timing)."""
    for i in range(max(len(left), len(right))):
        a = left[i] if i < len(left) else None
        b = right[i] if i < len(right) else None
        if a != b:
            return dict(index=i, public=a, reactive=b)
    return None


def reactive(actual, public, layout, params, *, capture=False, handoff=None, prefix=(), visible_combat=False):
    """Run controller with only projected observations; actual is execution only.

    Optional handoff replays the *public* prefix and restores its policy memory.
    Never restore a simulator state. A skipped/rejected prefix is ineligible.
    """
    if actual.cards != public.cards:
        raise ValueError("Different action space")
    if capture and handoff is not None:
        raise ValueError("Cannot capture a handoff while replaying one")
    if capture and actual is not public:
        raise ValueError("Only public simulation may produce handoff memory")
    # Dynamic observations must never mutate the shared initial public layout.
    if visible_combat:
        layout = deepcopy(layout)
    view = PublicView(public, visible_combat=visible_combat)
    policy = multi3.Controller(view, layout, deepcopy(params))
    actions, skipped, commands = [], [], []
    checkpoints = {}
    planning_s = 0.
    visible_enemy_seen = False
    try:
        actual.capture_visible_combat = visible_combat
        actual.reset(observe=False)
        provider = EngineStateProvider(actual.battle, visible_combat=visible_combat)
        if handoff is not None:
            prefix = prefix[:handoff["steps"]]
            if len(prefix) != handoff["steps"]:
                raise ValueError("Missing public prefix")
            for action in prefix:
                if actual.done:
                    return dict(ineligible="battle_finished_before_handoff")
                card, cell = map(int, action)
                # Process observations so the provider's tracking history stays continuous.
                view.update(provider.observe())
                view.sync_revealed(layout)
                if not actual.card_mask()[card] or not actual.cell_mask(card)[cell]:
                    return dict(ineligible="unavailable_prefix_action", tick=actual.battle.tick)
                if actual.cards[card]["kind"] != "wait":
                    commands.append([actual.battle.tick, actual.cards[card]["name"], cell])
                actual.step((card, cell), observe=False)
                actions.append((card, cell))
                if actual.rejected:
                    return dict(ineligible="rejected_prefix_action", tick=actual.battle.tick)
            if actual.done:
                return dict(ineligible="battle_finished_before_handoff")
            if actual.battle.tick != handoff["tick"]:
                raise RuntimeError("Handoff prefix timing diverged")
            vars(policy).update(deepcopy(handoff["memory"]))
            # Past position belongs to the public hypothesis, not this battle.
            # Do not infer motion across the switch.
            policy.previous = None
        while not actual.done:
            start = perf_counter()
            view.update(provider.observe())
            view.sync_revealed(layout)
            tick = actual.battle.tick
            visible_enemy_seen |= any(a["team"] == 1 for a in view.battle.state["actors"])
            if capture and policy.start is not None and "late" not in checkpoints:
                if tick * .016 >= policy.start + 20:
                    checkpoints["late"] = dict(steps=len(actions), tick=tick,
                                               memory=policy_memory(policy))
            before = policy_memory(policy) if capture and policy.start is None else None
            card, cell = map(int, policy.choose())
            if before is not None and policy.start is not None:
                checkpoints["entry"] = dict(steps=len(actions), tick=tick, memory=before)
            planning_s += perf_counter() - start
            actions.append((card, cell))
            if actual.cards[card]["kind"] != "wait":
                commands.append([tick, actual.cards[card]["name"], cell])
            unavailable = not actual.card_mask()[card] or not actual.cell_mask(card)[cell]
            if unavailable:
                skipped.append([tick, card, cell])
                card, cell = 0, 0
            _, _, _, info = actual.step((card, cell), skipped_placement=unavailable, observe=False)
        return dict(info, planned=actions, rejected=list(actual.rejected), skipped=skipped,
                    planning_s=planning_s, commands=commands, checkpoints=checkpoints,
                    revealed_teslas=len(view._revealed),
                    visible_enemy_seen=visible_enemy_seen)
    finally:
        actual.close()
        actual.capture_visible_combat = False


def metrics(row):
    return {k: row[k] for k in ("stars", "destruction", "tick")} | {
        "skipped": len(row["skipped"]), "rejected": len(row["rejected"])}


def rank_result(result):
    """Fixed lexicographic score: stars, then destruction, then execution errors."""
    return (result["stars"], result["destruction"],
            -result["skipped"], -result["rejected"])


def select_public(predictions):
    """Select by public results only, before evaluating any complete layouts."""
    return max(range(len(predictions)), key=lambda index: rank_result(predictions[index]))


def portfolio_report(rows, public_index):
    """Retrospective sample ceiling, not a deployable selection method."""
    def candidate(index, mode):
        row = rows[index]
        return dict(index=index, method=row["method"], seed=row["seed"],
                    result=row[mode])

    picked = rows[public_index]
    result = dict(candidates=len(rows),
                  public_selection=dict(method=picked["method"], seed=picked["seed"],
                                        index=public_index, predicted=picked["predicted"],
                                        blind=picked["blind"], reactive=picked["reactive"]),
                  triples={mode: sum(r[mode]["stars"] == 3 for r in rows)
                           for mode in ("predicted", "blind", "reactive")},
                  diagnostic_sample_best={})
    for mode in ("blind", "reactive"):
        index = max(range(len(rows)), key=lambda i: rank_result(rows[i][mode]))
        best = candidate(index, mode)
        best["star_gap"] = best["result"]["stars"] - picked[mode]["stars"]
        best["destruction_gap"] = best["result"]["destruction"] - picked[mode]["destruction"]
        result["diagnostic_sample_best"][mode] = best
    return result


def compare(engine, name, args):
    validation = getattr(args, "validation", False)
    visible_combat = getattr(args, "visible_combat", False)
    public = multi3.LaloEnv(engine, lookahead.public_setup(engine, name, validation=validation))
    layout = multi3.Layout(public)
    jobs = []
    for style in args.methods:
        for seed, params in multi3.candidates(style, len(layout.openings), args, 0, []):
            prediction = reactive(public, public, layout, params, capture=getattr(args, "phase_handoffs", False), visible_combat=visible_combat)
            jobs.append((style, seed, params, prediction))
    # Freeze the public winner without even preparing the full evaluation layout.
    public_index = select_public([metrics(prediction) for _, _, _, prediction in jobs])
    print(name, "public selection", jobs[public_index][0], jobs[public_index][1],
          metrics(jobs[public_index][3]), flush=True)
    full, _ = multi3.prepare(engine, "bases/"+name+".json")
    actual = multi3.LaloEnv(engine, full)
    rows = []
    for style, seed, params, prediction in jobs:
        blind = lookahead.evaluate(actual, prediction["planned"])
        live = reactive(actual, public, layout, params, visible_combat=visible_combat)
        row = dict(base=name, method=style, seed=seed, params=params,
                   predicted=metrics(prediction), blind=metrics(blind), reactive=metrics(live),
                   star_delta=live["stars"]-blind["stars"],
                   destruction_delta=live["destruction"]-blind["destruction"],
                   planning_s=live["planning_s"], revealed_teslas=live["revealed_teslas"],
                   visible_enemy_seen=live["visible_enemy_seen"], public_actions=prediction["planned"],
                   reactive_actions=live["planned"],
                   first_difference=first_difference(prediction["commands"], live["commands"]))
        if getattr(args, "phase_handoffs", False):
            row["handoffs"] = {}
            for phase in ("entry", "late"):
                point = prediction["checkpoints"].get(phase)
                if point is None:
                    row["handoffs"][phase] = dict(ineligible="no_public_checkpoint")
                    continue
                if prediction["skipped"] and any(s[0] < point["tick"] for s in prediction["skipped"]):
                    row["handoffs"][phase] = dict(ineligible="public_prefix_skipped")
                    continue
                # Rejected commands have no timestamps in the older environment;
                # conservatively exclude the public plan rather than copy bad memory.
                if prediction["rejected"]:
                    row["handoffs"][phase] = dict(ineligible="public_plan_rejected")
                    continue
                hybrid = reactive(actual, public, layout, params, handoff=point,
                                  prefix=prediction["planned"], visible_combat=visible_combat)
                if "ineligible" in hybrid:
                    row["handoffs"][phase] = hybrid
                else:
                    row["handoffs"][phase] = dict(**metrics(hybrid), handoff_tick=point["tick"],
                        prefix_steps=point["steps"], star_delta=hybrid["stars"]-blind["stars"],
                        destruction_delta=hybrid["destruction"]-blind["destruction"],
                        actions=hybrid["planned"])
            print(name, style, seed, "handoffs",
                  {k: {a: b for a, b in v.items() if a != "actions"} for k, v in row["handoffs"].items()},
                  flush=True)
        rows.append(row)
        print(name, style, seed, {k: row[k] for k in ("predicted", "blind", "reactive",
                                                     "star_delta", "destruction_delta", "planning_s", "first_difference", "revealed_teslas", "visible_enemy_seen")}, flush=True)
    summary = summarize(rows, phases=getattr(args, "phase_handoffs", False))
    portfolio = portfolio_report(rows, public_index)
    print(name, "summary", summary, flush=True)
    print(name, "portfolio", portfolio, flush=True)
    return dict(rows=rows, summary=summary, portfolio=portfolio)


def summarize(rows, *, phases=False):
    """Matched comparisons; excluded handoffs have no effect on their means."""
    summary = dict(pairs=len(rows), mean_star_delta=mean(r["star_delta"] for r in rows),
                   mean_destruction_delta=mean(r["destruction_delta"] for r in rows),
                   reactive_wins=sum((r["star_delta"], r["destruction_delta"]) > (0, 0) for r in rows),
                   reactive_losses=sum((r["star_delta"], r["destruction_delta"]) < (0, 0) for r in rows),
                   blind_two_plus=sum(r["blind"]["stars"] >= 2 for r in rows),
                   reactive_two_plus=sum(r["reactive"]["stars"] >= 2 for r in rows),
                   unique_public_plans=len({(r["base"], json.dumps(r["public_actions"])) for r in rows}),
                   unique_script_pairs=len({(r["base"], json.dumps(r["public_actions"]),
                                              json.dumps(r["reactive_actions"])) for r in rows}),
                   outcomes={mode: dict(mean_stars=mean(r[mode]["stars"] for r in rows),
                                        mean_destruction=mean(r[mode]["destruction"] for r in rows),
                                        triples=sum(r[mode]["stars"] == 3 for r in rows))
                             for mode in ("blind", "reactive")})
    if phases:
        summary["handoffs"] = {}
        for phase in ("entry", "late"):
            matched = [(r["blind"], r["handoffs"][phase]) for r in rows
                       if "ineligible" not in r["handoffs"][phase]]
            deltas = [(h["star_delta"], h["destruction_delta"]) for _, h in matched]
            summary["handoffs"][phase] = dict(
                eligible=len(matched), excluded=len(rows)-len(matched),
                mean_star_delta=mean(d[0] for d in deltas) if deltas else None,
                mean_destruction_delta=mean(d[1] for d in deltas) if deltas else None,
                wins=sum(d > (0, 0) for d in deltas), losses=sum(d < (0, 0) for d in deltas),
                matched_blind_stars=mean(b["stars"] for b, _ in matched) if matched else None,
                matched_blind_destruction=mean(b["destruction"] for b, _ in matched) if matched else None,
                mean_stars=mean(h["stars"] for _, h in matched) if matched else None,
                mean_destruction=mean(h["destruction"] for _, h in matched) if matched else None,
                triples=sum(h["stars"] == 3 for _, h in matched))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--bases", nargs="+", choices=BASES, default=BASES)
    group.add_argument("--validation", action="store_true",
                       help="Evaluate unchanged policies on Base17–19, never final-test bases")
    parser.add_argument("--methods", nargs="+", choices=("itzu", "selinho"), default=["itzu"])
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--phase-handoffs", action="store_true")
    parser.add_argument("--visible-combat", action="store_true", help="Opt-in viewer-renderable enemies and observed Tesla pulses")
    args = parser.parse_args()
    if args.validation:
        args.bases = lookahead.VALIDATION_BASES
    if args.batch < 1 or len(set(args.methods)) != len(args.methods) or len(set(args.bases)) != len(args.bases):
        parser.error("Require positive batch and unique methods/bases")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(status="running", engine=revision(ENGINE_DIR), project=revision(multi3.REPO),
                  methods=args.methods, seed=args.seed, batch=args.batch, phase_handoffs=args.phase_handoffs,
                  split="validation" if args.validation else "development", visible_combat=args.visible_combat, bases={})
    with args.out.open("x") as file:
        json.dump(result, file)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as engine:
            if args.visible_combat:
                result["visibility_capabilities"] = dict(
                    actor_visuals=getattr(engine.pool, "actor_visuals_available", False),
                    projectile_frames=getattr(engine.pool, "projectile_frames_available", False))
                print("visibility capabilities", result["visibility_capabilities"], flush=True)
            for name in args.bases:
                result["bases"][name] = compare(engine, name, args)
                multi3.write_json(args.out, result)
        rows = [r for base in result["bases"].values() for r in base["rows"]]
        result["summary"] = summarize(rows, phases=args.phase_handoffs)
        result["by_method"] = {method: summarize([r for r in rows if r["method"] == method],
                                                phases=args.phase_handoffs) for method in args.methods}
        print("overall", result["summary"], flush=True)
        for method, summary in result["by_method"].items():
            print("overall", method, summary, flush=True)
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        multi3.write_json(args.out, result)


if __name__ == "__main__":
    main()
