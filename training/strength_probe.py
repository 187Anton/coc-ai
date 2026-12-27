"""Privileged, offline capacity benchmark. Never a source of public plans.

Full-layout controller with exact live actor/building rows and known Teslas.
Traps and rosters enter the simulator; existing policy has no direct trap
avoidance rule. Fixed search budget, actual outcome ranking only in training.
"""
import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter
from math import dist

import multi3
from base_map import center, HERO_TYPES
from engine_probe import revision, ENGINE_DIR
from lalo_tactics import Controller, Layout, WARDEN
from lalo_env import TROOP_KINDS
from tactical import FREEZE_RADIUS, HASTE_RADIUS, ROOT_RADIUS

from lookahead import TRAINING_BASES

DEVELOPMENT = TRAINING_BASES
BALLOON = 4_000_005


class DiagnosticController(Controller):
    """Deliberately privileged only in this offline benchmark."""
    def live(self):
        env = self.env
        return [i for i, native in zip(env.buildings, env.native_ids)
                if env._health(env.battle.state, native) > 0]


def snapshot(env, layout, policy):
    state = env.battle.state
    own = [a for a in state["actors"] if a["team"] == 0 and a["hp"] > 0]
    foes = [a for a in state["actors"] if a["team"] == 1 and a["hp"] > 0]
    loons = [a for a in own if a["data_id"] == BALLOON]
    ward = next((a for a in own if a["data_id"] == env._hero_type(WARDEN)), None)
    point = lambda a: (a["x"], a["y"])
    live = [(b, env._health(state, native)) for b, native in zip(env.buildings, env.native_ids)]
    hall = next((hp for b, hp in live if b["name"] == "Town Hall"), None)
    remaining = env.battle.orders.remaining
    return dict(tick=env.battle.tick, stars=state["stars"], destruction=state["destruction"],
                hall_hp_fraction=hall, living_defenses=sum(hp > 0 and layout.defense(b) for b, hp in live),
                air_threat_remaining=sum(layout.base.air_threat(b) * hp for b,hp in live if hp > 0),
                balloons=len(loons), balloon_hp=sum(a["hp"] for a in loons),
                warden_alive=ward is not None,
                warden_deployed=policy.used.get(WARDEN, 0) > 0,
                warden_coverage=(sum(dist(point(a), point(ward)) <= 9 for a in loons)/len(loons)
                                 if ward and loons else None),
                enemies=len(foes), enemy_heroes=sum(a["data_id"] in HERO_TYPES for a in foes),
                troop_cards_left=sum(remaining[c["kind"], c["source"]] for c in env.cards if c["kind"] in TROOP_KINDS),
                spell_cards_left=sum(remaining[c["kind"], c["source"]] for c in env.cards if c["kind"] == "spell"),
                live_heroes=[name for name in env.heroes if any(a["data_id"] == env._hero_type(name) for a in own)],
                opening_hero_hp=sum(a["hp"]/max(1,a["max_hp"]) for a in own
                                    if a["data_id"] in {env._hero_type(h) for h in ("Dragon Duke", "Archer Queen")}),
                main_started=policy.start is not None)


def effect_sample(env, layout, card, cell):
    """Geometric pre-cast coverage, not measured damage or native spell semantics."""
    name = env.cards[card]["name"]
    # Reuse the existing approximate analysis radii, never reconstruct native effects.
    radius = {"Freeze": FREEZE_RADIUS, "Haste": HASTE_RADIUS, "Overgrowth": ROOT_RADIUS}.get(name)
    if radius is None:
        return None
    target = (cell % 50 + .5, cell // 50 + .5)
    actors = env.battle.state["actors"]
    loons = [a for a in actors if a["team"] == 0 and a["hp"] > 0 and a["data_id"] == BALLOON]
    nearby = [b for b,native in zip(env.buildings,env.native_ids)
              if env._health(env.battle.state,native) > 0 and
              layout.defense(b) and dist(center(b),target) <= radius]
    return dict(tick=env.battle.tick, spell=name, radius_estimate=radius,
                balloons_in_radius=sum(dist((a["x"],a["y"]),target) <= radius for a in loons),
                balloons_alive=len(loons), defenses_in_radius=len(nearby),
                air_threat_in_radius=sum(layout.base.air_threat(b) for b in nearby))


def diagnostic(opening, frames, final, *, end_tick, effects=()):
    """Measured symptoms, not causal assertions."""
    with_loons = [f for f in frames if f["balloons"]]
    coverage = [f["warden_coverage"] for f in with_loons if f["warden_coverage"] is not None]
    flags = []
    if final["hall_hp_fraction"] is not None and final["hall_hp_fraction"] > 0:
        flags.append("town_hall_survives")
    if final["tick"] >= end_tick and final["stars"] < 3:
        flags.append("time_limit")
    if final["troop_cards_left"] > 0 and final["stars"] < 3:
        flags.append("unused_troop_cards_at_end")
    if final["spell_cards_left"] > 0 and final["stars"] < 3:
        flags.append("unused_spell_cards_at_end")
    if with_loons and not final["balloons"] and final["living_defenses"] > 0:
        flags.append("balloons_gone_with_defenses_remaining")
    if coverage and mean(coverage) < .5:
        flags.append("low_sampled_warden_coverage")
    if any(f["balloons"] and not f.get("warden_alive", True) for f in frames):
        flags.append("balloons_without_living_warden")
    if any(f["balloons"] and f.get("warden_deployed", False) and not f["warden_alive"] for f in frames):
        flags.append("balloons_after_warden_loss")
    if any(e["spell"] == "Haste" and e["balloons_alive"] and not e["balloons_in_radius"] for e in effects):
        flags.append("haste_no_balloon_in_estimated_radius_at_cast")
    if any(e["spell"] == "Freeze" and not e["defenses_in_radius"] for e in effects):
        flags.append("freeze_no_defense_in_estimated_radius_at_cast")
    return dict(flags=flags, opening=opening, final=final,
                peak_balloons=max((f["balloons"] for f in frames), default=0),
                sampled_warden_coverage=mean(coverage) if coverage else None,
                cast_coverage=list(effects))


def opening_probe(env, layout, params):
    """Same private policy/engine as fight; stop before its first Hound action."""
    policy = DiagnosticController(env, layout, params)
    try:
        env.reset()
        while not env.done:
            action = policy.choose()
            if policy.start is not None:
                if env.cards[action[0]]["name"] != "Ice Hound":
                    raise RuntimeError("Unexpected main-phase transition")
                return dict(opening=snapshot(env, layout, policy), rejected=list(env.rejected),
                            prefix=list(env.actions))
            env.step(action)
        return dict(opening=None, rejected=list(env.rejected), prefix=list(env.actions))
    finally:
        env.close()


def fight(env, layout, seed, params):
    policy = DiagnosticController(env, layout, params)
    frames, moves, effects, opening = [], [], [], None
    start = perf_counter()
    try:
        env.reset()
        next_sample = 0
        while not env.done:
            tick = env.battle.tick
            if tick >= next_sample:
                frames.append(snapshot(env, layout, policy))
                next_sample = tick + 313  # ~5 seconds, measured state only
            before_start = policy.start
            action = policy.choose()
            if before_start is None and policy.start is not None:
                opening = snapshot(env, layout, policy)
            card, cell = map(int, action)
            if env.cards[card]["kind"] != "wait":
                moves.append([tick, env.cards[card]["name"], cell % 50, cell // 50])
                sample = effect_sample(env, layout, card, cell)
                if sample is not None:
                    effects.append(sample)
            _, _, _, info = env.step((card, cell))
        final = snapshot(env, layout, policy)
        frames.append(final)
        return dict(info, privileged=True, source="strength_probe", seed=seed, params=params, actions=list(env.actions),
                    moves=moves, rejected=list(env.rejected), entry=policy.entry,
                    diagnostic=diagnostic(opening, frames, final, end_tick=env.battle.end_tick, effects=effects),
                    frames=frames, protection_events=policy.protection_events, elapsed_s=perf_counter()-start)
    finally:
        env.close()


def compare(engine, name, args):
    if name not in DEVELOPMENT:
        raise ValueError("Privileged benchmark is restricted to training bases")
    setup, _ = multi3.prepare(engine, "bases/"+name+".json")
    env = multi3.LaloEnv(engine, setup)
    layout = Layout(env, diagnostic_full=True)
    results = {}
    for method in args.methods:
        history = []
        folder = args.out / name / method
        folder.mkdir(parents=True)
        for generation in range(args.generations):
            for seed, params in multi3.candidates(method, len(layout.openings), args, generation, history):
                row = fight(env, layout, seed, params)
                history.append(row)
                print(name, method, seed, row["stars"], row["destruction"], row["diagnostic"]["flags"], flush=True)
            multi3.write_json(folder / "games.json", history)
        best = max(history, key=multi3.rank)
        # Replays are explicitly private training material and checked for exact score.
        multi3.save_best(folder, env, best)
        # Store only reproducible, distinct successful training examples. They
        # stay under this explicitly privileged result root, not public planning.
        verified = []
        seen = set()
        for row in history:
            if row["stars"] != 3 or row["destruction"] != 100:
                continue
            signature = tuple(tuple(action) for action in row["moves"])
            if signature in seen:
                continue
            seen.add(signature)
            target = folder / "verified_triples" / str(row["seed"])
            target.mkdir(parents=True)
            multi3.save_best(target, env, row)
            verified.append(row["seed"])
        summary = multi3.summary(history)
        summary["triple_rate"] = summary["triples"] / len(history)
        summary["verified_distinct_triples"] = len(verified)
        summary["verified_triple_seeds"] = verified
        summary["best_diagnostic"] = best["diagnostic"]
        summary["failure_counts"] = {flag: sum(flag in r["diagnostic"]["flags"] for r in history)
            for flag in sorted({f for r in history for f in r["diagnostic"]["flags"]})}
        results[method] = summary
        print(name, method, "strength summary", {k: v for k,v in summary.items() if k != "best_diagnostic"}, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bases", nargs="+", choices=DEVELOPMENT, default=["Base07", "Base10"])
    parser.add_argument("--methods", nargs="+", choices=("itzu", "selinho"), default=["itzu", "selinho"])
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=301)
    args = parser.parse_args()
    if min(args.batch, args.generations) < 1 or len(set(args.bases)) != len(args.bases) or len(set(args.methods)) != len(args.methods):
        parser.error("Positive budget and unique bases/methods required")
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(status="running", privileged=True, split="training", engine=revision(ENGINE_DIR),
                  project=revision(multi3.REPO), batch=args.batch, generations=args.generations, seed=args.seed, bases={})
    multi3.write_json(args.out/"summary.json", result)
    try:
        multi3.torch.set_num_threads(1)
        with multi3.Engine(1) as engine:
            for name in args.bases:
                result["bases"][name] = compare(engine, name, args)
                multi3.write_json(args.out/"summary.json", result)
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        multi3.write_json(args.out/"summary.json", result)


if __name__ == "__main__":
    main()
