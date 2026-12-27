"""Paired, blind transfer of policies and short-horizon search. Never train here."""
import argparse
from pathlib import Path
from time import perf_counter

import torch
import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import multi3
import lookahead
from engine_probe import BASES, ENGINE_DIR, revision, digest, working_tree_dirty
from trajectory import Recorder, frames

SEARCH_METHODS = {"lookahead": 1, "lookahead_v2": 2}


def compare(engine, name, model, args):
    folder = args.out / name
    folder.mkdir()
    public = multi3.LaloEnv(engine, lookahead.public_setup(engine, name))
    layout = multi3.Layout(public)
    full, _ = multi3.prepare(engine, "bases/"+name+".json")
    evaluation = multi3.LaloEnv(engine, full)
    results = {}
    for method in args.methods:
        jobs = multi3.candidates("itzu" if method in SEARCH_METHODS else method,
                            len(layout.openings), args, 0, [])
        rows = []
        for seed, params in jobs:
            meta = dict(base=name, method=method, policy_seed=seed, params=params,
                        engine=revision(ENGINE_DIR), project=revision(multi3.REPO),
                        modifier="legend_three", turn=0, tick_ms=16,
                        hypothesis=digest(public.setup["document"]))
            start = perf_counter()
            if method in SEARCH_METHODS:
                actions, search = lookahead.plan(public, layout, params, budget=args.budget,
                    width=args.width, horizon=args.horizon, interval=args.interval,
                    version=SEARCH_METHODS[method])
            else:
                actions = multi3.fight(public, layout, model, method, (seed, params))["actions"]
                search = None
            elapsed = perf_counter()-start
            path = folder / f"{method}-{seed}.jsonl.gz"
            with Recorder(path, meta) as recorder:
                row = lookahead.evaluate(evaluation, actions, recorder)
            last = None
            for last in frames(path):
                pass
            if any(last[k] != row[k] for k in ("tick","stars","destruction")):
                raise RuntimeError("Trajectory mismatch")
            row.pop("actions")
            row.update(seed=seed, search=search, planned=actions, planning_s=elapsed,
                       bytes=path.stat().st_size)
            rows.append(row)
            multi3.write_json(folder / (method+".json"), rows)
        results[method] = dict(multi3.summary(rows), planning_s=sum(r["planning_s"] for r in rows),
                               skipped=sum(len(r["skipped"]) for r in rows))
        print(name, method, results[method], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--net", type=Path, default=multi3.RESULTS/"multi2/net_best_validation.pt")
    parser.add_argument("--methods", nargs="+", choices=(*multi3.METHODS,*SEARCH_METHODS),
                        default=(*multi3.METHODS,"lookahead"))
    for key, default in dict(batch=1, seed=41, budget=12, width=3, horizon=10, interval=6).items():
        parser.add_argument("--"+key, type=int, default=default)
    args = parser.parse_args()
    if (args.batch < 1 or len(set(args.methods)) != len(args.methods)
            or not args.budget >= args.width >= 2 or not 1 <= args.interval <= args.horizon <= 180):
        parser.error("Check batch, methods, budget >= width >= 2 and 1 <= interval <= horizon <= 180")
    model = None
    torch.set_num_threads(1)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(engine=revision(ENGINE_DIR), project=revision(multi3.REPO),
                  engine_dirty=working_tree_dirty(ENGINE_DIR), project_dirty=working_tree_dirty(multi3.REPO))
    if {"multi2","hybrid"}.intersection(args.methods):
        saved = torch.load(args.net, map_location="cpu", weights_only=True)
        model = multi3.LaloNet(**saved["settings"])
        model.load_state_dict(saved["weights"])
        model.eval()
        config.update(multi3.fingerprint({"net_sha256":args.net}))
    args.out.mkdir(parents=True)
    multi3.write_json(args.out/"config.json", config)
    results = {}
    with multi3.Engine(1) as engine, torch.inference_mode():
        for name in BASES:
            results[name] = compare(engine, name, model, args)
            multi3.write_json(args.out/"summary.json", results)


if __name__ == "__main__":
    main()
