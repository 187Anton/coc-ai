"""Audit saved comparisons by replaying the committed scripts, without new search.

Only the public hypothesis is replayed. Full-world outcomes come from the
existing evaluation logs and never flow into the planner.
"""
import argparse
import gzip
import json
from pathlib import Path
from statistics import mean

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import lookahead
from check_env import Engine, LaloEnv
from engine_live import ENGINE_DIR
from engine_probe import BASES, digest, revision
from multi_data import write_json
from trajectory import frames

METRICS = ("tick", "stars", "destruction")
METHODS = ("itzu", "selinho", "multi2", "hybrid", "lookahead", "lookahead_v2")


def selection_stats(search):
    decisions = search["decisions"] if search else []
    selected = []
    for decision in decisions:
        candidates = decision["candidates"]
        index = decision["selected"]
        scores = [c["score"] for c in candidates]
        winner = candidates[index]
        digests = [c.get("action_digest") for c in candidates]
        # Equal measured scores need not imply identical actions or states.
        selected.append(dict(tick=decision["tick"], commit_tick=decision["commit_tick"],
                             selected=index, score_gain=winner["score"]-scores[0],
                             distinct_scores=len(set(scores)), candidates=len(scores),
                             tied_for_best=sum(abs(s-max(scores)) < 1e-9 for s in scores),
                             selected_params=winner["params"],
                             distinct_action_traces=len(set(digests)) if all(digests) else None))
    return dict(decisions=len(decisions), baseline_selected=sum(d["selected"] == 0 for d in selected),
                all_scores_equal=sum(d["distinct_scores"] == 1 for d in selected),
                tied_winner=sum(d["tied_for_best"] > 1 for d in selected),
                identical_action_traces=sum(d["distinct_action_traces"] == 1 for d in selected),
                decisions_with_trace_data=sum(d["distinct_action_traces"] is not None for d in selected),
                last_commit_tick=selected[-1]["commit_tick"] if selected else None,
                selection=selected)


def audit(engine, run, name, methods):
    if name not in BASES:
        raise ValueError("Only existing experimental bases are supported")
    folder = Path(run) / name
    public = LaloEnv(engine, lookahead.public_setup(engine, name))
    hypothesis = digest(public.setup["document"])
    engine_version = revision(ENGINE_DIR)
    out = {}
    for method in methods:
        source = folder / (method+".json")
        rows = json.loads(source.read_text())
        audited = []
        for row in rows:
            path = folder / f"{method}-{row['seed']}.jsonl.gz"
            with gzip.open(path, "rt") as file:
                header = json.loads(next(file))
            meta = header["metadata"]
            if (meta["base"], meta["method"], meta["policy_seed"]) != (name, method, row["seed"]):
                raise ValueError(f"{path}: mismatched trajectory")
            if meta["hypothesis"] != hypothesis:
                raise ValueError(f"{path}: public layout/document changed since the comparison")
            if not engine_version or meta["engine"] != engine_version:
                raise ValueError(f"{path}: engine revision changed; audit on original engine")
            actual = None
            for actual in frames(path):
                pass
            if actual is None or any(actual[k] != row[k] for k in METRICS):
                raise ValueError(f"{path}: recorded result disagrees with comparison")
            estimate = lookahead.evaluate(public, row["planned"])
            record = dict(seed=row["seed"], predicted={k:estimate[k] for k in METRICS},
                          actual={k:actual[k] for k in METRICS},
                          star_delta=actual["stars"]-estimate["stars"],
                          destruction_delta=actual["destruction"]-estimate["destruction"],
                          public_skipped=len(estimate["skipped"]),
                          actual_skipped=len(row["skipped"]),
                          planning_s=row["planning_s"],
                          search=selection_stats(row.get("search")))
            audited.append(record)
            print(name, method, row["seed"], "public", record["predicted"],
                  "full", record["actual"], "search",
                  {k:v for k,v in record["search"].items() if k != "selection"}, flush=True)
        if not audited:
            raise ValueError(f"{source}: no games")
        out[method] = dict(games=len(audited),
                           public_two_plus=sum(r["predicted"]["stars"] >= 2 for r in audited),
                           full_two_plus=sum(r["actual"]["stars"] >= 2 for r in audited),
                           avg_star_delta=mean(r["star_delta"] for r in audited),
                           avg_damage_delta=mean(r["destruction_delta"] for r in audited),
                           avg_planning_s=mean(r["planning_s"] for r in audited), rows=audited)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["itzu", "lookahead"])
    parser.add_argument("--bases", nargs="+", choices=BASES, default=BASES)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = dict(run=str(args.run), engine=revision(ENGINE_DIR), bases={}, status="running")
    with args.out.open("x") as file:
        json.dump(result, file)
    try:
        with Engine(1) as engine:
            for name in args.bases:
                result["bases"][name] = audit(engine, args.run, name, args.methods)
                write_json(args.out, result)
        result["status"] = "completed"
    except BaseException as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(args.out, result)


if __name__ == "__main__":
    main()
