"""Bounded V4 archive read/fit microbenchmark; no engine or saved model updates."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import sys
import time

from evaluate_v4 import TRAIN, archive, config_for, git, save_json, unpack


def timed(fn):
    start, cpu = time.perf_counter(), time.process_time()
    value = fn()
    return value, {"wall_s": time.perf_counter()-start, "process_cpu_s": time.process_time()-cpu}


def compact_ranker_rows(db):
    """Read exactly the compressed records consumed by production ranker fitting."""
    batches = {"offline": [], "public": []}
    samples = []
    stats = dict(sqlite_fetch_s=0., decode_s=0., rows=0, bytes=0)
    cursor = db.execute("SELECT id,base,setup,candidate,payload FROM experience ORDER BY rowid")
    while True:
        t = time.perf_counter()
        row = cursor.fetchone()
        stats["sqlite_fetch_s"] += time.perf_counter()-t
        if row is None:
            break
        ident, base, setup, candidate_raw, payload_raw = row
        if base not in TRAIN:
            raise ValueError("Non-training experience in archive")
        t = time.perf_counter()
        candidate, payload = unpack(candidate_raw), unpack(payload_raw)
        stats["decode_s"] += time.perf_counter()-t
        stats["rows"] += 1
        stats["bytes"] += len(candidate_raw)+len(payload_raw)
        # Production fit_ranker only consumes features, validity and outcome.
        # Avoid retaining unrelated large traces in this fitting-only benchmark.
        target = {k: payload[k] for k in ("stars", "destruction", "valid") if k in payload}
        for key, name in (("features","offline"), ("public_features","public")):
            if key in candidate:
                batches[name].append((ident,base,setup,dict(features=candidate[key]),target))
        if len(samples) < 32:
            samples.append((ident, base, setup, candidate, payload))
    return batches, samples, stats


def coarse_representatives(legal):
    """Deterministic legal representative in each 2x2 bin, no tactical heuristic."""
    groups = defaultdict(list)
    for fine in sorted(set(legal)):
        if not 0 <= fine < 2500:
            raise ValueError("Invalid 50x50 cell")
        x,y=fine%50,fine//50
        groups[(x//2,y//2)].append(fine)
    # Every fine tile center in a bin is equidistant to the bin center.
    return {cell: min(group) for group in groups.values() for cell in group}


def grid_precision(static, decisions):
    """Measure coordinate coverage, not tactical quality or training benefit."""
    maps = {"deploy":coarse_representatives(static["deployable_cells"]),
            "spell":coarse_representatives(range(2500))}
    rows = {kind:dict(legal_fine_cells=len(mapping), coarse_bins=len(set(mapping.values())),
                      exact_fine_fraction=len(set(mapping.values()))/len(mapping) if mapping else None,
                      actions=0,exact_actions=0,distance_tiles_sum=0.,max_distance_tiles=0.,
                      illegal_archived_actions=0) for kind,mapping in maps.items()}
    for row in decisions:
        kind=static["cards"][row["card"]]["kind"]
        group="deploy" if kind in ("troop","squad","siege","hero") else "spell" if kind=="spell" else None
        if group is None:
            continue
        cell=row["cell"]
        r=rows[group]
        if cell not in maps[group]:
            r["illegal_archived_actions"]+=1
            continue
        representative=maps[group][cell]
        distance=math.hypot(cell%50-representative%50,cell//50-representative//50)
        r["actions"]+=1
        r["exact_actions"]+=cell==representative
        r["distance_tiles_sum"]+=distance
        r["max_distance_tiles"]=max(r["max_distance_tiles"],distance)
    return rows


def benchmark(run, repo, out, fit_steps, inference_samples):
    with archive(run/"experience.sqlite") as db:
        cfg = config_for(db)["config"]
        cycles = [i for i, in db.execute("SELECT cycle FROM rounds ORDER BY cycle")]
        if not cycles:
            raise ValueError("No complete checkpoint")
        if git(repo,"rev-parse","HEAD") != cfg["project"] or git(repo,"status","--porcelain"):
            raise ValueError("Use a clean project checkout at the archived revision")
        if cfg["bases"]["training"] != list(TRAIN):
            raise ValueError("Unexpected dataset split")
        for folder in ("attack", "training"):
            sys.path.insert(0,str(repo/folder))
        import numpy as np
        import torch
        import continuous
        import continuous_policy as policy
        from continuous_store import pack

        torch.set_num_threads(1)
        torch.manual_seed(cfg["seed"])
        (batches, samples, stats), scan_time = timed(lambda: compact_ranker_rows(db))
        result = dict(project=cfg["project"], source=str(run), cycle=cycles[-1],
                      torch_version=str(torch.__version__), torch_threads=torch.get_num_threads(),
                      scan=dict(stats, **scan_time), fitting={}, scope=(
                          "Training-only, read-only archive scan; compact in-memory ranker fit and "
                          "bounded imitation update on a throwaway model. No native engine calls, "
                          "no new training archive or saved weights."))
        for name, rows in batches.items():
            weights, timing = timed(lambda: continuous.fit_ranker(iter(rows)))
            result["fitting"][name] = dict(timing, records=len(rows),
                                          dimensions=None if weights is None else len(weights))
        # Measure the archive's actual compression format separately from
        # SQLite insertion/commit, using only copied training rows.
        packed, serialization = timed(lambda:[
            (ident,base,setup,pack(candidate),pack(payload))
            for ident,base,setup,candidate,payload in samples])
        result["serialization"] = dict(serialization, rows=len(packed),
                                       compressed_bytes=sum(len(r[3])+len(r[4]) for r in packed))
        scratch = out/"write-probe.sqlite"
        with closing(sqlite3.connect(scratch)) as dest:
            dest.execute("PRAGMA journal_mode=WAL")
            dest.execute("CREATE TABLE experience(id TEXT PRIMARY KEY,base TEXT,setup TEXT,candidate BLOB,payload BLOB)")
            def write():
                for row in packed:
                    with dest:
                        dest.execute("INSERT INTO experience VALUES(?,?,?,?,?)",row)
            _, write_time = timed(write)
        result["sqlite_write_probe"] = dict(write_time, rows=len(packed),
                                           note="Standalone new WAL database, one commit per row; not historical archive writes.")
        # Select the actual final imitation checkpoint's training teacher IDs.
        # Reconstruct only the public fields the encoder needs, from static
        # lesson data rather than creating an environment or using hidden state.
        ckpt = run/f"policy_bc_{cycles[-1]:05}.pt"
        if not ckpt.exists():
            result["policy"] = {"status":"unavailable","reason":"No final imitation checkpoint"}
            return result
        state, load_time = timed(lambda:torch.load(ckpt,map_location="cpu",weights_only=True))
        episodes = defaultdict(list)
        precision = {}
        count = 0
        def read_lessons():
            nonlocal count
            for ident in state.get("teacher_ids",[]):
                row = db.execute("SELECT e.base,l.payload FROM lessons l JOIN experience e ON e.id=l.id WHERE l.id=?", (ident,)).fetchone()
                if row is None:
                    continue
                base, raw = row
                if base not in TRAIN:
                    raise ValueError("Non-training teacher")
                lesson = unpack(raw)
                static = lesson["static"]
                if not lesson["decisions"]:
                    continue
                view = policy.View.__new__(policy.View)
                view.cards = static["cards"]
                view.allowed = np.zeros(2500,dtype=bool)
                view.allowed[static["deployable_cells"]] = True
                episodes[base].append((view,lesson["decisions"]))
                count += len(lesson["decisions"])
                for kind,row in grid_precision(static,lesson["decisions"]).items():
                    key=(base,kind)
                    if key not in precision:
                        precision[key]=row
                    else:
                        old=precision[key]
                        if (old["legal_fine_cells"],old["coarse_bins"]) != (row["legal_fine_cells"],row["coarse_bins"]):
                            raise ValueError("Public masks vary between lessons for the same base")
                        for n in ("actions","exact_actions","distance_tiles_sum","illegal_archived_actions"):
                            old[n]+=row[n]
                        old["max_distance_tiles"]=max(old["max_distance_tiles"],row["max_distance_tiles"])
        _, lesson_time = timed(read_lessons)
        result["policy"] = dict(checkpoint_load=load_time, lesson_read=lesson_time,
                                lessons=sum(map(len,episodes.values())), decisions=count,
                                bases=len(episodes))
        result["grid_precision"] = [dict(base=base,kind=kind,**r,
                 exact_action_fraction=r["exact_actions"]/r["actions"] if r["actions"] else None,
                 mean_distance_tiles=r["distance_tiles_sum"]/r["actions"] if r["actions"] else None)
                 for (base,kind),r in sorted(precision.items())]
        if not episodes:
            result["policy"]["status"]="unavailable"
            return result
        model=policy.LaloNet(**state["settings"])
        model.load_state_dict(state["weights"])
        model.eval()
        frames = [(view,row) for group in episodes.values() for view,rows in group for row in rows]
        take = frames[::max(1,len(frames)//inference_samples)][:inference_samples]
        generator=torch.Generator().manual_seed(cfg["seed"])
        policy.choose(model,take[0][0],take[0][1]["frame"],generator,0.)
        _, encoding=timed(lambda:[v.encode(r["frame"]) for v,r in take])
        _, inference=timed(lambda:[policy.choose(model,v,r["frame"],generator,0.) for v,r in take])
        result["policy"].update(status="completed", encoded_samples=len(take),
                                encoding=encoding, encoding_and_inference=inference)
        loss, fit_time=timed(lambda:policy.train(model,[],cfg["seed"],steps=fit_steps,episodes=episodes))
        result["policy"]["fit"]=dict(fit_time, steps=fit_steps,batch_size=32,loss=loss,
                                     note="Throwaway checkpoint copy; no saved weights or validation use.")
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--fit-steps",type=int,default=8)
    parser.add_argument("--inference-samples",type=int,default=64)
    args=parser.parse_args()
    run,repo,out=(p.resolve() for p in (args.run,args.repo,args.out))
    if (run == out or run in out.parents or not any(a=="results" and b=="evaluation"
            for a,b in zip(out.parts,out.parts[1:]))):
        parser.error("Use a new output directory under results/evaluation, outside the source archive")
    if not 1<=args.fit_steps<=32 or not 1<=args.inference_samples<=256:
        parser.error("Keep fitting and inference probes bounded")
    out.mkdir(parents=True,exist_ok=False)
    result=benchmark(run,repo,out,args.fit_steps,args.inference_samples)
    save_json(out/"archive_profile.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
