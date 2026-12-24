"""Vergleich auf zwei Trainingsbasen. Keine Änderung der Multi2-Gewichte."""
import argparse
import copy
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import torch

from check_env import Engine, LaloEnv, REPO, play_actions, prepare
from lalo_tactics import Controller, Layout
from multi_data import fingerprint, write_json
from policy import LaloNet

RESULTS = REPO / "results/training"
METHODS = ("itzu", "selinho", "multi2", "hybrid")
CHOICES = dict(freeze_gap=(5, 6, 8), entry=range(5), burst=(4, 5, 6, 7), spacing=(1.5, 2., 2.5, 3.),
               delay=(12, 17, 22, 27), aim=(.35, .75, 1.5, 2.5), queen_time=(3., 4., 5.),
               interval=(1.5, 2., 2.5, 3.), roots=(10, 17, 24, 32), tome=(8, 11, 14, 17))


def rank(row):
    return row["stars"], row["destruction"], -len(row["rejected"]), -row["tick"]


def candidates(method, openings, args, index, history):
    # Identische zufällige Startparameter für beide Taktiken, danach eigene Elite.
    rng = random.Random(args.seed + 10007 * index)
    choices = dict(CHOICES, opening=range(openings))
    elite = sorted(history, key=rank, reverse=True)[:min(10, args.batch)]
    seen = {json.dumps(r["params"], sort_keys=True) for r in history}
    batch = []
    for n in range(args.batch):
        seed = args.seed + index * args.batch + n
        if method == "multi2":
            batch.append((seed, {}))
            continue
        for attempt in range(100):
            if elite and n % 5 and attempt < 30:
                params = rng.choice(elite)["params"].copy()
                for key in rng.sample(list(choices), rng.randint(1, 3)):
                    params[key] = rng.choice(choices[key])
            else:
                params = {k: rng.choice(v) for k,v in choices.items()}
                if index == 0 and attempt == 0:
                    params["opening"] = n % openings
                params["style"] = method if method != "hybrid" else ("itzu" if n%2==0 else "selinho")
            key = json.dumps(params, sort_keys=True)
            if key not in seen:
                seen.add(key)
                batch.append((seed, params))
                break
        else:
            raise RuntimeError("Keine neue Variante gefunden")
    return batch


def fight(template, layout, model, method, job):
    seed, params = job
    env = copy.copy(template)
    controller = Controller(env, layout, params) if params else None
    generator = torch.Generator().manual_seed(seed)
    moves = []
    try:
        obs = env.reset()
        while not env.done:
            handoff = (method == "hybrid" and controller.start is not None
                       and env.battle.tick * .016 >= controller.start + 14)
            if controller is None or handoff:
                action = model.choose(obs, env, generator, .7)
            else:
                action = controller.choose()
            card, cell = map(int, action)
            if env.cards[card]["kind"] != "wait":
                moves.append([env.battle.tick, env.cards[card]["name"], cell%50, cell//50])
            obs, _, _, info = env.step((card, cell))
        return dict(info, seed=seed, params=params, actions=env.actions, moves=moves,
                    rejected=env.rejected, entry=controller.entry if controller else None)
    finally:
        env.close()


def save_best(folder, env, best):
    # Der Nachlauf prüft die gespeicherte Befehlsfolge und geht nicht in die Auswahl ein.
    try:
        result = play_actions(env, best["actions"])
        if any(result[key] != best[key] for key in ("stars", "destruction", "tick")):
            raise RuntimeError(f"Abweichung beim Nachspielen: {result}, erwartet {rank(best)}")
        write_json(folder / "best_replay.json", env.battle.recording())
        write_json(folder / "best.json", best)
    finally:
        env.close()


def summary(rows):
    top = max(rows, key=rank)
    return dict(games=len(rows), damage=round(mean(r["destruction"] for r in rows), 2),
                triples=sum(r["stars"] == 3 for r in rows), two_plus=sum(r["stars"] >= 2 for r in rows),
                best_damage=top["destruction"], best_stars=top["stars"],
                unique_orders=len({json.dumps(r["moves"]) for r in rows}),
                rejected=sum(len(r["rejected"]) for r in rows))


def compare(env, layout, model, folder, args):
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index in range(args.generations):
            for method in args.methods:
                dst = folder / method
                dst.mkdir(parents=True, exist_ok=True)
                file = dst / "games.json"
                rows = json.loads(file.read_text()) if file.exists() else []
                if len(rows) > index * args.batch:
                    continue
                jobs = candidates(method, len(layout.openings), args, index, rows)
                def run(job):
                    return fight(env, layout, model, method, job)
                rows.extend(pool.map(run, jobs))
                write_json(file, rows)
                print(folder.name, method, f"Block {index+1}", summary(rows), flush=True)
    for method in args.methods:
        dst = folder / method
        rows = json.loads((dst / "games.json").read_text())
        best = max(rows, key=rank)
        save_best(dst, env, best)
        write_json(dst / "elite.json", sorted(rows, key=rank, reverse=True)[:10])
        results[method] = {"start": summary(rows[:args.batch]), "all": summary(rows)}
    write_json(folder / "summary.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bases", nargs="+", choices=["Base07","Base10"], default=["Base07","Base10"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--net", type=Path, default=RESULTS / "multi2/net_best_validation.pt")
    parser.add_argument("--out", type=Path, default=RESULTS / "multi3")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.generations, args.workers) < 1:
        parser.error("Blockgröße, Blockanzahl und Worker müssen positiv sein")
    if len(set(args.methods)) != len(args.methods) or len(set(args.bases)) != len(args.bases):
        parser.error("Doppelte Methoden oder Basen")
    inputs = {n: REPO / "data/bases" / (n+".json") for n in args.bases}
    for path in ["armies/lalo_army.json", "armies/anton_levels.json"]:
        inputs[path] = REPO / "data" / path
    for name in ("multi3.py", "lalo_tactics.py", "lalo_env.py", "policy.py"):
        inputs[name] = REPO / "training" / name
    model = None
    torch.set_num_threads(1)
    if {"hybrid","multi2"}.intersection(args.methods):
        inputs["net"] = args.net
        saved = torch.load(args.net, map_location="cpu", weights_only=True)
        model = LaloNet(**saved["settings"])
        model.load_state_dict(saved["weights"])
        model.eval()
        print("Multi2 aus Runde", saved.get("round", "?"))
    manifest = dict(inputs=fingerprint(inputs), bases=args.bases, methods=args.methods,
                    seed=args.seed, batch=args.batch, generations=args.generations)
    dest = args.out / "manifest.json"
    if args.resume:
        if not dest.exists() or json.loads(dest.read_text()) != manifest:
            parser.error("Konfiguration oder Eingaben geändert. Neuen Ausgabeordner wählen.")
    else:
        if args.out.exists() and any(args.out.iterdir()):
            parser.error("Ordner belegt. --resume oder neues --out verwenden.")
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(dest, manifest)
    comparison = {"config": manifest, "results": {}}
    with Engine(workers=args.workers) as engine:
        for name in args.bases:
            setup, _ = prepare(engine, "bases/"+name+".json")
            env = LaloEnv(engine, setup)
            layout = Layout(env)
            print(name, len(layout.openings), "Eröffnungen", flush=True)
            results = compare(env, layout, model, args.out/name, args)
            comparison["results"][name] = results
            for method, result in results.items():
                dst = args.out / name / method
                rows = json.loads((dst / "games.json").read_text())
                result["blocks"] = [summary(rows[n:n+args.batch]) for n in range(0,len(rows),args.batch)]
                result["best"] = {k: v for k,v in max(rows, key=rank).items() if k != "actions"}
                print(name, method, result["all"])
            write_json(args.out / "comparison.json", comparison)
    print("Fertig:", args.out / "comparison.json")


if __name__ == "__main__":
    main()
