"""Training on several bases with a fixed validation set (completed study)."""
import argparse
import copy
import json
import time
from pathlib import Path

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
from multi_report import dashboard
from multi_data import ROOT, discover, fingerprint, report, score, write_json
import torch

from improve import Engine, Improver, WARM_UP, save_net, free_memory
from bases import TRAINING, TEST, TURNS, BaseBook, ENGINE_DIR


def dataset():
    groups = discover()
    groups["training"] = {**TRAINING, **groups["training"]}
    groups["validation"] = {**TEST, **groups["validation"]}
    sources = {**groups["training"], **groups["validation"]}
    if len(set(sources.values()) | set(groups["test"].values())) != sum(map(len, groups.values())):
        raise ValueError("A base occurs more than once.")
    paths = {name: ROOT / "data" / src if src.endswith(".json")
             else ENGINE_DIR / "examples/villages" / (src + ".json") for name, src in {**sources, **groups["test"]}.items()}
    for file in ("armies/lalo_army.json", "armies/anton_levels.json", "defenses/defense_video.json"):
        paths[file] = ROOT / "data" / file
    return groups, sources, fingerprint(paths)


def describe(label, result):
    print(label, " | ".join(f"{name} Ø{row['damage']:.1f}% 3★ {row['triples']}/{row['n']}"
                            for name, row in result["bases"].items()), flush=True)


class Multi(Improver):
    def repair_best_net(self):
        # When resuming, restore both best networks from the atomically written checkpoint.
        state = torch.load(self.args.out / "improve.pt", map_location="cpu")
        self.best = state["best"]
        self.baseline = state["baseline"]
        self.export()

    def export(self):
        for kind, model in self.best.items():
            save_net(model, self.args.out / f"net_best_{kind}.pt")
        save_net(self.best["validation"], self.args.out / "net_best.pt")
        write_json(self.args.out / "history.json", self.history)
        write_json(self.args.out / "baseline.json", self.baseline)
        dashboard(self.args.out, self.baseline, self.history, self.best["validation"])

    def commit_round(self):
        save_net(dict(settings=self.net.settings, weights=self.net.state_dict(),
                      critic=self.critic.state_dict(), optimizer=self.optimizer.state_dict(),
                      critic_optimizer=self.critic_optimizer.state_dict(), history=self.history,
                      baseline=self.baseline, best=self.best), self.args.out / "improve.pt")
        self.export()

    def consider(self, kind, result, number):
        value = score(result)
        if kind not in self.best or value > self.best[kind]["score"]:
            self.best[kind] = dict(settings=self.net.settings, weights=copy.deepcopy(self.net.state_dict()),
                                   score=value, round=number)

    def eval_job(self, name, turn, seed):
        # Evaluations must not produce training examples, gradients or critic values.
        def play(env):
            generator = torch.Generator().manual_seed(seed)
            obs, total = env.reset(), 0.0
            while not env.done:
                action = self.net.choose(obs, env, generator, self.args.temperature)
                obs, reward, _, info = env.step(action)
                total += reward
            return dict(info, base=name, turn=turn, reward=round(total, 2))
        return self.book.env(name, turn), play

    def evaluate(self, names, count):
        games = []
        for name in names:
            games.extend(self.play_all([self.eval_job(name, i % TURNS, 100000 + i) for i in range(count)]))
            describe("Evaluation", report(games[-count:]))
        return report(games)

    def train_round(self, names, number):
        self.rng.seed(self.args.seed + number)
        torch.manual_seed(self.args.seed + number)
        played = []
        # Keep only the environments of one base in memory. Each orientation is played exactly once.
        for index, name in enumerate(names, 1):
            if index % 5 == 0:
                print(f"Round {number} · base {index}/{len(names)} · {name}", flush=True)
            jobs = [self.own_job(name, turn) for turn in range(TURNS)]
            played.extend(self.play_all(jobs))
        games, lessons = zip(*played)
        result = report(games)
        self.consider("train", result, number)
        best = max(games, key=lambda g: (g["reward"], -g["tick"]))
        change = self.improve(lessons, train_player=number > WARM_UP)
        return dict(round=number, training=result, change=change), best


def run(trainer, groups, deadline):
    args = trainer.args
    validation = groups["validation"]
    if not args.resume:
        trainer.best = {}
        print("Baseline measurement before learning", flush=True)
        trainer.baseline = {"training": trainer.evaluate(groups["training"], TURNS),
                            "validation": trainer.evaluate(validation, args.exam_games)}
        trainer.consider("validation", trainer.baseline["validation"], 0)
        trainer.commit_round()
    while time.monotonic() < deadline:
        number = len(trainer.history) + 1
        row, best = trainer.train_round(groups["training"], number)
        row["best_reward"] = best["reward"]
        trainer.history.append(row)
        trainer.commit_round()
        stats = row["training"]["total"]
        memory = f" | free RAM {free_memory():.1f} GB" if Path("/proc/meminfo").exists() else ""
        print(f"Round {number}: Ø {stats['damage']:.1f}% | 3★ {stats['triples']}/{stats['n']} "
              f"| reward {stats['reward']:.3f} | change {row['change']:.4f}{memory}", flush=True)
        if best["reward"] > max((r["best_reward"] for r in trainer.history[:-1] if "best_reward" in r), default=-1):
            trainer.save_replay(best, "best_net_replay.json")
        if number % args.exam_every == 0 or time.monotonic() >= deadline:
            validate(trainer, validation)


def validate(trainer, validation):
    row = trainer.history[-1]
    print(f"Validation after round {row['round']}", flush=True)
    row["validation"] = trainer.evaluate(validation, trainer.args.exam_games)
    trainer.consider("validation", row["validation"], row["round"])
    trainer.commit_round()
    top = trainer.best["validation"]
    print(f"Validation {score(row['validation']):.4f}, best network from round {top['round']} "
          f"with {top['score']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, default=ROOT / "results/training/multi1")
    parser.add_argument("--out", type=Path, default=ROOT / "results/training/multi2")
    parser.add_argument("--minutes", type=float, default=120)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--exam-every", type=int, default=5)
    parser.add_argument("--exam-games", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--check", action="store_true", help="Only check the input files")
    mode.add_argument("--final-test", action="store_true", help="One-time evaluation on Base20 and Base21")
    parser.set_defaults(temperature=0.7, seed=1, rate=3e-4, epochs=4)
    args = parser.parse_args()
    if min(args.minutes, args.workers, args.exam_every, args.exam_games) <= 0 or args.exam_games % TURNS:
        parser.error("Values must be positive and --exam-games must be divisible by 8.")
    groups, sources, hashes = dataset()
    config = dict(groups=groups, hashes=hashes, exam_games=args.exam_games, exam_every=args.exam_every,
                  temperature=args.temperature, seed=args.seed, rate=args.rate, epochs=args.epochs)
    for group, names in groups.items():
        print(f"{group} ({len(names)}):", ", ".join(names))
    if args.check:
        return
    folder = args.out
    manifest = folder / "manifest.json"
    if args.resume or args.final_test:
        if not manifest.exists() or json.loads(manifest.read_text()) != config:
            parser.error("The run or its data does not match the manifest. Use a new output folder.")
        if not (folder / "improve.pt").is_file():
            parser.error("No complete checkpoint found.")
        if (folder / "final_test.json").exists():
            parser.error("The final test has already been run. This run is complete.")
    else:
        # After an interruption before the first checkpoint, the baseline measurement may start again.
        if folder.exists() and any(p.name != "manifest.json" for p in folder.iterdir()):
            parser.error("The output folder is not empty. Use --resume or a new --out folder.")
        if not (args.start / "net_best.pt").is_file():
            parser.error(f"Initial network missing in {args.start}")
        folder.mkdir(parents=True, exist_ok=True)
        write_json(manifest, config)
    deadline = time.monotonic() + args.minutes * 60
    with Engine(workers=args.workers) as engine:
        if args.final_test:
            args.start, args.resume = folder, True
            sources = groups["test"]
        trainer = Multi(engine, args)
        trainer.book = BaseBook(engine, sources, cache_limit=TURNS)
        if args.final_test:
            trainer.net.load_state_dict(trainer.best["validation"]["weights"])
            result = trainer.evaluate(sources, 40)
            result["model_round"] = trainer.best["validation"]["round"]
            write_json(folder / "final_test.json", result)
            return
        if args.resume and trainer.history:
            last = trainer.history[-1]
            if "validation" not in last:
                validate(trainer, groups["validation"])
        run(trainer, groups, deadline)
        if trainer.history and "validation" not in trainer.history[-1]:
            validate(trainer, groups["validation"])
        print(f"Saved in {folder}. Report: report.html")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Continue with --resume if improve.pt exists.")
