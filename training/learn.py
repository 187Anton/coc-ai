#!/usr/bin/env python3
"""Imitation learning from the recorded attack and from the best own games.

Start: play perturbed versions of the recorded attack and collect the games.
Each round:
  1. Select the best games as examples and train the network to imitate them.
  2. Let the network play. A teacher that knows the plan of an example records the correct
     action for every state the network reaches (dataset aggregation). Without it the network
     only sees states in which the plan was followed exactly and does not recover from delays.
  3. Mutate examples to add variety, then add all games to the collection.

The "network" column shows what the network achieves on its own, while the best game also
reflects luck. "off by" is the distance to the examples in cells and seconds. The training uses
one base, so the result does not generalise to other bases.

Ctrl+C keeps the state of the last complete round. Continue with --resume.
"""

import argparse
import json
import math
import queue
import random
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from check_env import human_orders, load, play_actions, play_human, prepare
from human_replay import wobble
from engine_live import TICKS_PER_SECOND, Engine, ticks
from lalo_env import CELLS, MAP_SIZE, PLACE_TICKS, REPO, WAIT_TICKS, LaloEnv
from policy import LaloNet

WAIT_KEEP = 0.35         # share of waiting decisions that is kept, because waiting dominates
WAIT_WEIGHT = 1 / WAIT_KEEP   # restores the original balance in the loss
CORRECTION_ROUNDS = 3    # number of recent rounds whose corrections are kept
# Stored in games.jsonl, needed to resume existing runs
REFERENCE_ORIGIN, NETWORK_ORIGIN, MUTATION_ORIGIN = "Anton", "Netz", "Mutation"


class Teacher:
    """Give the next action of an example's plan for any state.

    Times are relative to the last own action, so a delay shifts the rest of the plan."""

    def __init__(self, env, orders):
        self.env = env
        self.pending = []                 # [ticks since the previous action, card, cell]
        before = 0.0
        for seconds, card, cell in orders:
            self.pending.append([ticks(seconds - before), card, cell])
            before = seconds

    def advice(self):
        """Correct action for the current state."""
        allowed = self.env.card_mask()
        while self.pending and not allowed[self.pending[0][1]]:
            self.pending.pop(0)           # no longer possible, for example an ability of a dead hero
        if not self.pending:
            return 1, 0                   # nothing left to do: long wait
        gap, card, cell = self.pending[0]
        rest = self.env.last_action[0] + gap - self.env.battle.tick
        if rest <= WAIT_TICKS[0] // 2:
            return card, cell
        return (1 if rest >= WAIT_TICKS[1] else 0), 0

    def played(self, card):
        """Remove the matching step after the network played a card."""
        for number, order in enumerate(self.pending):
            if order[1] == card:
                del self.pending[number]
                return


def score(game):
    """Ranking of examples: reward first, then speed."""
    return game["reward"] - game["tick"] / 1_000_000


class Trainer:
    def __init__(self, engine, args):
        self.args = args
        setup, catalogue = prepare(engine)
        # Each parallel battle needs its own environment.
        self.envs = queue.Queue()
        for _ in range(args.workers):
            self.envs.put(LaloEnv(engine, setup))
        self.env = LaloEnv(engine, setup)                # only for card and cell lookups
        self.attack = sorted(load("attacks/anton_video_attack.json")["actions"], key=lambda action: action["time"])
        self.catalogue = catalogue
        self.rng = random.Random(args.seed)
        torch.manual_seed(args.seed)
        self.net = LaloNet(channels=len(self.env.channels), cards=len(self.env.cards), numbers=self.env.count_numbers())
        # Games use an exponential moving average of the weights, which plays more consistently.
        self.player = torch.optim.swa_utils.AveragedModel(
            self.net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.games = []
        self.lessons = {}                                # training data per example
        self.corrections = []                            # teacher data, one list per round
        self.history = []

    # --- Playing --------------------------------------------------------
    def play_all(self, jobs):
        """Play battles in parallel. A job is a function that receives an environment."""
        def run(job):
            env = self.envs.get()
            try:
                return job(env)
            finally:
                env.close()
                self.envs.put(env)
        torch.set_num_threads(1)                         # leave the CPU cores to the battles
        with ThreadPoolExecutor(max_workers=self.args.workers) as executor:
            return list(executor.map(run, jobs))

    def human_job(self):
        """The recorded attack with errors of up to 0.3 s and 1 cell."""
        orders = human_orders(self.env, self.catalogue, wobble(self.attack, self.rng, 0.3, 1.0))
        return lambda env: self._tag(play_human(env, orders), REFERENCE_ORIGIN)

    def net_job(self, model_game=None):
        """One game played by the network. With model_game, the teacher records corrections."""
        seed = self.rng.randrange(2 ** 31)
        generator, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)

        def job(env):
            observation, total, rows = env.reset(), 0.0, []
            teacher = Teacher(env, self._orders(model_game)) if model_game else None
            while not env.done:
                action = self.player.module.choose(observation, env, generator, self.args.temperature)
                if teacher:
                    self._write_down(rows, rng, env, observation, *teacher.advice())
                    if env.cards[action[0]]["kind"] != "wait":
                        teacher.played(action[0])
                observation, reward, _, info = env.step(action)
                total += reward
            game = self._tag({**info, "reward": round(total, 2), "actions": list(env.actions)}, NETWORK_ORIGIN)
            return game, self._to_lesson(rows) if rows else None
        return job

    def mutation_job(self, elite):
        """Shift about every fifth command of an example in time and space."""
        orders, placed_at = [], {}
        for seconds, card, cell in self._orders(self.rng.choice(elite)):
            kind, source = self.env.cards[card]["kind"], self.env.cards[card]["source"]
            if self.rng.random() < 0.2:
                seconds = max(0.0, seconds + self.rng.gauss(0, 0.6))
                if kind != "hero_ability":
                    cell = self._nearby(card, cell)
            if kind == "hero":
                placed_at[source] = seconds
            if kind == "hero_ability":                   # only possible after the deployment
                seconds = max(seconds, placed_at.get(source, 0) + 0.2)
            orders.append((seconds, card, cell))
        orders.sort(key=lambda order: order[0])
        return lambda env: self._tag(play_human(env, orders), MUTATION_ORIGIN)

    def _nearby(self, card, cell):
        """Random legal cell close by, usually 1 to 3 cells away."""
        rows, columns = np.divmod(np.arange(CELLS), MAP_SIZE)
        x, y = cell % MAP_SIZE + self.rng.gauss(0, 1.5), cell // MAP_SIZE + self.rng.gauss(0, 1.5)
        distance = np.hypot(columns - x, rows - y)
        distance[~self.env.cell_mask(card)] = np.inf
        return int(distance.argmin())

    def _orders(self, game):
        """Convert an action list to timed commands."""
        tick, orders = 0, []
        for card, cell in game["actions"]:
            if self.env.cards[card]["kind"] == "wait":
                tick += self.env.cards[card]["source"]
            else:
                orders.append((tick / TICKS_PER_SECOND, card, cell))
                tick += PLACE_TICKS
        return orders

    @staticmethod
    def _tag(game, origin):
        return {key: game[key] for key in ("stars", "destruction", "tick", "reward", "actions")} | {"origin": origin}

    # --- Learning -------------------------------------------------------
    def elite(self):
        """The best distinct games."""
        unique = {tuple(map(tuple, game["actions"])): game for game in self.games}
        return sorted(unique.values(), key=score, reverse=True)[:self.args.elite]

    def lesson_job(self, key, game):
        """Replay an example and record state -> action pairs."""
        rng = np.random.default_rng(abs(hash(key)) % 2 ** 32)

        def job(env):
            rows = []
            observation = env.reset()
            for card, cell in game["actions"]:
                self._write_down(rows, rng, env, observation, card, cell)
                observation, _, _, info = env.step((card, cell))
            if (info["destruction"], info["tick"]) != (game["destruction"], game["tick"]):
                raise RuntimeError("A stored game produced a different result when replayed")
            return self._to_lesson(rows)
        return job

    @staticmethod
    def _write_down(rows, rng, env, observation, card, cell):
        """Record one state with its correct action. Only a share of waits is kept (WAIT_KEEP)."""
        is_wait = env.cards[card]["kind"] == "wait"
        if not is_wait or rng.random() < WAIT_KEEP:
            # A map takes 75 KB. Compression keeps tens of thousands of them in memory.
            packed = zlib.compress(observation["map"].astype(np.float16).tobytes(), 1)
            rows.append((packed, observation["numbers"], env.card_mask(),
                         card, cell, WAIT_WEIGHT if is_wait else 1.0))

    @staticmethod
    def _to_lesson(rows):
        """Convert rows to columns. Maps stay a list of compressed blocks."""
        maps, *others = zip(*rows)
        return list(maps), *(torch.from_numpy(np.array(column)) for column in others)

    def _unpack(self, packed):
        """Decompress maps into one tensor (count, channels, 50, 50)."""
        raw = b"".join(zlib.decompress(item) for item in packed)
        maps = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        return torch.from_numpy(maps).view(len(packed), -1, MAP_SIZE, MAP_SIZE)

    def learn(self, elite):
        """Increase the probability of the example actions."""
        keys = [tuple(map(tuple, game["actions"])) for game in elite]
        self.lessons = {key: self.lessons[key] for key in keys if key in self.lessons}
        missing = [(key, game) for key, game in zip(keys, elite) if key not in self.lessons]
        for (key, _), lesson in zip(missing, self.play_all([self.lesson_job(*pair) for pair in missing])):
            self.lessons[key] = lesson
        maps, *others = zip(*self.lessons.values(), *(lesson for old in self.corrections for lesson in old))
        maps = [packed for lesson in maps for packed in lesson]
        numbers, card_masks, cards, cells, weights = (torch.cat(column) for column in others)
        weights = weights.float()
        kinds = [card["kind"] for card in self.env.cards]
        needs_cell = torch.tensor([kind not in ("wait", "hero_ability") for kind in kinds])
        allowed = torch.from_numpy(np.stack([self.env.cell_mask(number) for number in range(len(kinds))]))

        torch.set_num_threads(self.args.workers)
        # Fixed number of samples per round, doubled in the first round for the untrained network.
        amount, losses = self.args.moments * (1 if self.history else 2), []
        for _ in range(0, amount, 64):
            batch = torch.randint(len(cards), (64,))
            card = cards[batch]
            summary, fields = self.net.look(self._unpack([maps[number] for number in batch.tolist()]), numbers[batch])
            # Card loss, plus a cell loss for cards that need a cell
            loss = (F.cross_entropy(self.net.card_scores(summary, card_masks[batch]), card, reduction="none")
                    * weights[batch]).sum() / weights[batch].sum()
            placed = needs_cell[card]
            if placed.any():
                scores = self.net.cell_scores(summary[placed], fields[placed], card[placed], allowed[card[placed]])
                loss = loss + F.cross_entropy(scores, cells[batch][placed])
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.optimizer.step()
            self.player.update_parameters(self.net)
            losses.append(loss.item())
        last = losses[-len(losses) // 4:]
        return sum(last) / len(last), len(cards)

    def deviation(self, games, elite):
        """Mean distance to the examples in cells and seconds.

        Cells: distance to the nearest place where an example used the same card, independent of
        the order. Seconds: difference in the time since the previous own action."""
        def by_use(game):
            table, count, before = {}, {}, 0.0
            for seconds, card, cell in self._orders(game):
                count[card] = count.get(card, 0) + 1
                table[card, count[card]] = (seconds - before, cell % MAP_SIZE, cell // MAP_SIZE)
                before = seconds
            return table
        models = [by_use(game) for game in elite]
        places = {}                                      # card -> all places used by the examples
        for model in models:
            for (card, _), (_, x, y) in model.items():
                places.setdefault(card, set()).add((x, y))
        fields, times = [], []
        for game in games:
            for use, (gap, x, y) in by_use(game).items():
                if use[0] in places and self.env.cards[use[0]]["kind"] != "hero_ability":
                    fields.append(min(math.hypot(x - column, y - row) for column, row in places[use[0]]))
                same = [model[use] for model in models if use in model]
                if same:
                    times.append(abs(gap - float(np.median([row[0] for row in same]))))
        return float(np.mean(fields or [0])), float(np.mean(times or [0]))

    # --- Saving and loading ----------------------------------------------
    def save(self, best_net):
        out = self.args.out
        torch.save({"settings": self.net.settings, "weights": self.net.state_dict(),
                    "player": self.player.state_dict(), "optimizer": self.optimizer.state_dict()}, out / "net.pt")
        if best_net:
            torch.save({"settings": self.net.settings, "weights": self.player.module.state_dict()}, out / "net_best.pt")
        with open(out / "games.jsonl", "w", encoding="utf-8") as file:
            for game in self.games:
                file.write(json.dumps(game) + "\n")
        (out / "history.json").write_text(json.dumps(self.history, indent=1), encoding="utf-8")

    def resume(self):
        out = self.args.out
        saved = torch.load(out / "net.pt")
        self.net.load_state_dict(saved["weights"])
        self.player.load_state_dict(saved["player"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.games = [json.loads(line) for line in open(out / "games.jsonl", encoding="utf-8")]
        self.history = json.loads((out / "history.json").read_text(encoding="utf-8"))
        print(f"Continuing with round {len(self.history) + 1} and {len(self.games)} games")

    def save_replay(self, game, name):
        """Replay a game and save the recording for the playground."""
        def job(env):
            play_actions(env, game["actions"])
            return env.battle.recording()
        (self.args.out / name).write_text(json.dumps(self.play_all([job])[0]), encoding="utf-8")


def free_memory():
    """Available memory in GB. Linux terminates the process when it runs out."""
    for line in open("/proc/meminfo", encoding="utf-8"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


def summary(games):
    percent = sorted(game["destruction"] for game in games)
    three = sum(game["stars"] == 3 for game in games)
    return f"{percent[len(percent) // 2]:3} % median, {three:2}x 3 stars of {len(games)}"


def average(games):
    return sum(game["reward"] for game in games) / len(games)


def main():
    parser = argparse.ArgumentParser(description="Learn from the recorded attack and from own games")
    parser.add_argument("--minutes", type=float, default=60, help="No new round starts after this time")
    parser.add_argument("--start-games", type=int, default=200, help="Initial games with the recorded attack")
    parser.add_argument("--games", type=int, default=40, help="Network games and mutations per round, each")
    parser.add_argument("--elite", type=int, default=20, help="Number of examples")
    parser.add_argument("--moments", type=int, default=40000, help="Training samples per round")
    parser.add_argument("--temperature", type=float, default=0.7, help="Randomness of the network (1 = high)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Continue the last run")
    parser.add_argument("--out", type=Path, default=REPO / "results/training/learn")
    args = parser.parse_args()
    if not args.resume and (args.out / "games.jsonl").exists():
        raise SystemExit(f"{args.out} already contains a run. Continue it with --resume "
                         "or choose a new directory with --out.")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    with Engine(workers=args.workers) as engine:
        trainer = Trainer(engine, args)
        if args.resume:
            trainer.resume()
        else:
            print(f"\nPlaying the recorded attack {args.start_games} times with small changes ...", flush=True)
            trainer.games = trainer.play_all([trainer.human_job() for _ in range(args.start_games)])
            trainer.save(best_net=False)
        human = [game for game in trainer.games if game["origin"] == REFERENCE_ORIGIN]
        print(f"For comparison, perturbed recorded attack: {summary(human)}, reward {average(human):.2f}\n")
        print("Round | network (plays alone)                     | off by         |  mutations |  examples | best game      | free RAM | minutes")
        try:
            while (time.perf_counter() - started) / 60 < args.minutes:
                elite = trainer.elite()
                loss, moments = trainer.learn(elite)
                memory = free_memory()
                played = trainer.play_all([trainer.net_job(trainer.rng.choice(elite)) for _ in range(args.games)])
                net = [game for game, _ in played]
                trainer.corrections = [*trainer.corrections, [lesson for _, lesson in played]][-CORRECTION_ROUNDS:]
                mutated = trainer.play_all([trainer.mutation_job(elite) for _ in range(args.games)])
                fields, seconds = trainer.deviation(net, elite)
                trainer.games += net + mutated
                best = trainer.elite()[0]
                row = {"round": len(trainer.history) + 1, "net_reward": average(net), "mutation_reward": average(mutated),
                       "elite_reward": average(elite), "loss": loss, "moments": moments,
                       "free_memory_gb": memory, "fields_off": fields, "seconds_off": seconds,
                       "net_three_stars": sum(game["stars"] == 3 for game in net),
                       "net_percent": sorted(game["destruction"] for game in net)}
                best_before = max((old["net_reward"] for old in trainer.history), default=-math.inf)
                trainer.history.append(row)
                trainer.save(best_net=row["net_reward"] > best_before)
                print(f"{row['round']:5} | {summary(net)}, {row['net_reward']:.2f} "
                      f"| {fields:3.1f} c, {seconds:4.1f} s | {row['mutation_reward']:10.2f} | {row['elite_reward']:9.2f} | {best['stars']} stars {best['destruction']:3} % "
                      f"| {memory:5.1f} GB | {(time.perf_counter() - started) / 60:.0f}", flush=True)
        except KeyboardInterrupt:
            print("\nInterrupted. The last complete round is saved.")
            return
        trainer.save_replay(trainer.elite()[0], "best_replay.json")
        own = [game for game in trainer.games if game["origin"] == NETWORK_ORIGIN]
        if own:
            trainer.save_replay(max(own, key=score), "best_net_replay.json")
    print(f"\nSaved in {args.out}. For the playground: best_net_replay.json (network) and best_replay.json")


if __name__ == "__main__":
    main()
