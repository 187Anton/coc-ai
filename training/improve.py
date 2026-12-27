#!/usr/bin/env python3
"""Reinforcement learning (PPO) from the network's own games.

The player is the network from learn.py. A separate critic estimates the remaining reward.
Each round plays games with sampled actions, compares the outcome after each action with the
estimate, and makes better than expected actions more likely. A round contains few games, so
CLIP and MAX_CHANGE limit how far the player can move.

Training covers all bases from bases.py in random orientations. Every few rounds an exam runs
on bases that are never used for training. It measures generalisation, while the average
training reward can also rise through memorisation.

The initial network knows its base in one orientation only. The mirror lesson first teaches it
the other seven by rotating the states and actions of its own three-star games.

Ctrl+C keeps the state of the last complete round. Continue with --resume.
"""

import argparse
import copy
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from learn import NETWORK_ORIGIN, Trainer, average, free_memory, summary
from bases import TEST, TRAINING, TURNS, BaseBook
from check_env import play_actions
from engine_live import Engine, turn_point
from lalo_env import MAP_SIZE, REPO, TROOP_KINDS
from policy import LaloNet

LOOKBACK = 0.97       # decay of credit for earlier actions, about 33 decisions
CLIP = 0.15           # maximum useful probability change per action
MAX_CHANGE = 0.03     # stop the round at this approximate KL divergence
WARM_UP = 2           # initial rounds that train only the critic
CURIOSITY = 0.002     # entropy bonus against early convergence
MIRROR_GAMES = 60     # games of the initial network for the mirror lesson
MIRROR_STEPS = 200    # updates with 256 samples each
AVERAGE_ROUNDS = 5    # window of the "average" column


class Improver(Trainer):
    """Reuses the recording and compression of states from learn.py."""

    def __init__(self, engine, args):
        super().__init__(engine, args)
        self.book = BaseBook(engine)
        saved = torch.load((args.out if args.resume else args.start) / ("improve.pt" if args.resume else "net_best.pt"))
        if saved["settings"] != self.net.settings:
            raise SystemExit("This network does not match the current environment. Train it again with learn.py.")
        self.net.load_state_dict(saved["weights"])
        # The critic has the same structure with a single output.
        self.critic = LaloNet(**{**self.net.settings, "cards": 1})
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=args.rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        kinds = [card["kind"] for card in self.env.cards]
        self.needs_cell = torch.tensor([kind not in ("wait", "hero_ability") for kind in kinds])
        self.is_troop = torch.tensor([kind in TROOP_KINDS for kind in kinds])
        self.deploy_channel = self.env.channels.index("deployable")
        if args.resume:
            self.critic.load_state_dict(saved["critic"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
            self.history = saved["history"] if "history" in saved else self.read_old_history()
            self.repair_best_net()
            print(f"Continuing with round {len(self.history) + 1}")
        else:                                            # start from the player's feature layers
            theirs, own = self.net.state_dict(), self.critic.state_dict()
            self.critic.load_state_dict({key: theirs[key] if theirs[key].shape == value.shape else value
                                         for key, value in own.items()})
            if (args.start / "improve.pt").exists():     # prefer an already trained critic
                self.critic.load_state_dict(torch.load(args.start / "improve.pt")["critic"])

    # --- Playing --------------------------------------------------------
    def value(self, maps, numbers):
        """Critic estimate of the remaining reward."""
        return self.critic.card_head(self.critic.look(maps, numbers)[0])[:, 0]

    def play_all(self, jobs):
        """Play battles in parallel. A job is a pair (environment, function that plays in it)."""
        def run(pair):
            env, job = pair
            try:
                return job(env)
            finally:
                env.close()
        torch.set_num_threads(1)                         # leave the CPU cores to the battles
        with ThreadPoolExecutor(max_workers=self.args.workers) as executor:
            return list(executor.map(run, jobs))

    def round_jobs(self):
        """All bases equally often, each in a random orientation."""
        names = [self.args.bases[number % len(self.args.bases)] for number in range(self.args.games)]
        return [self.own_job(name, self.rng.randrange(TURNS)) for name in names]

    def exam(self):
        """Games on bases that are never trained on, with fixed seeds for comparable rounds."""
        dice, self.rng = self.rng, random.Random(0)
        jobs = [self.own_job(name, 0) for name in TEST for _ in range(self.args.exam_games)]
        self.rng = dice
        games = [game for game, _ in self.play_all(jobs)]
        return {name: summary([game for game in games if game["base"] == name]) for name in TEST}

    def save_replay(self, game, name):
        """Replay a game and save the recording for the playground."""
        def job(env):
            play_actions(env, game["actions"])
            return env.battle.recording()
        recording = self.play_all([(self.book.env(game["base"], game["turn"]), job)])[0]
        (self.args.out / name).write_text(json.dumps(recording), encoding="utf-8")

    def own_job(self, base, turn):
        """One game of the player, including the advantage of each action."""
        seed = self.rng.randrange(2 ** 31)
        generator, rng = torch.Generator().manual_seed(seed), np.random.default_rng(seed)

        def job(env):
            observation, rows, kept, values, rewards = env.reset(), [], [], [], []
            while not env.done:
                with torch.inference_mode():
                    values.append(float(self.value(torch.from_numpy(observation["map"])[None],
                                                   torch.from_numpy(observation["numbers"])[None])))
                action = self.net.choose(observation, env, generator, self.args.temperature)
                before = len(rows)
                self._write_down(rows, rng, env, observation, *action)
                kept.append(len(rows) > before)          # only a share of waits is recorded
                observation, reward, _, info = env.step(action)
                rewards.append(reward)
            game = self._tag({**info, "reward": round(sum(rewards), 2), "actions": list(env.actions)}, NETWORK_ORIGIN)
            game.update(base=base, turn=turn)
            gains = advantages(rewards, values)
            kept = np.array(kept)
            targets = gains + np.array(values, dtype=np.float32)
            return game, (*self._to_lesson(rows), torch.from_numpy(gains[kept]), torch.from_numpy(targets[kept]))
        return self.book.env(base, turn), job

    # --- Learning -------------------------------------------------------
    def mirror_lesson(self):
        """Imitate the own good games in all eight orientations."""
        played = self.play_all([self.own_job("Video", 0) for _ in range(MIRROR_GAMES)])
        played.sort(key=lambda pair: pair[0]["reward"], reverse=True)
        good = [lesson for game, lesson in played if game["stars"] == 3] or [lesson for _, lesson in played[:10]]
        packed = [item for lesson in good for item in lesson[0]]
        numbers, card_masks, cards, cells, weights = (torch.cat([lesson[column] for lesson in good]) for column in range(1, 6))
        weights = weights.float()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=5e-4)
        torch.set_num_threads(self.args.workers)
        losses = []
        for step in range(MIRROR_STEPS):
            turn = step % TURNS
            batch = torch.randint(len(cards), (256,))
            maps = turn_maps(self._unpack([packed[number] for number in batch.tolist()]), turn)
            column, row = turn_point(cells[batch] % MAP_SIZE, cells[batch] // MAP_SIZE, turn, size=MAP_SIZE - 1)
            chance, _ = self.chances(maps, numbers[batch], card_masks[batch], cards[batch], row * MAP_SIZE + column)
            loss = -(chance * weights[batch]).sum() / weights[batch].sum()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f"Mirror lesson: {len(good)} good games in {TURNS} orientations. Loss in rotated orientations "
              f"{sum(losses[1:TURNS]) / (TURNS - 1):.1f} -> {sum(losses[1 - TURNS:]) / (TURNS - 1):.1f}", flush=True)

    def chances(self, maps, numbers, card_masks, cards, cells):
        """Log probability of the given actions and entropy of the card choice."""
        heat = self.args.temperature                     # must match the sampling temperature
        look, fields = self.net.look(maps, numbers)
        card_chances = F.log_softmax(self.net.card_scores(look, card_masks) / heat, dim=1)
        spread = -(card_chances.exp() * card_chances.masked_fill(~card_masks, 0)).sum(1)
        chance = card_chances.gather(1, cards[:, None])[:, 0]
        placed = self.needs_cell[cards]
        if placed.any():
            # The legal cells for troops are part of the observation.
            allowed = maps[placed, self.deploy_channel].flatten(1) > 0.5
            allowed = allowed | ~self.is_troop[cards[placed]][:, None]
            scores = self.net.cell_scores(look[placed], fields[placed], cards[placed], allowed)
            cell_chances = F.log_softmax(scores / heat, dim=1).gather(1, cells[placed][:, None])[:, 0]
            chance = chance.index_add(0, placed.nonzero()[:, 0], cell_chances)
        return chance, spread

    def improve(self, lessons, train_player):
        """Train on the games of one round and return the approximate KL divergence of the player."""
        packed, *columns = zip(*lessons)
        packed = [item for lesson in packed for item in lesson]
        numbers, card_masks, cards, cells, weights, gains, targets = (torch.cat(column) for column in columns)
        weights = weights.float()
        # Normalise the advantages.
        mean = (gains * weights).sum() / weights.sum()
        gains = (gains - mean) / (((gains - mean) ** 2 * weights).sum() / weights.sum()).sqrt().clamp(min=1e-6)
        torch.set_num_threads(self.args.workers)

        def batches(size):
            for batch in torch.randperm(len(cards)).split(size):
                yield batch, self._unpack([packed[number] for number in batch.tolist()])

        # Critic
        for _ in range(2 if train_player else 4):
            for batch, maps in batches(64):
                error = (self.value(maps, numbers[batch]) - targets[batch]) ** 2
                loss = (error * weights[batch]).sum() / weights[batch].sum()
                self.critic_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.critic_optimizer.step()
        if not train_player:
            return 0.0

        # Player: record the action probabilities before the update.
        old = torch.empty(len(cards))
        with torch.no_grad():
            for batch, maps in batches(256):
                old[batch] = self.chances(maps, numbers[batch], card_masks[batch], cards[batch], cells[batch])[0]
        changes = []
        for batch, maps in (item for _ in range(self.args.epochs) for item in batches(256)):
            chance, spread = self.chances(maps, numbers[batch], card_masks[batch], cards[batch], cells[batch])
            difference = chance - old[batch]
            ratio = difference.exp()
            gain = torch.minimum(ratio * gains[batch], ratio.clamp(1 - CLIP, 1 + CLIP) * gains[batch])
            loss = -((gain + CURIOSITY * spread) * weights[batch]).sum() / weights[batch].sum()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()
            changes.append(float(((ratio - 1 - difference) * weights[batch]).detach().sum() / weights[batch].sum()))
            if len(changes) >= 10 and sum(changes[-10:]) / 10 > MAX_CHANGE:
                break
        return sum(changes[-10:]) / len(changes[-10:])

    # --- Saving -----------------------------------------------------------
    def save_state(self):
        # The history is part of improve.pt, so network and round number always match.
        save_net({"settings": self.net.settings, "weights": self.net.state_dict(), "critic": self.critic.state_dict(),
                  "optimizer": self.optimizer.state_dict(), "critic_optimizer": self.critic_optimizer.state_dict(),
                  "history": self.history}, self.args.out / "improve.pt")
        # Readable copy only
        text = self.args.out / "history.tmp"
        text.write_text(json.dumps(self.history, indent=1), encoding="utf-8")
        text.replace(self.args.out / "history.json")

    def read_old_history(self):
        """History of older runs that stored it only in history.json. The file may be damaged after
        a full disk, in which case the round count restarts."""
        try:
            return json.loads((self.args.out / "history.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("history.json is unreadable. Training continues and rounds are counted from 1.")
            return []

    def repair_best_net(self):
        """Replace a missing or damaged net_best.pt with the last saved network."""
        target = self.args.out / "net_best.pt"
        try:
            torch.load(target)
        except Exception:                                # torch raises different errors for damaged files
            print("net_best.pt is unreadable and is replaced by the last saved network.")
            save_net({"settings": self.net.settings, "weights": self.net.state_dict()}, target)


def save_net(content, target):
    """Write to a temporary file first, so an interruption keeps the previous file intact."""
    unfinished = target.with_suffix(".tmp")
    torch.save(content, unfinished)
    unfinished.replace(target)


def turn_maps(maps, turn):
    """Rotate maps in the same way as turn_point rotates points."""
    if turn & 1:
        maps = maps.transpose(2, 3)
    if turn & 2:
        maps = maps.flip(3)
    if turn & 4:
        maps = maps.flip(2)
    return maps


def advantages(rewards, values):
    """Generalised advantage estimation with discount 1 and decay LOOKBACK."""
    gains, later = np.zeros(len(rewards), dtype=np.float32), 0.0
    for step in reversed(range(len(rewards))):
        next_value = values[step + 1] if step + 1 < len(values) else 0.0
        surprise = rewards[step] + next_value - values[step]
        later = surprise + LOOKBACK * later
        gains[step] = later
    return gains


def mean_percent(games):
    return sum(game["destruction"] for game in games) / len(games)


def show_exam(when, results):
    print(f"      Exam {when}: " + "  |  ".join(f"{name} {text}" for name, text in results.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Improve the network with its own games")
    parser.add_argument("--start", type=Path, default=REPO / "results/training/improve1",
                        help="Directory with the initial network (net_best.pt)")
    parser.add_argument("--out", type=Path, default=REPO / "results/training/multi1")
    parser.add_argument("--bases", nargs="+", choices=TRAINING, default=list(TRAINING), help="Training bases (see bases.py)")
    parser.add_argument("--minutes", type=float, default=120, help="No new round starts after this time")
    parser.add_argument("--games", type=int, default=126, help="Games per round")
    parser.add_argument("--exam-every", type=int, default=5, help="Rounds between exams on unseen bases")
    parser.add_argument("--exam-games", type=int, default=20, help="Games per exam base")
    parser.add_argument("--epochs", type=int, default=4, help="Maximum passes over the games of a round")
    parser.add_argument("--rate", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Randomness of the network (1 = high)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Continue the last run")
    args = parser.parse_args()
    if args.games < len(args.bases):
        raise SystemExit("--games must be at least the number of training bases.")
    if not args.resume and (args.out / "improve.pt").exists():
        raise SystemExit(f"{args.out} already contains a run. Continue it with --resume "
                         "or choose a new directory with --out.")
    if not args.resume and not (args.start / "net_best.pt").exists():
        raise SystemExit(f"No trained network in {args.start}. Run learn.py first.")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    with Engine(workers=args.workers) as engine:
        trainer = Improver(engine, args)
        trainer.rng.seed(args.seed + len(trainer.history))            # different random numbers after --resume
        best_game = None
        try:
            if not args.resume:
                # One trial game per base, so that an unplayable base is reported immediately.
                trainer.play_all([trainer.own_job(name, 1 + number % 7) for number, name in enumerate(args.bases)])
                print(f"{len(args.bases)} training bases loaded, trial games completed", flush=True)
                show_exam("before training", trainer.exam())
                trainer.mirror_lesson()
            print("\nRound | network (plays alone)                       | average |   change | free RAM | minutes "
                  "| destruction on " + ", ".join(args.bases))
            while (time.perf_counter() - started) / 60 < args.minutes:
                number = len(trainer.history) + 1
                player = copy.deepcopy(trainer.net.state_dict())      # the weights that play this round
                played = trainer.play_all(trainer.round_jobs())
                games = [game for game, _ in played]
                change = trainer.improve([lesson for _, lesson in played], train_player=number > WARM_UP)
                recent = [row["net_reward"] for row in trainer.history[-AVERAGE_ROUNDS + 1:]] + [average(games)]
                mean = sum(recent) / len(recent)
                best_before = max((row["mean_reward"] for row in trainer.history), default=-math.inf)
                if mean > best_before:                                # selected by average to reduce the effect of luck
                    save_net({"settings": trainer.net.settings, "weights": player}, args.out / "net_best.pt")
                trainer.history.append({"round": number, "net_reward": average(games), "mean_reward": mean, "change": change,
                                        "bases": {name: mean_percent([game for game in games if game["base"] == name])
                                                  for name in args.bases},
                                        "net_three_stars": sum(game["stars"] == 3 for game in games),
                                        "net_percent": sorted(game["destruction"] for game in games)})
                if number % args.exam_every == 0:
                    trainer.history[-1]["exam"] = trainer.exam()
                trainer.save_state()
                best = max(games, key=lambda game: (game["reward"], -game["tick"]))
                if best_game is None or (best["reward"], -best["tick"]) > (best_game["reward"], -best_game["tick"]):
                    best_game = best
                print(f"{number:5} | {summary(games)}, {average(games):.2f} | {mean:7.3f} "
                      f"| {'  critic' if number <= WARM_UP else f'{change:8.4f}'} | {free_memory():5.1f} GB "
                      f"| {(time.perf_counter() - started) / 60:7.0f} "
                      f"| {' '.join(f'{value:3.0f}' for value in trainer.history[-1]['bases'].values())}", flush=True)
                if "exam" in trainer.history[-1]:
                    show_exam(f"after round {number}", trainer.history[-1]["exam"])
        except KeyboardInterrupt:
            print("\nInterrupted. The last complete round is saved.")
            return
        if best_game:
            trainer.save_replay(best_game, "best_net_replay.json")
    print(f"\nSaved in {args.out}. Best game for the playground: best_net_replay.json")


if __name__ == "__main__":
    main()
