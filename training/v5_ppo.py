"""CPU pilot for the V5 environment, with no imported model or demonstrations."""
import argparse
import contextlib
import io
import json
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from v5_env import Action, CELLS, Environment, Observation, TRAINING_BASES, TROOP_KINDS, WAITS, validate
from engine_live import Engine
from layout_identity import footprints
from multi_data import inspect_dataset
from policy import LaloNet

BUILDINGS = {name: i for i, name in enumerate(sorted(footprints()), 1)}
TYPES = ("deploy", "cast", "ability", "wait")
BRANCH = {"spell": "cast", "hero_ability": "ability", "wait": "wait"}


def encode(obs):
    frame = obs.frame
    image = np.zeros((15, 50, 50), np.float32)
    image[0] = obs.deployment.reshape(50, 50)
    names = np.zeros((50, 50), np.int64)
    for b in frame["buildings"]:
        if b["destroyed"]:
            continue
        w, h = footprints().get(b["name"], (1, 1))
        x = max(0, int(b["x"] - w / 2))
        y = max(0, int(b["y"] - h / 2))
        names[y:y+h, x:x+w] = BUILDINGS.get(b["name"], len(BUILDINGS)+1)
        image[1, y:y+h, x:x+w] = b["hp_bar"] if b["hp_bar"] is not None else -1
    for name, x, y, degrees in obs.directions:
        if names[y, x] == BUILDINGS.get(name):
            angle = math.radians(degrees)
            image[12:15, y, x] = (math.cos(angle), math.sin(angle), 1)
    for u in frame["units"]:
        x, y = (max(0, min(49, int(u[axis]))) for axis in ("x", "y"))
        i = 2 + 4 * u["team"]
        image[i, y, x] += 1
        if u["hp_bar"] is not None:
            image[i+1, y, x] += u["hp_bar"]
            image[i+2, y, x] += 1
        if 28_000_000 <= u["type"] < 29_000_000:
            image[i+3, y, x] += 1
    counts = frame["remaining_cards"]
    recency = [0.] * len(counts)
    for event in frame["recent_own_actions"]:
        age = (frame["tick"] - event["tick"]) * .016
        strength = math.exp(-age / 5)
        recency[event["card"]] = strength
        if event["cell"] is not None:
            y, x = divmod(event["cell"], 50)
            image[10, y, x] = strength
            image[11, y, x] = (event["card"] + 1) / len(counts)
    numbers = [obs.remaining_ticks / 11250, frame["stars"] / 3, frame["destruction"] / 100]
    numbers.extend((n or 0) / 16 for n in counts)
    numbers.extend(frame["card_mask"])
    numbers.extend(recency)
    return torch.from_numpy(image), torch.from_numpy(names), torch.tensor(numbers, dtype=torch.float32)


class Policy(nn.Module):
    def __init__(self, kinds):
        super().__init__()
        self.kinds = kinds
        self.branches = tuple(TYPES.index(BRANCH.get(k, "deploy")) for k in kinds)
        self.building = nn.Embedding(len(BUILDINGS)+2, 6, padding_idx=0)
        self.net = LaloNet(21, 3 + 3 * len(kinds), len(kinds), width=16)
        self.actor = nn.Linear(128, len(TYPES))
        self.critic = nn.Linear(128, 1)
        self.duration = nn.Linear(128, len(WAITS))
        self.quantity = nn.Linear(128+16+16, 4)
        self.register_buffer("cells", torch.tensor(CELLS))

    def features(self, obs):
        image, names, numbers = encode(obs)
        fields = torch.cat((image, self.building(names).permute(2, 0, 1)))
        return self.net.look(fields[None], numbers[None])

    def forward(self, obs, action=None, generator=None):
        """Draw or rescore one action using exactly the same conditional masks."""
        if action is not None:
            validate(action, obs, self.kinds)
        summary, fields = self.features(obs)
        value = self.critic(summary).reshape(())
        terms = []

        def select(logits, choice=None):
            logp = logits.log_softmax(0)
            if choice is None:
                choice = int(torch.multinomial(logp.exp(), 1, generator=generator))
            terms.append(logp[choice])
            return choice

        valid = torch.tensor(obs.limits) > 0
        masks = [(torch.tensor(self.branches) == i) & valid for i in range(len(TYPES))]
        enabled = torch.stack([mask.any() for mask in masks])
        if not enabled.any():
            raise ValueError("No action after battle end")
        branch = select(self.actor(summary)[0].masked_fill(~enabled, -torch.inf),
                        self.branches[action.card] if action else None)
        if TYPES[branch] == "wait":
            i = select(self.duration(summary)[0, :len(obs.waits)],
                       obs.waits.index(action.wait) if action else None)
            selected = Action(0, wait=obs.waits[i])
        else:
            card = select(self.net.card_scores(summary, masks[branch][None])[0],
                          action.card if action else None)
            cell, count = None, 1
            if self.kinds[card] != "hero_ability":
                legal = torch.tensor(obs.deployment) if self.kinds[card] in TROOP_KINDS else torch.ones(2500, dtype=torch.bool)
                logits = self.net.cell_scores(summary, fields, torch.tensor([card]), legal[None])[0]
                bins = logits[self.cells]
                # Empty bins must have no gradient through logsumexp(-inf, ..., -inf).
                empty = ~legal[self.cells].any(1)
                coarse = bins.masked_fill(empty[:, None], 0).logsumexp(1).masked_fill(empty, -torch.inf)
                if action:
                    y, x = divmod(action.cell, 50)
                region = select(coarse, (y//2)*25 + x//2 if action else None)
                subcell = select(bins[region], (y%2)*2 + x%2 if action else None)
                cell = int(self.cells[region, subcell])
                if obs.limits[card] > 1:
                    local = fields[0, :, cell//50, cell%50]
                    features = torch.cat((summary[0], self.net.card_query.weight[card], local))
                    count += select(self.quantity(features)[:obs.limits[card]],
                                    action.quantity-1 if action else None)
            selected = Action(card, cell, count)
        return selected, torch.stack(terms).sum(), value


@dataclass
class Transition:
    obs: Observation
    action: Action
    logp: float
    value: float
    reward: float
    ticks: int
    terminated: bool


def advantages(steps, bootstrap, gamma=1., trace=.95):
    """One trajectory, with boundary rewards and per-second discount factors."""
    result = []
    carry = 0.
    for step in reversed(steps):
        seconds = step.ticks * .016
        discount = 0. if step.terminated else gamma ** seconds
        delta = step.reward + discount * bootstrap - step.value
        carry = delta + discount * trace ** seconds * carry
        result.append(carry)
        bootstrap = step.value
    return torch.tensor(result[::-1], dtype=torch.float32)


@torch.no_grad()
def collect(env, policy, generator):
    obs = env.reset()
    steps = []
    while True:
        action, logp, value = policy(obs, generator=generator)
        next_obs, reward, terminated, truncated, info = env.step(action)
        if info["rejected"]:
            raise RuntimeError(f"Unverified command at tick {obs.frame['tick']}: {action}. Discard this rollout.")
        steps.append(Transition(obs, action, float(logp), float(value), reward, info["elapsed_ticks"], terminated))
        obs = next_obs
        if terminated or truncated:
            bootstrap = 0. if terminated else float(policy.critic(policy.features(obs)[0]).item())
            return steps, advantages(steps, bootstrap), info


def update(policy, optimizer, steps, adv, generator, epochs=2, batch_size=16):
    targets = adv + torch.tensor([s.value for s in steps])
    weights = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8) if len(adv) > 1 else adv
    old = torch.tensor([s.logp for s in steps])
    losses = []
    for _ in range(epochs):
        for batch in torch.randperm(len(steps), generator=generator).split(batch_size):
            outputs = [policy(steps[i].obs, steps[i].action) for i in batch.tolist()]
            logp = torch.stack([o[1] for o in outputs])
            values = torch.stack([o[2] for o in outputs])
            ratio = (logp - old[batch]).exp()
            surrogate = torch.minimum(ratio * weights[batch], ratio.clamp(.8, 1.2) * weights[batch])
            loss = .5 * (values - targets[batch]).square().mean() - surrogate.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
    return sum(losses) / len(losses)


def smoke(engine, base, seed, decisions):
    with contextlib.redirect_stdout(io.StringIO()):
        env = Environment(engine, base, max_decisions=decisions)
    try:
        torch.manual_seed(seed)
        rng = torch.Generator().manual_seed(seed)
        model = Policy(env.kinds)
        steps, adv, info = collect(env, model, rng)
        loss = update(model, torch.optim.Adam(model.parameters(), lr=3e-4), steps, adv, rng)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Non-finite model parameters after PPO update")
        return dict(base=base, seed=seed, decisions=len(steps), ticks=sum(s.ticks for s in steps),
                    terminated=steps[-1].terminated, loss=loss, stars=info["stars"],
                    destruction=info["destruction"])
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--base", choices=TRAINING_BASES, default="Base04")
    selection.add_argument("--all-training", action="store_true", help="Reset model and optimizer per layout")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--decisions", type=int, default=64)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.decisions <= 512:
        parser.error("Use 1 to 512 decisions for this smoke test")
    inspect_dataset()
    factory = Engine
    if args.synthetic:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
        from synthetic_engine import SyntheticEngine
        factory = SyntheticEngine
    torch.set_num_threads(1)
    with factory() as engine:
        for base in TRAINING_BASES if args.all_training else [args.base]:
            result = smoke(engine, base, args.seed, args.decisions)
            print(json.dumps(dict(synthetic=args.synthetic, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
