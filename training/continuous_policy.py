"""Reuse LaloNet with a new strictly public screen-proxy tensor adapter.

Old privileged/exact LaloEnv tensor checkpoints are deliberately incompatible.
"""

from collections import deque
import random
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

from policy import LaloNet
from game_state import EngineStateProvider
from teacher_observations import frame_input, static_input
from lalo_env import TROOP_KINDS

CHANNELS = 23


class View:
    def __init__(self, env, public):
        if env is not None and env.cards != public.cards:
            raise ValueError('Public/actual card mismatch')
        self.cards = public.cards
        self.public = public
        self.provider = EngineStateProvider(env.battle, visible_combat=False) if env is not None else None
        self.history = deque(maxlen=12)
        self.static = static_input(public)
        self.allowed = np.asarray(public.deploy_cells, dtype=bool)
        self.last = 0

    def frame(self):
        return frame_input(self.provider.observe(), self.history, self.public)

    def encode(self, frame):
        image = np.zeros((CHANNELS, 50, 50), np.float32)
        image[0] = self.allowed.reshape(50, 50)

        def cell(x, y):
            return min(49, max(0, int(x))), min(49, max(0, int(y)))

        for b in frame['buildings']:
            if b['destroyed']:
                continue
            x, y = cell(b['x'], b['y'])
            channel = 1 if b['kind'] == 'wall' else 2
            image[channel, y, x] = 1.0 if b['hp_bar'] is None else float(b['hp_bar'])
            if b['kind'] != 'wall':
                bucket = int(hashlib.sha256(b['name'].encode()).hexdigest()[:8], 16) % 8
                image[7 + bucket, y, x] = image[channel, y, x]
        for u in frame['units']:
            x, y = cell(u['x'], u['y'])
            channel = 3 if u['team'] == 0 else 4
            image[channel, y, x] += 1.0
            if u['team'] == 0:
                image[5, y, x] += float(u['hp_bar'] if u['hp_bar'] is not None else 0.5)
                image[15 + int(u['type']) % 8, y, x] += 1.0
        for action in frame['recent_own_actions']:
            if action['cell'] is not None:
                x, y = action['cell'] % 50, action['cell'] // 50
                image[6, y, x] = max(0.0, 1 - (frame['tick'] - action['tick']) / 625)
        numbers = np.array(
            [
                frame['tick'] / 11250,
                frame['stars'] / 3,
                frame['destruction'] / 100,
                min(
                    1.0,
                    (frame['tick'] - (frame['recent_own_actions'][-1]['tick'] if frame['recent_own_actions'] else 0))
                    / 625,
                ),
            ]
            + [(n or 0) / max(1, c['count']) for n, c in zip(frame['remaining_cards'], self.cards)],
            np.float32,
        )
        return image, numbers, np.array(frame['card_mask'], bool)

    def cell_mask(self, card):
        return self.allowed if self.cards[card]['kind'] in TROOP_KINDS else np.ones(2500, bool)

    def record(self, frame, card, cell):
        if self.cards[card]['kind'] != 'wait':
            self.last = frame['tick']
            self.history.append(
                dict(tick=self.last, card=card, cell=None if self.cards[card]['kind'] == 'hero_ability' else cell)
            )


def new_model(cards):
    return LaloNet(CHANNELS, 4 + len(cards), len(cards), width=24)


@torch.inference_mode()
def choose(model, view, frame, generator, temperature):
    image, nums, mask = view.encode(frame)
    summary, fields = model.look(torch.from_numpy(image)[None], torch.from_numpy(nums)[None])
    scores = model.card_scores(summary, torch.from_numpy(mask)[None])

    def pick(values):
        return (
            int(values.argmax())
            if temperature == 0
            else int(torch.multinomial(F.softmax(values / temperature, dim=1), 1, generator=generator))
        )

    card = pick(scores)
    if view.cards[card]['kind'] in ('wait', 'hero_ability'):
        return card, 0
    return card, pick(
        model.cell_scores(summary, fields, torch.tensor([card]), torch.from_numpy(view.cell_mask(card))[None])
    )


def replay_lesson(actual, public, row, seed):
    """Only replay-confirmed outcomes become imitation labels; masked labels excluded."""
    rng = random.Random(seed)
    samples = []
    actual.reset()
    try:
        view = View(actual, public)
        for card, cell in row['actions']:
            if actual.done or not actual.card_mask()[card] or not actual.cell_mask(card)[cell]:
                return []
            frame = view.frame()
            if (
                frame['card_mask'][card]
                and view.cell_mask(card)[cell]
                and (view.cards[card]['kind'] != 'wait' or rng.random() < 0.30)
            ):
                samples.append(dict(frame=frame, card=card, cell=cell))
            view.record(frame, card, cell)
            actual.step((card, cell), observe=False)
        if (
            not actual.done
            or actual.rejected
            or any(actual.battle.state[k] != row[k] for k in ('stars', 'destruction'))
            or actual.battle.tick != row['tick']
        ):
            return []
        return samples
    finally:
        actual.close()


def training_sample(view, row):
    card, cell = row['card'], row['cell']
    return (
        *view.encode(row['frame']),
        view.cell_mask(card),
        card,
        cell,
        view.cards[card]['kind'] not in ('wait', 'hero_ability'),
    )


def train(model, samples, seed, steps=24, *, episodes=None):
    """Sample bases, then episodes, then decisions; cap wait sampling at 50%.
    Encoding on demand keeps memory bounded even for a large replay archive.
    """
    if not samples and not episodes:
        return None
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    model.train()
    losses = []
    if episodes:
        balanced = {}
        for base, items in episodes.items():
            balanced[base] = [
                (
                    view,
                    [r for r in rows if view.cards[r['card']]['kind'] == 'wait'],
                    [r for r in rows if view.cards[r['card']]['kind'] != 'wait'],
                )
                for view, rows in items
            ]
        bases = list(balanced)

        def draw():
            view, wait, act = rng.choice(balanced[rng.choice(bases)])
            choices = wait if wait and (not act or rng.random() < min(0.5, len(wait) / (len(wait) + len(act)))) else act
            return training_sample(view, rng.choice(choices))

    for _ in range(steps):
        batch = [draw() for _ in range(32)] if episodes else rng.choices(samples, k=min(32, len(samples)))
        image, nums, mask, cellmask, card, cell, spatial = zip(*batch)
        tensor = lambda x: torch.from_numpy(np.stack(x))
        card = torch.tensor(card)
        cell = torch.tensor(cell)
        spatial = torch.tensor(spatial)
        summary, fields = model.look(tensor(image), tensor(nums))
        loss = F.cross_entropy(model.card_scores(summary, tensor(mask)), card)
        if spatial.any():
            loss = loss + F.cross_entropy(
                model.cell_scores(summary[spatial], fields[spatial], card[spatial], tensor(cellmask)[spatial]),
                cell[spatial],
            )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return sum(losses) / len(losses)


def rollout(actual, public, model, seed, temperature=0.0):
    """No search, actual mask only rejects a public-selected illegal action."""
    generator = torch.Generator().manual_seed(seed)
    actual.reset()
    model.eval()
    invalid = None
    try:
        view = View(actual, public)
        while not actual.done:
            frame = view.frame()
            card, cell = choose(model, view, frame, generator, temperature)
            if not actual.card_mask()[card] or not actual.cell_mask(card)[cell]:
                invalid = 'public action rejected'
                break
            view.record(frame, card, cell)
            actual.step((card, cell), observe=False)
            if actual.rejected:
                invalid = 'native rejection'
                break
        state = actual.battle.state
        return dict(
            stars=state['stars'],
            destruction=state['destruction'],
            tick=actual.battle.tick,
            actions=list(actual.actions),
            valid=invalid is None and actual.done,
            rejected=list(actual.rejected),
            reason=invalid,
        )
    finally:
        actual.close()
