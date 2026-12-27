"""Small on-policy PPO stage for the continuous public-proxy policy.

Simulator outcomes are training rewards; neither actor nor critic consumes
the private observation or legality mask. Historical transitions are retained
for analysis but never used as on-policy data for a different model.
"""

import random
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

import continuous_policy as policy
from improve import advantages, CLIP, MAX_CHANGE, CURIOSITY

TEMPERATURE = 0.7
INVALID_PENALTY = 0.25


def critic_head():
    head = torch.nn.Linear(128, 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return head


def probabilities(model, summary, fields, mask, cards, cells, cellmask, spatial):
    """Joint log probability of exactly the masked sampling distribution."""
    logp = F.log_softmax(model.card_scores(summary, mask) / TEMPERATURE, dim=1)
    spread = -(logp.exp() * logp.masked_fill(~mask, 0)).sum(1)
    logp = logp.gather(1, cards[:, None])[:, 0]
    if spatial.any():
        positions = F.log_softmax(
            model.cell_scores(summary[spatial], fields[spatial], cards[spatial], cellmask[spatial]) / TEMPERATURE, dim=1
        )
        logp = logp.index_add(0, spatial.nonzero()[:, 0], positions.gather(1, cells[spatial, None])[:, 0])
    return logp, spread


@torch.inference_mode()
def draw(model, critic, view, frame, generator):
    image, numbers, mask = view.encode(frame)
    summary, fields = model.look(torch.from_numpy(image)[None], torch.from_numpy(numbers)[None])
    cardlog = F.log_softmax(model.card_scores(summary, torch.from_numpy(mask)[None]) / TEMPERATURE, dim=1)
    card = int(torch.multinomial(cardlog.exp(), 1, generator=generator))
    cell = 0
    logp = float(cardlog[0, card])
    if view.cards[card]['kind'] not in ('wait', 'hero_ability'):
        celllog = F.log_softmax(
            model.cell_scores(summary, fields, torch.tensor([card]), torch.from_numpy(view.cell_mask(card))[None])
            / TEMPERATURE,
            dim=1,
        )
        cell = int(torch.multinomial(celllog.exp(), 1, generator=generator))
        logp += float(celllog[0, cell])
    return card, cell, logp, float(critic(summary).item())


def collect(actual, public, model, critic, seed):
    """Full trajectories, including unsuccessful and rejected decisions."""
    generator = torch.Generator().manual_seed(seed)
    actual.reset()
    model.eval()
    critic.eval()
    steps = []
    invalid = None
    total = 0.0
    try:
        view = policy.View(actual, public)
        while not actual.done:
            frame = view.frame()
            card, cell, logp, value = draw(model, critic, view, frame, generator)
            step = dict(frame=frame, card=card, cell=cell, old_logp=logp, value=value, reward=0.0)
            steps.append(step)
            # Private masks only detect a rejected public choice, never select
            # or silently replace it. The attempted decision gets its penalty.
            if not actual.card_mask()[card] or not actual.cell_mask(card)[cell]:
                invalid = 'public action rejected'
            else:
                view.record(frame, card, cell)
                _, reward, _, _ = actual.step((card, cell), observe=False)
                step['reward'] = float(reward)
                total += float(reward)
                if actual.rejected:
                    invalid = 'native rejection'
            if invalid:
                step['reward'] -= total + INVALID_PENALTY
                break
        state = actual.battle.state
        game = dict(
            stars=state['stars'],
            destruction=state['destruction'],
            tick=actual.battle.tick,
            actions=list(actual.actions),
            valid=invalid is None and actual.done,
            rejected=list(actual.rejected),
            reason=invalid,
            privileged=True,
        )
        return game, dict(
            static=policy.static_input(public), decisions=steps, seed=seed, reward=sum(x['reward'] for x in steps)
        )
    finally:
        actual.close()


def update(model, critic, episodes, seed, steps=32):
    """Reuse the existing GAE, PPO clip, entropy and KL guard.
    Critic is a separate value head on detached public actor features.
    """
    data = []
    for view, episode in episodes:
        rows = episode['decisions']
        if not rows:
            continue
        rewards = [r['reward'] for r in rows]
        values = np.array([r['value'] for r in rows], np.float32)
        gains = advantages(rewards, values)
        for row, gain, value in zip(rows, gains, values):
            data.append((view, row, float(gain), float(gain + value)))
    if not data:
        raise ValueError('No on-policy transitions')
    gains = np.array([x[2] for x in data], np.float32)
    gains = (gains - gains.mean()) / max(float(gains.std()), 1e-6)
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    value_optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
    model.train()
    critic.train()
    losses = []
    value_losses = []
    changes = []
    order = []
    for _ in range(steps):
        if not order:
            order = list(range(len(data)))
            rng.shuffle(order)
        ix = order[:64]
        del order[:64]
        samples = [policy.training_sample(data[i][0], data[i][1]) for i in ix]
        image, nums, mask, cellmask, card, cell, spatial = zip(*samples)
        tensor = lambda x: torch.from_numpy(np.stack(x))
        summary, fields = model.look(tensor(image), tensor(nums))
        logp, spread = probabilities(
            model,
            summary,
            fields,
            tensor(mask),
            torch.tensor(card),
            torch.tensor(cell),
            tensor(cellmask),
            torch.tensor(spatial),
        )
        old = torch.tensor([data[i][1]['old_logp'] for i in ix])
        diff = logp - old
        ratio = diff.exp()
        kl = float((ratio - 1 - diff).mean().detach())
        if not np.isfinite(kl):
            raise RuntimeError('Nonfinite PPO probability')
        # A guard before applying another update, not a claim of exact KL.
        if kl > MAX_CHANGE:
            break
        gain = torch.from_numpy(gains[ix])
        loss = -(torch.minimum(ratio * gain, ratio.clamp(1 - CLIP, 1 + CLIP) * gain) + CURIOSITY * spread).mean()
        value_loss = F.mse_loss(critic(summary.detach())[:, 0], torch.tensor([data[i][3] for i in ix]))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        value_optimizer.step()
        losses.append(float(loss.detach()))
        value_losses.append(float(value_loss.detach()))
        changes.append(kl)
    model.eval()
    critic.eval()
    return dict(
        transitions=len(data),
        updates=len(losses),
        loss=mean(losses) if losses else None,
        value_loss=mean(value_losses) if value_losses else None,
        approx_kl=max(changes + [0.0]),
        stopped_early=len(losses) < steps,
    )
