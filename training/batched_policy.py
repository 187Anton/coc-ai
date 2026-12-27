"""Batched inference for the public network policy of continuous_policy.

choose_batch evaluates the network once for several independent battles and
then samples each action with the random generator of its own battle, so the
random streams stay separate. With identical network outputs it returns the
same actions as continuous_policy.choose. Batched convolutions can differ from
single ones in the last floating-point digits; tests report how often that
changes a sampled action.

rollout_batch plays several battles in lockstep: one network call per decision
round, then all environments step in parallel threads, which overlaps the
native simulation of different engine workers. Python work stays in one
process. It does not train and does not change the network.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from continuous_policy import View


def _pick(values, generator, temperature):
    if temperature == 0:
        return int(values.argmax())
    return int(torch.multinomial(F.softmax(values / temperature, dim=1), 1, generator=generator))


@torch.inference_mode()
def choose_batch(model, views, frames, generators, temperature):
    """One (card, cell) per view, sampled like continuous_policy.choose."""
    encoded = [view.encode(frame) for view, frame in zip(views, frames)]
    images = torch.from_numpy(np.stack([e[0] for e in encoded]))
    numbers = torch.from_numpy(np.stack([e[1] for e in encoded]))
    masks = torch.from_numpy(np.stack([e[2] for e in encoded]))
    summary, fields = model.look(images, numbers)
    card_scores = model.card_scores(summary, masks)
    cards = [_pick(card_scores[i:i + 1], generators[i], temperature) for i in range(len(views))]
    spatial = [i for i, view in enumerate(views) if view.cards[cards[i]]['kind'] not in ('wait', 'hero_ability')]
    cells = [0] * len(views)
    if spatial:
        index = torch.tensor(spatial)
        cell_masks = torch.from_numpy(np.stack([views[i].cell_mask(cards[i]) for i in spatial]))
        scores = model.cell_scores(summary[index], fields[index], torch.tensor([cards[i] for i in spatial]), cell_masks)
        for row, i in enumerate(spatial):
            cells[i] = _pick(scores[row:row + 1], generators[i], temperature)
    return list(zip(cards, cells))


def _result(actual, invalid):
    state = actual.battle.state
    return dict(stars=state['stars'], destruction=state['destruction'], tick=actual.battle.tick,
                actions=list(actual.actions), valid=invalid is None and actual.done,
                rejected=list(actual.rejected), reason=invalid)


def rollout_batch(actuals, public, model, seeds, temperature=0.0, *, threads=True):
    """Play one battle per environment, like continuous_policy.rollout for each seed.

    The environments need separate engine workers (Engine(workers=len(actuals))).
    """
    if len(actuals) != len(seeds):
        raise ValueError('One seed per environment')
    model.eval()
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    executor = ThreadPoolExecutor(len(actuals)) if threads and len(actuals) > 1 else None
    results = [None] * len(actuals)
    try:
        for actual in actuals:
            actual.reset(observe=False)
        views = [View(actual, public) for actual in actuals]
        active = list(range(len(actuals)))
        while active:
            frames = [views[i].frame() for i in active]
            actions = choose_batch(model, [views[i] for i in active], frames,
                                   [generators[i] for i in active], temperature)
            stepping = []
            for i, frame, (card, cell) in zip(active, frames, actions):
                actual = actuals[i]
                if not actual.card_mask()[card] or not actual.cell_mask(card)[cell]:
                    results[i] = _result(actual, 'public action rejected')
                    continue
                views[i].record(frame, card, cell)
                stepping.append((i, card, cell))

            def step(item):
                i, card, cell = item
                actuals[i].step((card, cell), observe=False)

            if executor is not None:
                list(executor.map(step, stepping))
            else:
                for item in stepping:
                    step(item)
            for i, _, _ in stepping:
                if actuals[i].rejected:
                    results[i] = _result(actuals[i], 'native rejection')
                elif actuals[i].done:
                    results[i] = _result(actuals[i], None)
            active = [i for i in active if results[i] is None]
        return results
    finally:
        if executor is not None:
            executor.shutdown()
        for actual in actuals:
            actual.close()
