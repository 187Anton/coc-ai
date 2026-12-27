#!/usr/bin/env python3
"""Neural network that maps an observation to a card and a cell.

The network first scores the cards (including waiting) and then the 2500 cells for the chosen
card. Illegal cards and cells are masked. Strided convolutions reduce the map from 50 to 13
cells, where most of the computation takes place, before it is upsampled for the cell choice.
"""

import torch
from torch import nn
from torch.nn import functional as F

from lalo_env import MAP_SIZE


class LaloNet(nn.Module):
    def __init__(self, channels, numbers, cards, width=32):
        super().__init__()
        self.settings = {"channels": channels, "numbers": numbers, "cards": cards, "width": width}
        # Two extra channels encode the x and y position.
        self.middle = nn.Conv2d(channels + 2, width, 4, stride=2, padding=1)      # 50 -> 25 cells
        self.coarse = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1)         # 25 -> 13 cells
        self.think = nn.Conv2d(2 * width, 2 * width, 3, padding=1)
        # Global summary: mean and maximum over the map, plus the numbers
        self.summary = nn.Sequential(nn.Linear(4 * width + numbers, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.card_head = nn.Linear(128, cards)
        # Each card forms a query that is compared with the features of each cell.
        self.up_middle = nn.Conv2d(3 * width, width, 3, padding=1)
        # Upsample 25 -> 50 by arranging four values per cell as 2 x 2 cells.
        self.up_fine = nn.Conv2d(width, 4 * width, 1)
        self.card_query = nn.Embedding(cards, width)
        self.state_query = nn.Linear(128, width)
        line = torch.linspace(-1, 1, MAP_SIZE)
        self.register_buffer("position", torch.stack([line.expand(MAP_SIZE, -1), line[:, None].expand(-1, MAP_SIZE)]))

    def look(self, maps, numbers):
        """Process an observation into (summary, features per cell)."""
        position = self.position.expand(len(maps), -1, -1, -1)
        # channels_last gives the same result and is about 30 % faster on the CPU.
        picture = torch.cat([maps, position], dim=1).contiguous(memory_format=torch.channels_last)
        middle = F.relu(self.middle(picture))
        coarse = F.relu(self.coarse(middle))
        coarse = coarse + F.relu(self.think(coarse))
        summary = self.summary(torch.cat([coarse.mean((2, 3)), coarse.amax((2, 3)), numbers], dim=1))
        up = F.interpolate(coarse, size=middle.shape[2:])
        up = F.relu(self.up_middle(torch.cat([up, middle], dim=1)))
        fields = F.pixel_shuffle(self.up_fine(up), 2)
        return summary, fields

    def card_scores(self, summary, card_mask):
        return self.card_head(summary).masked_fill(~card_mask, -torch.inf)

    def cell_scores(self, summary, fields, card, cell_mask):
        query = self.card_query(card) + self.state_query(summary)
        scores = torch.einsum("bchw,bc->bhw", fields, query).flatten(1) / query.shape[1] ** 0.5
        return scores.masked_fill(~cell_mask, -torch.inf)

    @torch.inference_mode()
    def choose(self, observation, env, generator, temperature=1.0):
        """Sample an action from the policy. Temperatures below 1 reduce exploration."""
        summary, fields = self.look(torch.from_numpy(observation["map"])[None],
                                    torch.from_numpy(observation["numbers"])[None])
        scores = self.card_scores(summary, torch.from_numpy(env.card_mask())[None])
        card = torch.multinomial(F.softmax(scores / temperature, dim=1), 1, generator=generator)[:, 0]
        if env.cards[int(card)]["kind"] in ("wait", "hero_ability"):
            return int(card), 0
        scores = self.cell_scores(summary, fields, card, torch.from_numpy(env.cell_mask(int(card)))[None])
        cell = torch.multinomial(F.softmax(scores / temperature, dim=1), 1, generator=generator)
        return int(card), int(cell)
