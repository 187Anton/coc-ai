#!/usr/bin/env python3
# policy.py - Das neuronale Netz: Beobachtung rein, Aktion raus.
#
# WAS MACHT DAS NETZ? Es beantwortet zwei Fragen nacheinander:
#     1. WELCHE KARTE?  (oder warten)          -> eine Zahl pro Karte
#     2. WOHIN damit?   (hängt von der Karte ab) -> eine Zahl pro Feld (50 x 50 = 2500)
# Je größer die Zahl, desto wahrscheinlicher wird die Karte oder das Feld gewählt.
# Verbotene Karten und Felder bekommen "minus unendlich", also Wahrscheinlichkeit 0.
#
# AUFBAU: Die Karte der Basis ist wie ein Bild mit 15 Farben. Dafür nimmt man Faltungen (Conv2d):
# kleine Fenster (3 x 3 Felder), die über das Bild gleiten und Muster erkennen, z. B.
# "Luftabwehr neben Mauer". Weil das Fenster überall dasselbe ist, gilt ein gelerntes Muster auch
# an anderer Stelle der Karte. Das ist wichtig für fremde Basen.
# Das Bild wird gleich verkleinert (50 -> 25 -> 13 Felder), damit das Netz größere Zusammenhänge
# sieht, und am Ende wieder vergrößert, damit es ein genaues Feld nennen kann. Fast alle Rechnung
# passiert im kleinen Bild. So übt das Netz auf dem Codespace in derselben Zeit viel mehr Lagen.

import torch
from torch import nn
from torch.nn import functional as F

from lalo_env import MAP_SIZE


class LaloNet(nn.Module):
    def __init__(self, channels, numbers, cards, width=32):
        super().__init__()
        self.settings = {"channels": channels, "numbers": numbers, "cards": cards, "width": width}
        # +2: Zwei Zusatz-Ebenen mit der x- und y-Position, sonst weiß eine Faltung nicht, WO sie gerade ist
        self.middle = nn.Conv2d(channels + 2, width, 4, stride=2, padding=1)      # 50 -> 25 Felder
        self.coarse = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1)         # 25 -> 13 Felder
        self.think = nn.Conv2d(2 * width, 2 * width, 3, padding=1)
        # Zusammenfassung der ganzen Lage: Karte (Durchschnitt + Maximum) und die einzelnen Zahlen
        self.summary = nn.Sequential(nn.Linear(4 * width + numbers, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.card_head = nn.Linear(128, cards)
        # Feldwahl: Jede Karte bekommt eine "Suchanfrage", die mit jedem Feld verglichen wird
        self.up_middle = nn.Conv2d(3 * width, width, 3, padding=1)
        # Vergrößern 25 -> 50: Für jedes kleine Feld 4 Werte berechnen und als 2 x 2 Felder auslegen
        self.up_fine = nn.Conv2d(width, 4 * width, 1)
        self.card_query = nn.Embedding(cards, width)
        self.state_query = nn.Linear(128, width)
        line = torch.linspace(-1, 1, MAP_SIZE)
        self.register_buffer("position", torch.stack([line.expand(MAP_SIZE, -1), line[:, None].expand(-1, MAP_SIZE)]))

    def look(self, maps, numbers):
        """Beobachtung verarbeiten. Ergebnis: (Zusammenfassung, Merkmale pro Feld)."""
        position = self.position.expand(len(maps), -1, -1, -1)
        # channels_last = andere Reihenfolge im Speicher. Ergebnis gleich, auf dem Prozessor rund 30 % schneller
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
        """Eine Aktion auswürfeln (nach den Wahrscheinlichkeiten des Netzes).

        Warum würfeln und nicht immer das Beste nehmen? Nur wer auch mal etwas anderes probiert, kann
        etwas Besseres finden. temperature unter 1 = vorsichtiger, über 1 = experimentierfreudiger."""
        summary, fields = self.look(torch.from_numpy(observation["map"])[None],
                                    torch.from_numpy(observation["numbers"])[None])
        scores = self.card_scores(summary, torch.from_numpy(env.card_mask())[None])
        card = torch.multinomial(F.softmax(scores / temperature, dim=1), 1, generator=generator)[:, 0]
        if env.cards[int(card)]["kind"] in ("wait", "hero_ability"):
            return int(card), 0                          # braucht kein Feld
        scores = self.cell_scores(summary, fields, card, torch.from_numpy(env.cell_mask(int(card)))[None])
        cell = torch.multinomial(F.softmax(scores / temperature, dim=1), 1, generator=generator)
        return int(card), int(cell)
