#!/usr/bin/env python3
# learn.py - Hier lernt die KI: erst Anton nachahmen, dann aus ihren eigenen besten Kämpfen.
#
# ABLAUF
#   Start:  Antons Angriff wird mit kleinen zufälligen Änderungen oft gespielt. Die Kämpfe kommen
#           in eine Sammlung.
#   Runde:  1. Die besten Kämpfe der Sammlung heraussuchen ("Vorbilder")
#           2. Das Netz lernt, in jeder Lage dasselbe zu tun wie die Vorbilder (Nachahmung)
#           3. Das Netz spielt selbst. Ein "Lehrer" schaut zu: Er kennt den Plan eines Vorbilds und
#              schreibt in jeder Lage auf, was jetzt richtig gewesen wäre. Diese Korrekturen kommen
#              in den Lernstoff. Ohne sie lernt das Netz nur Lagen kennen, in denen alles nach Plan
#              lief. Kommt es einmal zu spät, weiß es nicht weiter, wartet und fällt immer weiter
#              zurück. Genau das war im ersten Lauf am 22.12. das Problem.
#           4. Zusätzlich werden Vorbilder leicht verändert (Mutation). Das sorgt für Nachschub,
#              auch wenn das Netz am Anfang noch schlecht spielt.
#           5. Alles kommt in die Sammlung, und die nächste Runde beginnt.
#   So werden die Vorbilder mit der Zeit besser, und das Netz zieht nach.
#
# WORAUF ACHTEN? Entscheidend ist die Spalte "Netz". Sie zeigt, was die KI selbst kann.
# Der "beste Kampf" allein sagt wenig, denn bei vielen Versuchen ist immer einer mit Glück dabei.
# Die Spalte "daneben" zeigt, wie genau das Netz die Vorbilder trifft: Abstand in Feldern (F) und
# Sekunden (s). Sinken die Zahlen, lernt das Netz. Sinken sie nicht mehr, ist das Nachahmen ausgereizt.
#
# GRENZE: Gelernt wird bisher nur auf EINER Basis. Das zeigt, ob das Lernen funktioniert. Für
# fremde Basen braucht das Netz viele verschiedene Basen, sonst lernt es diese eine auswendig.
#
# Aufruf im Codespace:
#     .venv/bin/python training/learn.py --minutes 60
# Mit Strg+C kann man jederzeit abbrechen, der Stand ist nach jeder Runde gespeichert.
# Weitermachen mit demselben Befehl plus --resume.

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
from human_replay import wobble                          # aus attack/ (Pfad setzt check_env)
from engine_live import TICKS_PER_SECOND, Engine, ticks
from lalo_env import CELLS, MAP_SIZE, PLACE_TICKS, REPO, WAIT_TICKS, LaloEnv
from policy import LaloNet

WAIT_KEEP = 0.35         # Gewartet wird viel öfter als gesetzt. Zum Lernen reicht ein Teil der Warte-Momente ...
WAIT_WEIGHT = 1 / WAIT_KEEP   # ... die dafür entsprechend mehr zählen, damit das Verhältnis stimmt
CORRECTION_ROUNDS = 3    # Korrekturen aus so vielen letzten Runden behalten


class Teacher:
    """Sagt in jeder Lage, was nach dem Plan eines Vorbilds als Nächstes kommt.

    Er rechnet in ABSTÄNDEN zur letzten eigenen Aktion ("Pfeil 0,5 s nach der Königin"), nicht in
    festen Sekunden. Ist das Netz irgendwo zu spät dran, verschiebt sich der Rest einfach mit."""

    def __init__(self, env, orders):
        self.env = env
        self.pending = []                 # [Abstand in Ticks zur vorigen Aktion, Karte, Feld]
        before = 0.0
        for seconds, card, cell in orders:
            self.pending.append([ticks(seconds - before), card, cell])
            before = seconds

    def advice(self):
        """Richtige Aktion für die aktuelle Lage."""
        allowed = self.env.card_mask()
        while self.pending and not allowed[self.pending[0][1]]:
            self.pending.pop(0)           # geht nicht mehr, z. B. Fähigkeit eines gefallenen Helden
        if not self.pending:
            return 1, 0                   # nichts mehr zu tun: lange warten
        gap, card, cell = self.pending[0]
        rest = self.env.last_action[0] + gap - self.env.battle.tick
        if rest <= WAIT_TICKS[0] // 2:
            return card, cell             # fällig oder überfällig: jetzt!
        return (1 if rest >= WAIT_TICKS[1] else 0), 0

    def played(self, card):
        """Das Netz hat eine Karte gespielt: den passenden Schritt im Plan abhaken."""
        for number, order in enumerate(self.pending):
            if order[1] == card:
                del self.pending[number]
                return


def score(game):
    """Wonach werden Vorbilder ausgesucht? Sterne und Prozent (Belohnung), bei Gleichstand der schnellere."""
    return game["reward"] - game["tick"] / 1_000_000


class Trainer:
    def __init__(self, engine, args):
        self.args = args
        setup, catalogue = prepare(engine)
        # Jeder parallele Kampf braucht seine eigene Umgebung
        self.envs = queue.Queue()
        for _ in range(args.workers):
            self.envs.put(LaloEnv(engine, setup))
        self.env = LaloEnv(engine, setup)                # nur zum Nachschlagen (Karten, Felder)
        self.attack = sorted(load("attacks/anton_video_attack.json")["actions"], key=lambda action: action["time"])
        self.catalogue = catalogue
        self.rng = random.Random(args.seed)
        torch.manual_seed(args.seed)
        self.net = LaloNet(channels=len(self.env.channels), cards=len(self.env.cards), numbers=self.env.count_numbers())
        # Zum Spielen dient der gleitende Durchschnitt der letzten Netz-Stände. Einzelne Stände schwanken
        # beim Lernen hin und her, der Durchschnitt spielt gleichmäßiger.
        self.player = torch.optim.swa_utils.AveragedModel(
            self.net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.games = []                                  # die Sammlung
        self.lessons = {}                                # Lernstoff je Vorbild (Beobachtungen + Aktionen)
        self.corrections = []                            # Lernstoff vom Lehrer, eine Liste je Runde
        self.history = []

    # --- Spielen --------------------------------------------------------
    def play_all(self, jobs):
        """Kämpfe parallel spielen. Ein Job ist eine Funktion, die eine Umgebung bekommt."""
        def run(job):
            env = self.envs.get()
            try:
                return job(env)
            finally:
                env.close()                              # Engine-Worker immer zurückgeben
                self.envs.put(env)
        torch.set_num_threads(1)                         # die Prozessorkerne gehören jetzt den Kämpfen
        with ThreadPoolExecutor(max_workers=self.args.workers) as executor:
            return list(executor.map(run, jobs))

    def human_job(self):
        """Antons Angriff mit kleinen Änderungen (0,3 s und 1 Feld)."""
        orders = human_orders(self.env, self.catalogue, wobble(self.attack, self.rng, 0.3, 1.0))
        return lambda env: self._tag(play_human(env, orders), "Anton")

    def net_job(self, model_game=None):
        """Das Netz spielt einen ganzen Kampf allein. Mit model_game schaut der Lehrer zu und schreibt mit."""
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
            game = self._tag({**info, "reward": round(total, 2), "actions": list(env.actions)}, "Netz")
            return game, self._to_lesson(rows) if rows else None
        return job

    def mutation_job(self, elite):
        """Ein Vorbild nehmen und etwa jeden fünften Befehl etwas verschieben (Zeit und Ort)."""
        orders, placed_at = [], {}
        for seconds, card, cell in self._orders(self.rng.choice(elite)):
            kind, source = self.env.cards[card]["kind"], self.env.cards[card]["source"]
            if self.rng.random() < 0.2:
                seconds = max(0.0, seconds + self.rng.gauss(0, 0.6))
                if kind != "hero_ability":
                    cell = self._nearby(card, cell)
            if kind == "hero":
                placed_at[source] = seconds
            if kind == "hero_ability":                   # eine Fähigkeit geht erst NACH dem Absetzen
                seconds = max(seconds, placed_at.get(source, 0) + 0.2)
            orders.append((seconds, card, cell))
        orders.sort(key=lambda order: order[0])
        return lambda env: self._tag(play_human(env, orders), "Mutation")

    def _nearby(self, card, cell):
        """Zufälliges erlaubtes Feld in der Nähe (meist 1 bis 3 Felder weiter)."""
        rows, columns = np.divmod(np.arange(CELLS), MAP_SIZE)
        x, y = cell % MAP_SIZE + self.rng.gauss(0, 1.5), cell // MAP_SIZE + self.rng.gauss(0, 1.5)
        distance = np.hypot(columns - x, rows - y)
        distance[~self.env.cell_mask(card)] = np.inf
        return int(distance.argmin())

    def _orders(self, game):
        """Aktionsliste -> Befehle mit Zeitpunkt (Wartezeiten zusammengezählt)."""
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

    # --- Lernen ---------------------------------------------------------
    def elite(self):
        """Die besten Kämpfe, jeder nur einmal."""
        unique = {tuple(map(tuple, game["actions"])): game for game in self.games}
        return sorted(unique.values(), key=score, reverse=True)[:self.args.elite]

    def lesson_job(self, key, game):
        """Ein Vorbild noch einmal spielen und dabei mitschreiben: Lage -> Aktion."""
        rng = np.random.default_rng(abs(hash(key)) % 2 ** 32)

        def job(env):
            rows = []
            observation = env.reset()
            for card, cell in game["actions"]:
                self._write_down(rows, rng, env, observation, card, cell)
                observation, _, _, info = env.step((card, cell))
            if (info["destruction"], info["tick"]) != (game["destruction"], game["tick"]):
                raise RuntimeError("Ein gespeicherter Kampf lief beim Wiederholen anders. Bitte melden!")
            return self._to_lesson(rows)
        return job

    @staticmethod
    def _write_down(rows, rng, env, observation, card, cell):
        """Eine Zeile Lernstoff: Lage -> richtige Aktion (vom Warten nur einen Teil, siehe WAIT_KEEP)."""
        is_wait = env.cards[card]["kind"] == "wait"
        if not is_wait or rng.random() < WAIT_KEEP:
            # Eine Karte braucht 75 KB, und es werden Zehntausende. Das füllt den Arbeitsspeicher. Die
            # Karten bestehen fast nur aus Nullen und Wiederholungen, deshalb werden sie gepackt (wie in
            # einer ZIP-Datei) und erst beim Lernen wieder ausgepackt.
            packed = zlib.compress(observation["map"].astype(np.float16).tobytes(), 1)
            rows.append((packed, observation["numbers"], env.card_mask(),
                         card, cell, WAIT_WEIGHT if is_wait else 1.0))

    @staticmethod
    def _to_lesson(rows):
        """Zeilen -> Spalten. Die gepackten Karten bleiben eine Liste, der Rest wird zu Tensoren."""
        maps, *others = zip(*rows)
        return list(maps), *(torch.from_numpy(np.array(column)) for column in others)

    def _unpack(self, packed):
        """Gepackte Karten -> ein Tensor (Anzahl, Ebenen, 50, 50)."""
        raw = b"".join(zlib.decompress(item) for item in packed)
        maps = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        return torch.from_numpy(maps).view(len(packed), -1, MAP_SIZE, MAP_SIZE)

    def learn(self, elite):
        """Nachahmen: Das Netz soll die Aktionen der Vorbilder wahrscheinlicher machen."""
        keys = [tuple(map(tuple, game["actions"])) for game in elite]
        self.lessons = {key: self.lessons[key] for key in keys if key in self.lessons}    # Altes vergessen
        missing = [(key, game) for key, game in zip(keys, elite) if key not in self.lessons]
        for (key, _), lesson in zip(missing, self.play_all([self.lesson_job(*pair) for pair in missing])):
            self.lessons[key] = lesson
        maps, *others = zip(*self.lessons.values(), *(lesson for old in self.corrections for lesson in old))
        maps = [packed for lesson in maps for packed in lesson]
        numbers, card_masks, cards, cells, weights = (torch.cat(column) for column in others)
        weights = weights.float()
        # Welche Karten brauchen ein Feld, und welche Felder sind dafür erlaubt?
        kinds = [card["kind"] for card in self.env.cards]
        needs_cell = torch.tensor([kind not in ("wait", "hero_ability") for kind in kinds])
        allowed = torch.from_numpy(np.stack([self.env.cell_mask(number) for number in range(len(kinds))]))

        torch.set_num_threads(self.args.workers)         # jetzt darf das Netz alle Kerne benutzen
        # Pro Runde eine feste Menge, zufällig aus dem Lernstoff gezogen. In der ersten Runde fängt das
        # Netz bei null an und bekommt mehr.
        amount, losses = self.args.moments * (1 if self.history else 2), []
        for _ in range(0, amount, 64):
            batch = torch.randint(len(cards), (64,))
            card = cards[batch]
            summary, fields = self.net.look(self._unpack([maps[number] for number in batch.tolist()]), numbers[batch])
            # Fehler 1: falsche Karte. Fehler 2: falsches Feld (nur bei Karten, die eins brauchen)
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
        last = losses[-len(losses) // 4:]                 # Fehler am Ende der Runde
        return sum(last) / len(last), len(cards)

    def deviation(self, games, elite):
        """Wie weit liegt das Netz neben den Vorbildern? Mittlerer Fehler in Feldern und Sekunden.

        Felder: Abstand zur nächsten Stelle, an der ein Vorbild dieselbe Karte benutzt hat. Die Reihenfolge
        zählt hier nicht. Sonst sähe es nach einem großen Fehler aus, wenn das Netz nur zwei Ballon-Gruppen
        vertauscht.
        Sekunden: Verglichen wird der Abstand zur vorigen eigenen Aktion, denn genau den soll das Netz lernen."""
        def by_use(game):
            table, count, before = {}, {}, 0.0
            for seconds, card, cell in self._orders(game):
                count[card] = count.get(card, 0) + 1
                table[card, count[card]] = (seconds - before, cell % MAP_SIZE, cell // MAP_SIZE)
                before = seconds
            return table
        models = [by_use(game) for game in elite]
        places = {}                                      # Karte -> alle Stellen der Vorbilder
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

    # --- Speichern und Laden ---------------------------------------------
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
        print(f"Weiter ab Runde {len(self.history) + 1} mit {len(self.games)} Kämpfen")

    def save_replay(self, game, name):
        """Kampf noch einmal spielen und als Aufnahme für den Playground speichern."""
        def job(env):
            play_actions(env, game["actions"])
            return env.battle.recording()
        (self.args.out / name).write_text(json.dumps(self.play_all([job])[0]), encoding="utf-8")


def free_memory():
    """Freier Arbeitsspeicher des Rechners in GB. Wird er knapp, beendet Linux das Programm ("Terminated")."""
    for line in open("/proc/meminfo", encoding="utf-8"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


def summary(games):
    """Kurzform: Sterne im Schnitt, mittlere Prozent, Anteil 3 Sterne."""
    percent = sorted(game["destruction"] for game in games)
    three = sum(game["stars"] == 3 for game in games)
    return f"{percent[len(percent) // 2]:3} % mittel, {three:2}x 3 Sterne von {len(games)}"


def average(games):
    return sum(game["reward"] for game in games) / len(games)


def main():
    parser = argparse.ArgumentParser(description="KI lernt aus Antons Angriff und aus eigenen Kämpfen")
    parser.add_argument("--minutes", type=float, default=60, help="Danach wird keine neue Runde mehr begonnen")
    parser.add_argument("--start-games", type=int, default=200, help="Kämpfe mit Antons Angriff am Anfang")
    parser.add_argument("--games", type=int, default=40, help="Kämpfe pro Runde: so viele vom Netz und so viele Mutationen")
    parser.add_argument("--elite", type=int, default=20, help="Anzahl Vorbilder")
    parser.add_argument("--moments", type=int, default=40000, help="So viele Lagen lernt das Netz pro Runde")
    parser.add_argument("--temperature", type=float, default=0.7, help="Wie viel das Netz beim Spielen würfelt (1 = viel)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Letzten Stand weiterlernen")
    parser.add_argument("--out", type=Path, default=REPO / "results/training/learn")
    args = parser.parse_args()
    if not args.resume and (args.out / "games.jsonl").exists():
        raise SystemExit(f"In {args.out} liegt schon ein Lauf. Weiterlernen mit --resume, "
                         "oder mit --out einen neuen Ordner angeben.")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    with Engine(workers=args.workers) as engine:
        trainer = Trainer(engine, args)
        if args.resume:
            trainer.resume()
        else:
            print(f"\nSpiele Antons Angriff {args.start_games}-mal mit kleinen Änderungen ...", flush=True)
            trainer.games = trainer.play_all([trainer.human_job() for _ in range(args.start_games)])
            trainer.save(best_net=False)
        human = [game for game in trainer.games if game["origin"] == "Anton"]
        print(f"Zum Vergleich, Anton mit kleinen Änderungen: {summary(human)}, Belohnung {average(human):.2f}\n")
        print("Runde | Netz (spielt allein)                      | daneben        | Mutationen | Vorbilder | bester Kampf   | RAM frei | Minuten")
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
                      f"| {fields:3.1f} F, {seconds:4.1f} s | {row['mutation_reward']:10.2f} | {row['elite_reward']:9.2f} | {best['stars']} Sterne {best['destruction']:3} % "
                      f"| {memory:5.1f} GB | {(time.perf_counter() - started) / 60:.0f}", flush=True)
        except KeyboardInterrupt:
            print("\nAbgebrochen. Der Stand der letzten fertigen Runde ist gespeichert.")
            return
        trainer.save_replay(trainer.elite()[0], "best_replay.json")
        own = [game for game in trainer.games if game["origin"] == "Netz"]
        if own:
            trainer.save_replay(max(own, key=score), "best_net_replay.json")
    print(f"\nGespeichert in {args.out}. Zum Ansehen im Playground: best_net_replay.json (Netz) und best_replay.json")


if __name__ == "__main__":
    main()
