#!/usr/bin/env python3
# improve.py - Das Netz wird aus seinen EIGENEN Kämpfen besser, ohne Vorbild.
#
# WARUM? learn.py macht Anton nach. Damit wird die KI höchstens so gut wie Antons Angriff mit
# kleinen Fehlern. Um besser zu werden, muss sie selbst herausfinden, was gut und was schlecht war.
# Das nennt man "bestärkendes Lernen" (Reinforcement Learning). Dieses Verfahren hier heißt PPO.
#
# ZWEI NETZE
#   Spieler:   das Netz aus learn.py. Es wählt die Aktionen.
#   Kritiker:  schaut auf die Lage und schätzt, wie viel Belohnung bis zum Ende noch kommt.
#
# ABLAUF EINER RUNDE
#   1. Der Spieler macht viele Kämpfe. Er würfelt dabei ein wenig, also läuft jeder Kampf anders.
#   2. Für jede Aktion wird gefragt: Lief es danach BESSER oder SCHLECHTER, als der Kritiker
#      vorher erwartet hat? Diese Differenz heißt "Vorteil".
#      Beispiel: Der Kritiker erwartet noch 40 %. Nach dem Frostzauber kommen 48 %. Vorteil: +8 %.
#   3. Aktionen mit positivem Vorteil werden etwas wahrscheinlicher, die mit negativem seltener.
#   4. Der Kritiker lernt aus denselben Kämpfen, besser zu schätzen.
#
# WARUM NUR KLEINE SCHRITTE? 120 Kämpfe sind wenig, Glück und Pech verfälschen das Bild. Deshalb darf
# sich der Spieler pro Runde nur wenig ändern (CLIP und MAX_CHANGE). Sonst verlernt er in einer
# schlechten Runde alles.
#
# WORAUF ACHTEN? Auf die Spalte "Schnitt": die Belohnung im Mittel der letzten 5 Runden. Einzelne Runden
# schwanken. Hier geht es langsam voran, das Netz braucht viele Runden.
#
# VIELE BASEN: Geübt wird auf allen Basen aus bases.py, jedes Mal zufällig gedreht oder gespiegelt. Alle
# paar Runden folgt eine Prüfung auf Basen, auf denen NIE gelernt wird. Diese Zeile ist die wichtigste:
# Steigt sie, lernt die KI wirklich angreifen. Steigt nur der Schnitt, lernt sie auswendig.
#
# SPIEGELSTUNDE: Das Startnetz kann seine alte Basis nur in EINER Lage. Deshalb lernt es ganz am Anfang aus
# seinen eigenen 3-Sterne-Kämpfen auch die 7 gedrehten Fassungen. Dafür sind keine neuen Kämpfe nötig: Dreht
# man die Lage und das gewählte Feld gleich mit, ist es wieder ein richtiges Beispiel.
#
# Aufruf im Codespace:
#     .venv/bin/python training/improve.py --start results/training/improve1 --out results/training/multi1
# Abbrechen mit Strg+C. Weiter mit demselben Befehl plus --resume.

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

from learn import Trainer, average, free_memory, summary   # zuerst: macht den Ordner attack/ bekannt
from bases import TEST, TRAINING, TURNS, BaseBook
from check_env import play_actions
from engine_live import Engine, turn_point
from lalo_env import MAP_SIZE, REPO, TROOP_KINDS
from policy import LaloNet

LOOKBACK = 0.97       # Wie weit zurück bekommt eine Aktion Lob oder Tadel? 0,97 = rund 33 Entscheidungen
CLIP = 0.15           # Ist eine Aktion schon 15 % wahrscheinlicher geworden, treibt das Lernen sie nicht weiter an
MAX_CHANGE = 0.03     # Hat sich der Spieler insgesamt so stark verändert, ist für diese Runde Schluss
WARM_UP = 2           # In den ersten Runden lernt nur der Kritiker. Vorher wären seine Urteile wertlos.
CURIOSITY = 0.002     # Kleine Belohnung fürs Ausprobieren, damit das Netz nicht zu früh starr wird
MIRROR_GAMES = 60     # So viele Kämpfe spielt das Startnetz für die Spiegelstunde, die mit 3 Sternen zählen
MIRROR_STEPS = 200    # So viele Lernschritte (je 256 Lagen) dauert sie
AVERAGE_ROUNDS = 5    # Über so viele Runden wird die Spalte "Schnitt" gemittelt


class Improver(Trainer):
    """Benutzt das Mitschreiben und Auspacken der Lagen aus learn.py."""

    def __init__(self, engine, args):
        super().__init__(engine, args)
        self.book = BaseBook(engine)
        saved = torch.load((args.out if args.resume else args.start) / ("improve.pt" if args.resume else "net_best.pt"))
        if saved["settings"] != self.net.settings:
            raise SystemExit("Dieses Netz passt nicht zur jetzigen Umgebung. Bitte erst mit learn.py neu lernen.")
        self.net.load_state_dict(saved["weights"])
        # Der Kritiker ist gleich aufgebaut, hat aber nur EINEN Ausgang: die geschätzte Belohnung.
        self.critic = LaloNet(**{**self.net.settings, "cards": 1})
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=args.rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        kinds = [card["kind"] for card in self.env.cards]
        self.needs_cell = torch.tensor([kind not in ("wait", "hero_ability") for kind in kinds])
        self.is_troop = torch.tensor([kind in TROOP_KINDS for kind in kinds])
        self.deploy_channel = self.env.channels.index("Absetzbar")
        if args.resume:
            self.critic.load_state_dict(saved["critic"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
            self.history = saved["history"] if "history" in saved else self.read_old_history()
            self.repair_best_net()
            print(f"Weiter ab Runde {len(self.history) + 1}")
        else:                                            # Eingang vom Spieler übernehmen: Der sieht schon sinnvoll
            theirs, own = self.net.state_dict(), self.critic.state_dict()
            self.critic.load_state_dict({key: theirs[key] if theirs[key].shape == value.shape else value
                                         for key, value in own.items()})
            if (args.start / "improve.pt").exists():     # noch besser: Dort gibt es schon einen geübten Kritiker
                self.critic.load_state_dict(torch.load(args.start / "improve.pt")["critic"])

    # --- Spielen --------------------------------------------------------
    def value(self, maps, numbers):
        """Schätzung des Kritikers: Wie viel Belohnung kommt ab hier noch?"""
        return self.critic.card_head(self.critic.look(maps, numbers)[0])[:, 0]

    def play_all(self, jobs):
        """Kämpfe parallel spielen. Ein Job ist ein Paar: (Umgebung, Funktion, die darin spielt)."""
        def run(pair):
            env, job = pair
            try:
                return job(env)
            finally:
                env.close()                              # Engine-Worker immer zurückgeben
        torch.set_num_threads(1)                         # die Prozessorkerne gehören jetzt den Kämpfen
        with ThreadPoolExecutor(max_workers=self.args.workers) as executor:
            return list(executor.map(run, jobs))

    def round_jobs(self):
        """Alle Basen gleich oft, jedes Mal in einer zufälligen Lage."""
        names = [self.args.bases[number % len(self.args.bases)] for number in range(self.args.games)]
        return [self.own_job(name, self.rng.randrange(TURNS)) for name in names]

    def exam(self):
        """Prüfung auf Basen, auf denen nie gelernt wird. Immer dieselben Würfel, damit man Runden vergleichen kann."""
        dice, self.rng = self.rng, random.Random(0)
        jobs = [self.own_job(name, 0) for name in TEST for _ in range(self.args.exam_games)]
        self.rng = dice
        games = [game for game, _ in self.play_all(jobs)]
        return {name: summary([game for game in games if game["base"] == name]) for name in TEST}

    def save_replay(self, game, name):
        """Kampf noch einmal spielen und als Aufnahme für den Playground speichern."""
        def job(env):
            play_actions(env, game["actions"])
            return env.battle.recording()
        recording = self.play_all([(self.book.env(game["base"], game["turn"]), job)])[0]
        (self.args.out / name).write_text(json.dumps(recording), encoding="utf-8")

    def own_job(self, base, turn):
        """Ein Kampf des Spielers. Für jede Aktion wird der Vorteil gleich mit ausgerechnet."""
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
                kept.append(len(rows) > before)          # Vom Warten wird nur ein Teil aufgeschrieben
                observation, reward, _, info = env.step(action)
                rewards.append(reward)
            game = self._tag({**info, "reward": round(sum(rewards), 2), "actions": list(env.actions)}, "Netz")
            game.update(base=base, turn=turn)
            gains = advantages(rewards, values)
            kept = np.array(kept)
            targets = gains + np.array(values, dtype=np.float32)      # das hätte der Kritiker schätzen sollen
            return game, (*self._to_lesson(rows), torch.from_numpy(gains[kept]), torch.from_numpy(targets[kept]))
        return self.book.env(base, turn), job

    # --- Lernen ---------------------------------------------------------
    def mirror_lesson(self):
        """Spiegelstunde (siehe oben): die eigenen guten Kämpfe in allen 8 Lagen nachahmen."""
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
            loss = -(chance * weights[batch]).sum() / weights[batch].sum()      # richtige Aktion wahrscheinlicher machen
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        print(f"Spiegelstunde: {len(good)} gute Kämpfe in {TURNS} Lagen gelernt. Fehler in gedrehten Lagen "
              f"{sum(losses[1:TURNS]) / (TURNS - 1):.1f} -> {sum(losses[1 - TURNS:]) / (TURNS - 1):.1f}", flush=True)

    def chances(self, maps, numbers, card_masks, cards, cells):
        """Wie wahrscheinlich ist genau diese Aktion (als Logarithmus)? Und wie sehr streut die Kartenwahl?"""
        heat = self.args.temperature                     # so wie beim Spielen gewürfelt wurde
        look, fields = self.net.look(maps, numbers)
        card_chances = F.log_softmax(self.net.card_scores(look, card_masks) / heat, dim=1)
        spread = -(card_chances.exp() * card_chances.masked_fill(~card_masks, 0)).sum(1)
        chance = card_chances.gather(1, cards[:, None])[:, 0]
        placed = self.needs_cell[cards]
        if placed.any():
            # Truppen dürfen nur auf absetzbare Felder. Welche das sind, steht in der Lage selbst.
            allowed = maps[placed, self.deploy_channel].flatten(1) > 0.5
            allowed = allowed | ~self.is_troop[cards[placed]][:, None]
            scores = self.net.cell_scores(look[placed], fields[placed], cards[placed], allowed)
            cell_chances = F.log_softmax(scores / heat, dim=1).gather(1, cells[placed][:, None])[:, 0]
            chance = chance.index_add(0, placed.nonzero()[:, 0], cell_chances)
        return chance, spread

    def improve(self, lessons, train_player):
        """Aus den Kämpfen einer Runde lernen. Gibt zurück, wie stark sich der Spieler verändert hat."""
        packed, *columns = zip(*lessons)
        packed = [item for lesson in packed for item in lesson]
        numbers, card_masks, cards, cells, weights, gains, targets = (torch.cat(column) for column in columns)
        weights = weights.float()
        # Auf eine einheitliche Größe bringen: Durchschnitt 0, Streuung 1
        mean = (gains * weights).sum() / weights.sum()
        gains = (gains - mean) / (((gains - mean) ** 2 * weights).sum() / weights.sum()).sqrt().clamp(min=1e-6)
        torch.set_num_threads(self.args.workers)

        def batches(size):
            for batch in torch.randperm(len(cards)).split(size):
                yield batch, self._unpack([packed[number] for number in batch.tolist()])

        # Der Kritiker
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

        # Der Spieler. Zuerst festhalten, wie wahrscheinlich jede Aktion VOR dem Lernen war.
        old = torch.empty(len(cards))
        with torch.no_grad():
            for batch, maps in batches(256):
                old[batch] = self.chances(maps, numbers[batch], card_masks[batch], cards[batch], cells[batch])[0]
        changes = []
        for batch, maps in (item for _ in range(self.args.epochs) for item in batches(256)):
            chance, spread = self.chances(maps, numbers[batch], card_masks[batch], cards[batch], cells[batch])
            difference = chance - old[batch]
            ratio = difference.exp()                 # 1,1 = die Aktion ist jetzt 10 % wahrscheinlicher
            gain = torch.minimum(ratio * gains[batch], ratio.clamp(1 - CLIP, 1 + CLIP) * gains[batch])
            loss = -((gain + CURIOSITY * spread) * weights[batch]).sum() / weights[batch].sum()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optimizer.step()
            changes.append(float(((ratio - 1 - difference) * weights[batch]).detach().sum() / weights[batch].sum()))
            if len(changes) >= 10 and sum(changes[-10:]) / 10 > MAX_CHANGE:
                break                                    # weit genug verändert, erst wieder neue Kämpfe spielen
        return sum(changes[-10:]) / len(changes[-10:])

    # --- Speichern --------------------------------------------------------
    def save_state(self):
        # Der Verlauf steckt mit in improve.pt. So passen Netz und Rundennummer immer zusammen.
        save_net({"settings": self.net.settings, "weights": self.net.state_dict(), "critic": self.critic.state_dict(),
                  "optimizer": self.optimizer.state_dict(), "critic_optimizer": self.critic_optimizer.state_dict(),
                  "history": self.history}, self.args.out / "improve.pt")
        # Dieselben Zahlen noch einmal als Text, nur zum Nachlesen
        text = self.args.out / "history.tmp"
        text.write_text(json.dumps(self.history, indent=1), encoding="utf-8")
        text.replace(self.args.out / "history.json")

    def read_old_history(self):
        """Läufe von vor dem 22.12. abends haben den Verlauf nur in history.json. War das Laufwerk voll,
        kann diese Datei leer oder halb sein. Das Netz ist trotzdem in Ordnung, nur die Zählung beginnt neu."""
        try:
            return json.loads((self.args.out / "history.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("history.json ist unlesbar. Das Netz lernt normal weiter, die Runden zählen wieder ab 1.")
            return []

    def repair_best_net(self):
        """Ist net_best.pt fehlend oder halb geschrieben, tritt das zuletzt gespeicherte Netz an seine Stelle."""
        target = self.args.out / "net_best.pt"
        try:
            torch.load(target)
        except Exception:                                # torch meldet kaputte Dateien mit verschiedenen Fehlern
            print("net_best.pt ist unlesbar und wird durch das zuletzt gespeicherte Netz ersetzt.")
            save_net({"settings": self.net.settings, "weights": self.net.state_dict()}, target)


def save_net(content, target):
    """Erst fertig schreiben, dann umbenennen. So bleibt bei Abbruch oder vollem Laufwerk die alte Datei heil."""
    unfinished = target.with_suffix(".tmp")
    torch.save(content, unfinished)
    unfinished.replace(target)


def turn_maps(maps, turn):
    """Karten-Ebenen genauso drehen wie turn_point die Punkte."""
    if turn & 1:
        maps = maps.transpose(2, 3)
    if turn & 2:
        maps = maps.flip(3)
    if turn & 4:
        maps = maps.flip(2)
    return maps


def advantages(rewards, values):
    """Vorteil jeder Aktion: War das Ergebnis danach besser oder schlechter als erwartet?

    Gerechnet wird von hinten nach vorn. So bekommt eine Aktion auch Lob für Prozente, die erst
    einige Sekunden später fallen. Je weiter weg, desto weniger zählt es (LOOKBACK)."""
    gains, later = np.zeros(len(rewards), dtype=np.float32), 0.0
    for step in reversed(range(len(rewards))):
        next_value = values[step + 1] if step + 1 < len(values) else 0.0     # nach dem Ende kommt nichts mehr
        surprise = rewards[step] + next_value - values[step]
        later = surprise + LOOKBACK * later
        gains[step] = later
    return gains


def mean_percent(games):
    return sum(game["destruction"] for game in games) / len(games)


def show_exam(when, results):
    print(f"      Prüfung {when}: " + "  |  ".join(f"{name} {text}" for name, text in results.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Das Netz aus eigenen Kämpfen verbessern")
    parser.add_argument("--start", type=Path, default=REPO / "results/training/improve1",
                        help="Ordner mit dem Startnetz (net_best.pt)")
    parser.add_argument("--out", type=Path, default=REPO / "results/training/multi1")
    parser.add_argument("--bases", nargs="+", choices=TRAINING, default=list(TRAINING), help="Übungsbasen (siehe bases.py)")
    parser.add_argument("--minutes", type=float, default=120, help="Danach wird keine neue Runde mehr begonnen")
    parser.add_argument("--games", type=int, default=126, help="Kämpfe pro Runde")
    parser.add_argument("--exam-every", type=int, default=5, help="Prüfung auf fremden Basen alle ... Runden")
    parser.add_argument("--exam-games", type=int, default=20, help="Kämpfe pro Prüfungsbasis")
    parser.add_argument("--epochs", type=int, default=4, help="Wie oft pro Runde höchstens aus denselben Kämpfen gelernt wird")
    parser.add_argument("--rate", type=float, default=3e-4, help="Schrittweite beim Lernen")
    parser.add_argument("--temperature", type=float, default=0.7, help="Wie viel das Netz würfelt (1 = viel)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Letzten Stand weiterlernen")
    args = parser.parse_args()
    if args.games < len(args.bases):
        raise SystemExit("--games muss mindestens so groß sein wie die Zahl der Übungsbasen.")
    if not args.resume and (args.out / "improve.pt").exists():
        raise SystemExit(f"In {args.out} liegt schon ein Lauf. Weiterlernen mit --resume, "
                         "oder mit --out einen neuen Ordner angeben.")
    if not args.resume and not (args.start / "net_best.pt").exists():
        raise SystemExit(f"In {args.start} liegt kein gelerntes Netz. Bitte zuerst learn.py laufen lassen.")
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    with Engine(workers=args.workers) as engine:
        trainer = Improver(engine, args)
        trainer.rng.seed(args.seed + len(trainer.history))            # nach --resume neue Zufallszahlen
        best_game = None
        try:
            if not args.resume:
                # Je ein Probekampf. Lässt sich eine Basis nicht spielen, soll das sofort auffallen, nicht erst nachts.
                trainer.play_all([trainer.own_job(name, 1 + number % 7) for number, name in enumerate(args.bases)])
                print(f"{len(args.bases)} Übungsbasen geladen, Probekämpfe haben geklappt", flush=True)
                show_exam("vor dem Lernen", trainer.exam())
                trainer.mirror_lesson()
            print("\nRunde | Netz (spielt allein)                        | Schnitt | Änderung | RAM frei | Minuten "
                  "| Prozent auf " + ", ".join(args.bases))
            while (time.perf_counter() - started) / 60 < args.minutes:
                number = len(trainer.history) + 1
                player = copy.deepcopy(trainer.net.state_dict())      # der Stand, der gleich spielt
                played = trainer.play_all(trainer.round_jobs())
                games = [game for game, _ in played]
                change = trainer.improve([lesson for _, lesson in played], train_player=number > WARM_UP)
                recent = [row["net_reward"] for row in trainer.history[-AVERAGE_ROUNDS + 1:]] + [average(games)]
                mean = sum(recent) / len(recent)
                best_before = max((row["mean_reward"] for row in trainer.history), default=-math.inf)
                if mean > best_before:                                # bestes Netz nach dem Schnitt, nicht nach Glück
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
                      f"| {'Kritiker' if number <= WARM_UP else f'{change:8.4f}'} | {free_memory():5.1f} GB "
                      f"| {(time.perf_counter() - started) / 60:7.0f} "
                      f"| {' '.join(f'{value:3.0f}' for value in trainer.history[-1]['bases'].values())}", flush=True)
                if "exam" in trainer.history[-1]:
                    show_exam(f"nach Runde {number}", trainer.history[-1]["exam"])
        except KeyboardInterrupt:
            print("\nAbgebrochen. Der Stand der letzten fertigen Runde ist gespeichert.")
            return
        if best_game:
            trainer.save_replay(best_game, "best_net_replay.json")
    print(f"\nGespeichert in {args.out}. Bester Kampf zum Ansehen im Playground: best_net_replay.json")


if __name__ == "__main__":
    main()
