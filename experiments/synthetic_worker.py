#!/usr/bin/env python3
"""A protocol-compatible stand-in for the native replay worker.

The process speaks the line protocol of the engine's replay-worker
(LOAD, RESET, STATE, LIVE, RUN, CLOSE, INFO, QUIT) and returns responses with
the same JSON fields and similar sizes. Combat is a simple deterministic model:
units fly or walk to the nearest building, damage it and are shot by
defenses in range. The results have no relation to real battle outcomes.

It exists to measure and test the Python side of the pipeline (transport,
JSON decoding, observation and controller code) without the game files.
Never report its battle results or throughput as native measurements.

The worker needs a manifest per battle document, written by
synthetic_engine.SyntheticEngine.prepare(). Optional CPU emulation:
SYNTHETIC_TICK_US spins the processor for that many microseconds per tick.
"""
import hashlib
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

MAX_TICKS = 11_250
TILE = 512
TICK_SECONDS = 0.016
BUILDING_OFFSET = 500_000_000
TRAP_OFFSET = 503_000_000
PROJECTILE_FRAMES = 48
SPELL_FRAMES = 96
LIVE_BUILDINGS, LIVE_ACTORS, LIVE_HEALTH, LIVE_PROJECTILES = 1, 2, 4, 8
LIVE_SPELLS, LIVE_DEFENSES, LIVE_RECALLS, LIVE_VISUALS = 16, 32, 64, 128
TESLA_DATA = 1_000_019

# Deterministic unit stats by data type prefix: (hit points, damage per second, speed in tiles per second)
HERO_STATS = (450_000, 900, 2.0)
UNIT_STATS = {4_000_005: (190_000, 700, 1.3), 4_000_076: (1_000_000, 0, 1.6),
              4_000_063: (300_000, 600, 1.4), 4_000_010: (12_000, 150, 2.0)}
DEFAULT_UNIT = (40_000, 250, 1.5)
SQUAD_MEMBERS = {4_000_199: (4_000_005, 3)}


def manifest_key(document):
    """The same key for a battle setup with or without commands and end tick."""
    setup = {key: value for key, value in document.items() if key not in ("cmd", "end_tick")}
    return hashlib.sha256(json.dumps(setup, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def spin(microseconds):
    """Consume processor time like a native simulation of the same length."""
    if microseconds <= 0:
        return
    end = time.perf_counter_ns() + int(microseconds * 1000)
    while time.perf_counter_ns() < end:
        pass


def health_text(value):
    """Buildings are printed in hit points with two decimals, like the native worker."""
    if value < 0:
        return "null"
    value = int(value)
    return f"{value // 100}.{value % 100:02d}"


class Battle:
    def __init__(self, manifest, document):
        self.manifest = manifest
        self.end_tick = min(int(document.get("end_tick", MAX_TICKS)), MAX_TICKS)
        self.initial_commands = list(document.get("cmd", ()))
        objects = manifest["objects"]
        self.ids = np.array([item["native"] for item in objects], dtype=np.int64)
        self.data_ids = np.array([item["data_id"] for item in objects], dtype=np.int64)
        self.levels = np.array([item["level"] for item in objects], dtype=np.int64)
        self.max_hp = np.array([item["hp"] for item in objects], dtype=np.float64)
        self.position = np.array([[item["x"], item["y"]] for item in objects], dtype=np.float64)
        self.has_health = np.array([item["hp"] >= 0 for item in objects])
        self.is_wall = np.array([item["kind"] == "wall" for item in objects])
        self.counts = self.has_health & ~self.is_wall
        self.is_hall = np.array([item["name"] == "Town Hall" for item in objects])
        self.dps = np.array([item.get("dps", 0) for item in objects], dtype=np.float64)
        self.range = np.array([item.get("range", 0) for item in objects], dtype=np.float64)
        self.air = np.array([bool(item.get("air")) for item in objects])
        self.ground = np.array([bool(item.get("ground")) for item in objects])
        self.is_tesla = np.array([item["name"] == "Hidden Tesla" for item in objects])
        castles = [index for index, item in enumerate(objects) if item["name"] == "Clan Castle"]
        self.castle = castles[0] if castles else None
        self.reset()

    def reset(self):
        self.tick = 0
        self.hp = np.where(self.has_health, self.max_hp, -1.0)
        self.actors = []            # dicts: id, data, x, y, hp, max, team, flying, target, dps, speed
        self.next_actor = 1
        self.commands = 0
        self.simulation_us = 0
        self.spells = []
        self.pending = sorted(self.initial_commands, key=lambda c: c["c"]["base"]["t"])
        self.projectiles = []       # (tick, rows) samples
        self.beams = []
        self.finished = False
        self.castle_released = False

    # --- Combat model -----------------------------------------------------
    def deploy(self, command):
        body = command.get("c", {})
        data = body.get("d")
        self.commands += 1
        if data is None or "x" not in body:
            return True                                   # abilities and siege releases
        if 26_000_000 <= data < 27_000_000:
            self.spells.append((self.tick, len(self.spells) + 1, data, body["x"], body["y"]))
            return True
        x, y = body["x"] / TILE, body["y"] / TILE
        kind, members = SQUAD_MEMBERS.get(data, (data, 1))
        if 28_000_000 <= kind < 29_000_000:
            stats = HERO_STATS
        else:
            stats = UNIT_STATS.get(kind, DEFAULT_UNIT)
        flying = kind in (4_000_005, 4_000_076, 4_000_063, 4_000_010, 28_000_006, 28_000_007, 4_000_188)
        for member in range(members):
            self.actors.append(dict(id=self.next_actor, data=kind, x=x + 0.3 * member, y=y, hp=float(stats[0]),
                                    max=float(stats[0]), team=0, flying=flying, target=-1,
                                    dps=stats[1], speed=stats[2]))
            self.next_actor += 1
        return True

    def advance(self, target):
        """Advance in coarse sub-steps of at most 32 ticks with a vectorized model."""
        started = time.perf_counter_ns()
        while self.tick < target and not self.finished:
            while self.pending and self.pending[0]["c"]["base"]["t"] <= self.tick:
                self.deploy(self.pending.pop(0))
            step = min(32, target - self.tick)
            if self.pending:
                step = min(step, max(1, self.pending[0]["c"]["base"]["t"] - self.tick))
            self._combat(step * TICK_SECONDS)
            self.tick += step
            self._sample()
            spin(step * float(os.environ.get("SYNTHETIC_TICK_US", "0")))
            if self.tick >= self.end_tick or self.destruction() >= 100:
                self.finished = True
        self.simulation_us += (time.perf_counter_ns() - started) // 1000

    def _release_castle(self, alive):
        """Three defending units leave the Clan Castle once an attacker comes within 6 tiles."""
        if self.castle_released or self.castle is None:
            return
        cx, cy = self.position[self.castle]
        if any(a["team"] == 0 and math.hypot(a["x"] - cx, a["y"] - cy) <= 6 for a in alive):
            self.castle_released = True
            for member in range(3):
                self.actors.append(dict(id=self.next_actor, data=4_000_001, x=cx + member * 0.4, y=cy + 1,
                                        hp=60_000.0, max=60_000.0, team=1, flying=False, target=-1,
                                        dps=300, speed=2.0))
                self.next_actor += 1

    def _defenders(self, alive, seconds):
        attackers = [a for a in alive if a["team"] == 0 and a["hp"] > 0]
        for defender in alive:
            if defender["team"] != 1 or not attackers:
                continue
            target = min(attackers, key=lambda a: (math.hypot(a["x"] - defender["x"], a["y"] - defender["y"]), a["id"]))
            gap = math.hypot(target["x"] - defender["x"], target["y"] - defender["y"])
            defender["target"] = target["id"]
            if gap > 3:
                move = min(gap - 2.9, defender["speed"] * seconds)
                defender["x"] += (target["x"] - defender["x"]) / gap * move
                defender["y"] += (target["y"] - defender["y"]) / gap * move
            else:
                target["hp"] = max(0.0, target["hp"] - defender["dps"] * 100 * seconds)

    def _combat(self, seconds):
        alive = [a for a in self.actors if a["hp"] > 0]
        self._release_castle(alive)
        alive = [a for a in self.actors if a["hp"] > 0]
        self._defenders(alive, seconds)
        standing = self.counts & (self.hp > 0)
        if alive and standing.any():
            targets = np.flatnonzero(standing)
            points = self.position[targets]
            for actor in alive:
                if actor["team"] != 0:
                    continue
                distance = np.hypot(points[:, 0] - actor["x"], points[:, 1] - actor["y"])
                nearest = int(distance.argmin())
                index = targets[nearest]
                actor["target"] = int(self.ids[index])
                gap = distance[nearest]
                if gap > 1.0:
                    move = min(gap - 0.9, actor["speed"] * seconds)
                    actor["x"] += (points[nearest, 0] - actor["x"]) / gap * move
                    actor["y"] += (points[nearest, 1] - actor["y"]) / gap * move
                else:
                    self.hp[index] = max(0.0, self.hp[index] - actor["dps"] * 100 * seconds)
        defenses = np.flatnonzero((self.dps > 0) & (self.hp > 0))
        shots, beams = [], []
        for index in defenses:
            best, best_gap = None, None
            for actor in alive:
                if actor["team"] != 0 or actor["hp"] <= 0 or not (self.air[index] if actor["flying"] else self.ground[index]):
                    continue
                gap = math.hypot(actor["x"] - self.position[index, 0], actor["y"] - self.position[index, 1])
                if gap <= self.range[index] and (best_gap is None or gap < best_gap):
                    best, best_gap = actor, gap
            if best is not None:
                best["hp"] = max(0.0, best["hp"] - self.dps[index] * 100 * seconds)
                x, y = int(self.position[index, 0] * TILE), int(self.position[index, 1] * TILE)
                shots.append([90_000_000 + int(index), 90_000_000, x, y])
                if self.is_tesla[index]:
                    beams.append([int(self.ids[index]), best["id"], int(best["x"] * TILE), int(best["y"] * TILE),
                                  x - TILE, y - TILE, TESLA_DATA])
        self._shots, self._beams = shots, beams

    def _sample(self):
        self.projectiles.append((self.tick, getattr(self, "_shots", [])))
        self.beams.append((self.tick, getattr(self, "_beams", [])))
        del self.projectiles[:-PROJECTILE_FRAMES], self.beams[:-PROJECTILE_FRAMES]

    def destruction(self):
        total = int(self.counts.sum())
        return 0 if not total else int(100 * int((self.counts & (self.hp == 0)).sum()) / total)

    def stars(self):
        destruction = self.destruction()
        hall = bool((self.is_hall & (self.hp == 0)).any())
        return int(destruction >= 50) + int(hall) + int(destruction == 100)

    # --- Output -------------------------------------------------------------
    def result(self):
        return ('{"status":0,"endTick":%d,"finalTick":%d,"commandCount":%d,"stars":%d,"destruction":%d,'
                '"contextFinished":%s,"scoreFinalized":%s,"pendingCommands":%d,"preparationMicroseconds":0,'
                '"loadMicroseconds":0,"simulationMicroseconds":%d'
                % (self.end_tick, self.tick, self.commands, self.stars(), self.destruction(),
                   "true" if self.finished else "false", "true" if self.finished else "false",
                   len(self.pending), self.simulation_us))

    def frame(self):
        rows = ",".join('{"id":%d,"dataId":%d,"levelIndex":%d,"hp":%s,"maxHp":%s}'
                        % (i, d, level - 1, health_text(hp * 100 if hp >= 0 else -1),
                           health_text(m * 100 if hp >= 0 else -1))
                        for i, d, level, hp, m in zip(self.ids.tolist(), self.data_ids.tolist(),
                                                      self.levels.tolist(), self.hp.tolist(), self.max_hp.tolist()))
        return '{"tick":%d,"buildings":[%s]}' % (self.tick, rows)

    def actor_frame(self, health):
        rows = []
        for a in self.actors:
            if a["hp"] <= 0:
                continue
            row = [a["id"], a["data"], int(a["x"] * TILE), int(a["y"] * TILE)]
            if health:
                row += [int(a["hp"]), int(a["max"])]
            rows.append(row)
        return [self.tick, rows]

    def visual_frame(self):
        return [self.tick, [[a["id"], a["team"], 1, -1, -1, a["target"], int(a["flying"])]
                            for a in self.actors if a["hp"] > 0]]


class Worker:
    def __init__(self, manifests):
        self.manifests = Path(manifests)
        self.battle = None
        self.out = sys.stdout.buffer
        self.input = sys.stdin.buffer

    def send(self, text):
        self.out.write(text.encode() + b"\n")
        self.out.flush()

    def load(self, document_bytes):
        document = json.loads(document_bytes)
        path = self.manifests / f"{manifest_key(document)}.json"
        if not path.is_file():
            return None
        return Battle(json.loads(path.read_text()), document)

    def state(self):
        b = self.battle
        self.send(b.result() + ',"frame":' + b.frame() + "}")

    def live(self, target, fields, commands):
        b = self.battle
        applied = []
        for command in commands:
            command = dict(command)
            command.setdefault("c", {}).setdefault("base", {})["t"] = b.tick
            applied.append(b.deploy(command))
        b.advance(min(target, b.end_tick))
        parts = [b.result(), ',"commandApplied":[' + ",".join("true" if a else "false" for a in applied) + "]"]
        if fields & LIVE_BUILDINGS:
            parts.append(',"frame":' + b.frame())
        if fields & LIVE_ACTORS:
            parts.append(',"actorFrame":' + json.dumps(b.actor_frame(fields & LIVE_HEALTH), separators=(",", ":")))
            if fields & LIVE_VISUALS:
                parts.append(',"actorExits":[]')
                parts.append(',"actorVisualFrame":' + json.dumps(b.visual_frame(), separators=(",", ":")))
        if fields & LIVE_PROJECTILES:
            parts.append(',"projectileFrames":' + json.dumps([[t, rows] for t, rows in b.projectiles],
                                                            separators=(",", ":")))
            parts.append(',"projectilesOmitted":0,"beamFrames":'
                         + json.dumps([[t, rows] for t, rows in b.beams], separators=(",", ":")))
        if fields & LIVE_SPELLS:
            zones = [[i, d, x, y, 3 * TILE, 1] for t, i, d, x, y in b.spells if b.tick - t < 600]
            parts.append(',"spellFrames":' + json.dumps([[b.tick, zones]], separators=(",", ":")))
        self.send("".join(parts) + "}")

    def run(self, document_bytes, ticks):
        battle = self.load(document_bytes)
        if battle is None:
            self.send('{"status":404}')
            return
        frames = []
        for tick in ticks:
            battle.advance(tick)
            frames.append(battle.frame())
        battle.advance(battle.end_tick)
        self.send(battle.result() + ',"frames":[' + ",".join(frames) + "]}")

    def info(self):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        cpu_ns = int((usage.ru_utime + usage.ru_stime) * 1e9)
        rss = -1
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
        except OSError:
            pass
        self.send('{"status":0,"pid":%d,"rssKiB":%d,"peakRssKiB":%d,"cpuNs":%d}'
                  % (os.getpid(), rss, usage.ru_maxrss, cpu_ns))

    def serve(self):
        self.send('{"status":0,"version":1,"viewVersion":1,"actorsVersion":1,"actorVisualsVersion":1,'
                  '"visualSamples":1536,"liveVersion":1,"projectilesVersion":1,"spellsVersion":1,'
                  '"defensesVersion":1,"recallVersion":1,"syntheticVersion":1,"pid":%d}' % os.getpid())
        while True:
            line = self.input.readline()
            if not line:
                return
            words = line.decode("ascii").split()
            if not words or words[0] == "QUIT":
                return
            operation, arguments = words[0], [int(word) for word in words[1:]]
            if operation == "LOAD":
                document = self.input.read(arguments[0])
                self.battle = self.load(document)
                if self.battle is None:
                    self.send('{"status":404}')
                else:
                    self.state()
            elif operation == "RUN":
                self.run(self.input.read(arguments[0]), arguments[2:2 + arguments[1]])
            elif operation == "LIVE":
                target, fields, length = arguments
                commands = json.loads(self.input.read(length))["cmd"] if length else []
                if self.battle is None:
                    self.send('{"status":400}')
                else:
                    self.live(target, fields, commands)
            elif operation == "STATE":
                self.state()
            elif operation == "RESET":
                self.battle.reset()
                self.state()
            elif operation == "CLOSE":
                self.battle = None
                self.send('{"status":0}')
            elif operation == "INFO":
                self.info()
            else:
                self.send('{"status":400}')


if __name__ == "__main__":
    Worker(sys.argv[1]).serve()
