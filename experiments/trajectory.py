"""Private simulator labels. Never use as planner observations."""
import gzip
import hashlib
import json
from pathlib import Path


def encoded(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()+b"\n"


def delta(old, new):
    # A missing actor may simply have disappeared. Do not label it as killed.
    return {k:new.get(k) for k in old.keys() | new.keys() if old.get(k) != new.get(k)}


class Recorder:
    """One writer per evaluation, within a fresh run directory."""
    def __init__(self, path, metadata):
        self.path, self.metadata = Path(path), metadata
        self.buildings, self.actors = {}, {}
        self.total = 0.
        self.tick = None

    def __enter__(self):
        self.file = gzip.open(self.path, "xb", compresslevel=3)
        return self

    def __exit__(self, *exc):
        self.file.close()

    def __call__(self, env, reward):
        battle = env.battle
        raw = battle.state
        if reward is None:
            if self.tick is not None:
                raise ValueError("one battle per record")
            battle.capture_spells = True
            data = encoded(dict(document=env.setup["document"], army=env.setup["army"],
                                objects=env.setup["scene"]["objects"], cards=env.cards,
                                defense_seed=env.setup["scene"].get("defenseSeed")))
            key = hashlib.sha256(data).hexdigest()
            target = self.path.parent / (key+".setup.gz")
            if not target.exists():
                with gzip.open(target, "xb", compresslevel=3) as setup:
                    setup.write(data)
            document = env.setup["document"]
            level = document.get("level", {})
            # Preserve the actual replay fields without assuming which controls every native RNG.
            replay_seeds = {k: level[k] for k in ("v2rseed", "tgseed") if k in level}
            if "respawnSeed" in level.get("respawnVars", {}):
                replay_seeds["respawnSeed"] = level["respawnVars"]["respawnSeed"]
            self.file.write(encoded(dict(schema=1, privileged=True, setup=key, metadata=self.metadata,
                                         native_seed=document.get("seed"), replay_seeds=replay_seeds)))
        buildings = raw["buildings"]
        actors = {u["id"]:u for u in raw["actors"]}
        changes = delta(self.buildings, buildings)
        destroyed = [k for k,v in changes.items() if v and v[1]==0 and
                     k in self.buildings and self.buildings[k][1]>0]
        self.total += reward or 0
        row = dict(tick=battle.tick, before=self.tick, reward=reward, stars=raw["stars"],
                   destruction=raw["destruction"], buildings=changes, destroyed=destroyed,
                   actors=delta(self.actors, actors), rejected=raw.get("rejected", []))
        if reward is not None:
            row["action"] = list(map(int, env.actions[-1]))
            if env.cards[row["action"][0]]["kind"] != "wait":
                row["command"] = battle.document["cmd"][-1]
        if raw.get("spell_zones") != getattr(self, "zones", None):
            self.zones = row["zones"] = raw.get("spell_zones")
        self.file.write(encoded(row))
        self.actors, self.buildings, self.tick = actors, buildings, battle.tick
        if env.done:
            self.file.write(encoded(dict(result={k:row[k] for k in ("tick","stars","destruction")},
                                         total_reward=self.total)))


def frames(path):
    """Stream reconstructed private frames. Exhaust to verify footer and gzip CRC."""
    with gzip.open(path, "rt") as file:
        header = json.loads(next(file))
        if header["schema"] != 1 or header["privileged"] is not True:
            raise ValueError("unknown trajectory")
        state = {"actors":{}, "buildings":{}, "zones":None}
        tick = None
        for line in file:
            row = json.loads(line)
            if "result" in row:
                if row["result"]["tick"] != tick or file.read(1):
                    raise ValueError("bad footer")
                return
            if row["before"] != tick:
                raise ValueError("broken tick chain")
            tick = row["tick"]
            for field in ("actors","buildings"):
                for k,v in row.pop(field).items():
                    if v is None:
                        state[field].pop(int(k))
                    else:
                        state[field][int(k)] = v
            state["zones"] = row.pop("zones", state["zones"])
            yield dict(row, actors=state["actors"].copy(), buildings=state["buildings"].copy(),
                       zones=state["zones"])
        raise ValueError("incomplete trajectory")
