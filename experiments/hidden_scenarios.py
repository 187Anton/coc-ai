"""Synthetic hidden-state uncertainty for the existing simulator.

Only aggregate count/level and coarse geometry distributions from other training
bases are retained. The evaluated bases' hidden items and settings are never
used to generate scenario placements. No game rules are implemented here; the
existing engine validates and simulates each hypothetical input.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from math import dist
import random
from statistics import median

import _paths  # noqa: F401  (adds training/ and attack/ to the import path)
import lookahead
from check_env import DATA, load_base
from village_editor import HOME_SIZE, catalogue

# Explicit independent training subset. Both experimental bases and all
# validation/test bases are excluded.
PRIOR_BASES = tuple(f"Base{i:02}" for i in range(4, 17) if i not in (7, 10))


def hidden(key, tables):
    return tables[key][0] == "traps" or key == "Hidden Tesla"


def cells(item, palette):
    spec = palette[item["key"]]
    return {(item["x"]+dx, item["y"]+dy)
            for dx in range(spec["w"]) for dy in range(spec["h"])}


def center(item, palette):
    spec = palette[item["key"]]
    return item["x"] + spec["w"]/2, item["y"] + spec["h"]/2


def geometry(items, palette):
    buildings = [center(i, palette) for i in items if palette[i["key"]]["group"] != "wall"]
    if not buildings:
        raise ValueError("No visible buildings")
    origin = tuple(sum(p[k] for p in buildings)/len(buildings) for k in (0, 1))
    radius = max(1., max(dist(p, origin) for p in buildings))
    defenses = [center(i, palette) for i in items
                if palette[i["key"]]["group"] in ("defense", "hall")]
    if not defenses:
        raise ValueError("No visible defenses")
    return origin, radius, defenses


def spatial_bin(point, geom):
    origin, radius, defenses = geom
    # Relative radial quartiles, nearest visible defense in 2-tile bins.
    return (min(5, int(4*dist(point, origin)/radius)),
            min(5, int(min(dist(point, p) for p in defenses)/2)))


def build_prior():
    data, tables = catalogue()
    palette = data["modes"]["home"]
    counts, levels, bins = defaultdict(list), defaultdict(list), defaultdict(Counter)
    for name in PRIOR_BASES:
        layout, _ = load_base(DATA / "bases" / (name+".json"))
        items = layout["boards"][0]["items"]
        visible = [i for i in items if not hidden(i["key"], tables)]
        geom = geometry(visible, palette)
        private = [i for i in items if hidden(i["key"], tables)]
        count = Counter(i["key"] for i in private)
        counts[name] = count
        for item in private:
            key = item["key"]
            levels[key].append(item["level"])
            bins[key][spatial_bin(center(item, palette), geom)] += 1
    # No per-base coordinates or hidden modes leave this function.
    return {key: dict(count=round(median([counts[name][key] for name in PRIOR_BASES])),
                      level=round(median(levels[key])), bins=dict(bins[key]))
            for key in sorted(levels)}


def sample_layout(visible_layout, prior, *, seed):
    data, tables = catalogue()
    palette = data["modes"]["home"]
    layout = deepcopy(visible_layout)
    items = layout["boards"][0]["items"]
    if any(hidden(item["key"], tables) for item in items):
        raise ValueError("Expected strictly public layout")
    geom = geometry(items, palette)
    occupied = set().union(*(cells(i, palette) for i in items))
    rng = random.Random(seed)
    cache = {}
    # Fit large footprints first. Engine's existing converter validates legality.
    keys = sorted(prior, key=lambda k: (-palette[k]["w"]*palette[k]["h"], k))
    for key in keys:
        stats, spec = prior[key], palette[key]
        if not hidden(key, tables):
            raise ValueError("Prior contains non-hidden item")
        width, height = spec["w"], spec["h"]
        size = width, height
        if size not in cache:
            candidates = []
            for y in range(HOME_SIZE-height+1):
                for x in range(HOME_SIZE-width+1):
                    footprint = {(x+dx, y+dy) for dx in range(width) for dy in range(height)}
                    if footprint.isdisjoint(occupied):
                        candidates.append((x, y, footprint, spatial_bin((x+width/2, y+height/2), geom)))
            cache[size] = candidates
        # Smooth empty bins, and normalize by legal candidate density so that
        # a large bin does not dominate purely by having more empty tiles.
        for _ in range(stats["count"]):
            legal = [c for c in cache[size] if c[2].isdisjoint(occupied)]
            if not legal:
                raise ValueError(f"No valid hypothetical placement for {key}")
            density = Counter(c[3] for c in legal)
            weights = [(stats["bins"].get(c[3], 0)+0.5)/density[c[3]] for c in legal]
            x, y, footprint, _ = rng.choices(legal, weights=weights, k=1)[0]
            items.append(dict(key=key, x=x, y=y, level=stats["level"]))
            occupied.update(footprint)
    return layout


def setup(engine, name, reference, prior, *, seed):
    if name not in lookahead.BASES:
        raise ValueError("Only existing experimental bases are supported")
    raw, profiles = load_base(DATA / "bases" / (name+".json"))
    _, tables = catalogue()
    visible, profiles = lookahead.public_layout(raw, profiles, tables)
    hypothesis = sample_layout(visible, prior, seed=seed)
    # Copy the reference attack army and visible defense RNG seed, not private
    # settings. Appending hypotheses leaves all visible placement indices stable.
    result = engine.prepare(hypothesis, deepcopy(reference["army"]), th=19, mode="max",
                            modifier="legend_three", defense_profiles=profiles,
                            defense_seed=reference["scene"]["defenseSeed"])
    result["synthetic_hidden"] = seed
    ref_objects = reference["scene"]["objects"]
    visible_objects = [o for o in result["scene"]["objects"]
                       if o["kind"] != "trap" and o["name"] != "Hidden Tesla"]
    if visible_objects != ref_objects:
        raise ValueError("Visible objects or settings changed in synthetic hypothesis")
    if result["document"]["defender"]["alliance_units"] != reference["document"]["defender"]["alliance_units"]:
        raise ValueError("Default Castle roster changed")
    return result
