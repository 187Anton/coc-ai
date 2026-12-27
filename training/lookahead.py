"""Receding-horizon search over Multi3 macro parameters, with a single engine worker.

Only the estimated world is searched. The committed script is scored separately
on the complete village. No branch is a native snapshot or uses full-world labels.
"""
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite
from time import perf_counter

from lalo_env import ABILITY_NAME
from multi_data import GROUPS

BASES = ("Base07", "Base10")
TRAINING_BASES = tuple(f"Base{number:02}" for number in GROUPS["training"])
VALIDATION_BASES = tuple(f"Base{number:02}" for number in GROUPS["validation"])


def public_layout(layout, profiles, tables):
    """Rebuild the editor document *before* deriving IDs, seeds or replay data."""
    board, = layout["boards"]
    visible, positions = [], {}
    for item in board["items"]:
        key = item["key"]
        if tables[key][0] not in ("buildings", "hero_flags") or key == "Hidden Tesla":
            continue
        visible.append({k: item[k] for k in ("key", "x", "y", "level")})
        coord = f"{item['x']},{item['y']}"
        if key != "Clan Castle" and coord in profiles["positions"]:
            positions[coord] = deepcopy(profiles["positions"][coord])
    return ({**{k: layout[k] for k in ("format", "version", "kind")},
             "boards": [{"id": "home", "items": visible}]},
            {"format": "defense_spec", "positions": positions})


def public_setup(engine, name, *, castle_hypothesis=None, validation=False, training=False):
    """Optimistic hypothesis: no traps/Teslas. Castle defaults unless a synthetic
    roster is supplied. Never copy the actual hidden roster from the layout.
    """
    if training and validation:
        raise ValueError("Training and validation are separate")
    allowed = TRAINING_BASES if training else (VALIDATION_BASES if validation else BASES)
    if name not in allowed:
        raise ValueError(f"Only {allowed} allowed")
    from check_env import DATA, load_base, apply_levels, load
    from village_editor import catalogue

    layout, profiles = load_base(DATA / "bases" / (name + ".json"))
    layout, profiles = public_layout(layout, profiles, catalogue()[1])
    if castle_hypothesis is not None:
        profiles["castle"] = deepcopy(castle_hypothesis)
    army = apply_levels(load("armies/lalo_army.json"), load("armies/anton_levels.json"),
                        engine.library.catalogue())
    setup = engine.prepare(layout, army, th=19, mode="max", modifier="legend_three",
                           defense_profiles=profiles)
    setup["public_hypothesis"] = name
    return setup


def variants(params, tick, start, openings):
    """A small phase-specific portfolio, always including the current strategy."""
    yield params
    if tick == 0:
        for i in range(1, openings):
            yield dict(params, opening=(params["opening"] + i) % openings)
    elif start is None:
        for i in range(5):
            yield dict(params, delay=8, entry=i)
            yield dict(params, delay=17, entry=i)
    elif tick * .016 - start < 6:
        for burst, spacing in [(4, 1.5), (7, 3.), (6, 2.), (5, 1.5)]:
            yield dict(params, burst=burst, spacing=spacing)
    else:
        for tome, roots, gap in [(8, 24, 5), (17, 10, 8), (14, 17, 6), (11, 32, 5)]:
            yield dict(params, tome=tome, roots=roots, freeze_gap=gap)


def score(state, report, rejected):
    """Experimental shaping in destruction points. No learned value function."""
    value = state.destruction + 50 * state.stars - 2 * rejected
    if report.balloons and not state.finished:
        value += 2 * (report.warden_coverage or 0) - 3 * report.split_risk
    return value


def active_variants(params, checkpoint, previous, openings, cards, decision):
    """Version 2: vary only parameters with a plausible remaining effect.

    Keep the incumbent first, rotate the other candidates to avoid selecting the
    same two alternatives at each decision, and exclude already consumed cards.
    A remaining card is necessary, not sufficient, for a different action trace.
    """
    yield params
    if checkpoint is None:
        for i in range(1, openings):
            yield dict(params, opening=(params["opening"] + i) % openings)
        return
    by_name = {card["name"]: card for card in cards}

    def available(name):
        card = by_name.get(name)
        if card is None:
            return False
        count = checkpoint.army.count(card["kind"], card["source"])
        return count is None or count > 0

    options = []
    if previous.start is None:
        for delay in (8, 12, 17, 22, 27):
            if delay > checkpoint.seconds:
                options.append(dict(params, delay=delay))
        for entry in range(5):
            options.append(dict(params, entry=entry))
    else:
        age = checkpoint.seconds - previous.start
        if available("Balloon Squad"):
            if age < 6:
                for burst, spacing in ((4, 1.5), (7, 3.), (6, 2.), (5, 1.5)):
                    options.append(dict(params, burst=burst, spacing=spacing))
            for interval in (1.5, 2., 2.5, 3.):
                options.append(dict(params, interval=interval))
        if available("Freeze"):
            for gap in (5, 6, 8, 11):
                options.append(dict(params, freeze_gap=gap))
        # Candidate thresholds must differ in the future, not be long expired.
        for name, key, thresholds in ((ABILITY_NAME.format("Grand Warden"), "tome", (8, 11, 14, 17, 22)),
                                      ("Overgrowth", "roots", (10, 17, 24, 32))):
            if available(name):
                for value in (max(0, age-1), *thresholds, age+6):
                    if value >= age or params[key] > age:
                        options.append(dict(params, **{key: value}))
    distinct = []
    for candidate in options:
        if candidate != params and candidate not in distinct:
            distinct.append(candidate)
    if distinct:
        offset = (decision * 2) % len(distinct)
        yield from distinct[offset:] + distinct[:offset]


def score_v2(state, report, rejected):
    """Experimental objective: prioritize stars and visible Town Hall progress.

    No hidden information and no assumption that a partially damaged target
    guarantees a later star. This shaping may favor early progress too strongly.
    """
    value = 250 * state.stars + state.destruction - 2 * rejected
    if not state.finished:
        hall = next((b for b in state.buildings if b.name == "Town Hall"), None)
        if hall is not None and hall.hp_fraction is not None and hall.hp_fraction > 0:
            value += 35 * (1 - hall.hp_fraction)
        if report.balloons:
            value += 4 * (report.warden_coverage or 0) - 5 * report.split_risk
    return value


def _copy_controller(controller):
    # Only Python policy memory, never clone a worker, native state or layout.
    shared = (controller.env, controller.layout, controller.base)
    return deepcopy(controller, {id(x): x for x in shared})


def _rollout(env, layout, prefix, previous, expected, params, horizon, interval, *, version=1):
    from lalo_tactics import Controller
    from game_state import EngineStateProvider
    from tactical import analyze

    try:
        env.reset(observe=False)
        for action in prefix:
            env.step(action, observe=False)
        provider = EngineStateProvider(env.battle, layout.base.profiles)
        if expected is not None and provider.observe() != expected:
            raise RuntimeError("Observed state diverged while rebuilding prefix")
        if previous is None:
            policy = Controller(env, layout, params)
        else:
            policy = _copy_controller(previous)
            policy.p = params
        begin = env.battle.tick
        end = begin + horizon
        commit = None
        while not env.done and env.battle.tick < end:
            action = policy.choose()
            # Bound comparison-time overshoot to <16 ticks, even on long waits.
            boundary = begin + interval if commit is None else end
            if action[0] == 1 and boundary - env.battle.tick < 64:
                action = (0, 0)
            env.step(action, observe=False)
            if commit is None and (env.done or env.battle.tick >= begin + interval):
                checkpoint = EngineStateProvider(env.battle, layout.base.profiles).observe()
                commit = (list(env.actions), _copy_controller(policy), checkpoint, env.done)
        state = provider.observe()
        report = analyze(state)
        metrics = dict(end_tick=state.tick, stars=state.stars, destruction=state.destruction,
                       split_risk=report.split_risk, warden_coverage=report.warden_coverage,
                       rejected=len(env.rejected), prefix_steps=len(prefix),
                       steps=len(env.actions)-len(prefix), action_digest=sha256(json.dumps(
                           env.actions[len(prefix):], separators=(",", ":")).encode()).hexdigest())
        objective = score_v2 if version == 2 else score
        return objective(state, report, len(env.rejected)), commit, metrics
    finally:
        env.close()


def plan(env, layout, params, *, budget, width, horizon, interval, version=1):
    """Budget counts short rollouts globally, plus one completion of the winner."""
    from engine_live import ticks
    if env.setup.get("public_hypothesis") not in BASES:
        raise ValueError("Planning requires a whitelisted public_setup")
    if (version not in (1, 2) or type(budget) is not int or type(width) is not int or budget < width or width < 2
            or not isfinite(horizon) or not 1 <= interval <= horizon <= 180):
        raise ValueError("Require budget >= width >= 2 and 1 <= interval <= horizon <= 180")
    prefix, policy, checkpoint, done = [], None, None, False
    remaining, log = budget, []
    while remaining >= 2 and not done:
        tick = checkpoint.tick if checkpoint else 0
        start = policy.start if policy else None
        choices = []
        portfolio = (active_variants(params, checkpoint, policy, len(layout.openings), env.cards, len(log))
                     if version == 2 else variants(params, tick, start, len(layout.openings)))
        for candidate in portfolio:
            if candidate not in choices:
                choices.append(candidate)
            if len(choices) >= min(width, remaining):
                break
        if len(choices) < 2:
            break
        results = [_rollout(env, layout, prefix, policy, checkpoint, candidate,
                            ticks(horizon), ticks(interval), version=version) for candidate in choices]
        remaining -= len(results)
        best = max(range(len(results)), key=lambda i: results[i][0])
        params = choices[best]
        prefix, policy, checkpoint, done = results[best][1]
        log.append(dict(tick=tick, selected=best, commit_tick=checkpoint.tick, candidates=[
            dict(params=p, score=value, **metrics) for p, (value, _, metrics) in zip(choices, results)
        ]))
    if not done:
        _, (prefix, policy, _, done), _ = _rollout(env, layout, prefix, policy, checkpoint,
                                              params, ticks(180), ticks(180), version=version)
        if not done:
            raise RuntimeError("Unexpected battle duration")
    return prefix, dict(version=version, rollouts=budget-remaining, decisions=log, entry=policy.entry if policy else None)


def evaluate(env, actions, recorder=None):
    """Blind transfer. Unavailable placements become equal-duration waits.

    Preserve the original timing of all later commands; do not replan on hidden truth.
    """
    moves, skipped = [], []
    try:
        env.reset()
        if recorder:
            recorder(env, None)
        commands = iter(actions)
        while not env.done:
            card, cell = map(int, next(commands, (1, 0)))
            unavailable = not env.card_mask()[card] or not env.cell_mask(card)[cell]
            if unavailable:
                if env.cards[card]["kind"] == "wait":
                    raise RuntimeError("Invalid wait in planned script")
                skipped.append([env.battle.tick, card, cell])
                card, cell = 0, 0
            if env.cards[card]["kind"] != "wait":
                moves.append([env.battle.tick, env.cards[card]["name"], cell % 50, cell // 50])
            _, reward, _, info = env.step((card, cell), skipped_placement=unavailable, observe=False)
            if recorder:
                recorder(env, reward)
        return dict(info, actions=list(env.actions), moves=moves, rejected=list(env.rejected), skipped=skipped)
    finally:
        env.close()


def fight(engine, name, params, *, budget=12, width=3, horizon=10, interval=6, seed=41, recorder=None):
    """Seed identifies the externally sampled Multi3 parameters, not native RNG."""
    setup = public_setup(engine, name)
    from check_env import LaloEnv, prepare
    from lalo_tactics import Layout

    env = LaloEnv(engine, setup)
    layout = Layout(env)
    begin = perf_counter()
    actions, search = plan(env, layout, params, budget=budget, width=width,
                           horizon=horizon, interval=interval)
    search.update(seconds=perf_counter() - begin, budget=budget, width=width,
                  horizon=horizon, interval=interval)
    full, _ = prepare(engine, "bases/" + name + ".json")
    result = evaluate(LaloEnv(engine, full), actions, recorder)
    return dict(result, params=params, seed=seed, entry=search["entry"], search=search)
