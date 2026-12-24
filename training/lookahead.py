"""Receding-horizon search over Multi3 macro parameters, with a single engine worker.

Only the estimated world is searched. The committed script is scored separately
on the complete village. No branch is a native snapshot or uses full-world labels.
"""
from copy import deepcopy
from math import isfinite
from time import perf_counter

BASES = ("Base07", "Base10")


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


def public_setup(engine, name):
    """Optimistic hypothesis: no traps/Teslas. Castle uses engine defaults."""
    if name not in BASES:
        raise ValueError(f"Only {BASES} allowed")
    from check_env import DATA, load_base, apply_levels, load
    from village_editor import catalogue

    layout, profiles = load_base(DATA / "bases" / (name + ".json"))
    layout, profiles = public_layout(layout, profiles, catalogue()[1])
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


def _copy_controller(controller):
    # Only Python policy memory, never clone a worker, native state or layout.
    shared = (controller.env, controller.layout, controller.base)
    return deepcopy(controller, {id(x): x for x in shared})


def _rollout(env, layout, prefix, previous, expected, params, horizon, interval):
    from lalo_tactics import Controller
    from game_state import EngineStateProvider
    from tactical import analyze

    try:
        env.reset()
        for action in prefix:
            env.step(action)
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
            env.step(action)
            if commit is None and (env.done or env.battle.tick >= begin + interval):
                checkpoint = EngineStateProvider(env.battle, layout.base.profiles).observe()
                commit = (list(env.actions), _copy_controller(policy), checkpoint, env.done)
        state = provider.observe()
        report = analyze(state)
        metrics = dict(end_tick=state.tick, stars=state.stars, destruction=state.destruction,
                       split_risk=report.split_risk, warden_coverage=report.warden_coverage,
                       rejected=len(env.rejected), prefix_steps=len(prefix),
                       steps=len(env.actions)-len(prefix))
        return score(state, report, len(env.rejected)), commit, metrics
    finally:
        env.close()


def plan(env, layout, params, *, budget, width, horizon, interval):
    """Budget counts short rollouts globally, plus one completion of the winner."""
    from engine_live import ticks
    if env.setup.get("public_hypothesis") not in BASES:
        raise ValueError("Planning requires a whitelisted public_setup")
    if (type(budget) is not int or type(width) is not int or budget < width or width < 2
            or not isfinite(horizon) or not 1 <= interval <= horizon <= 180):
        raise ValueError("Require budget >= width >= 2 and 1 <= interval <= horizon <= 180")
    prefix, policy, checkpoint, done = [], None, None, False
    remaining, log = budget, []
    while remaining >= 2 and not done:
        tick = checkpoint.tick if checkpoint else 0
        start = policy.start if policy else None
        choices = []
        for candidate in variants(params, tick, start, len(layout.openings)):
            if candidate not in choices:
                choices.append(candidate)
            if len(choices) >= min(width, remaining):
                break
        if len(choices) < 2:
            break
        results = [_rollout(env, layout, prefix, policy, checkpoint, candidate,
                            ticks(horizon), ticks(interval)) for candidate in choices]
        remaining -= len(results)
        best = max(range(len(results)), key=lambda i: results[i][0])
        params = choices[best]
        prefix, policy, checkpoint, done = results[best][1]
        log.append(dict(tick=tick, selected=best, commit_tick=checkpoint.tick, candidates=[
            dict(params=p, score=value, **metrics) for p, (value, _, metrics) in zip(choices, results)
        ]))
    if not done:
        _, (prefix, policy, _, done), _ = _rollout(env, layout, prefix, policy, checkpoint,
                                              params, ticks(180), ticks(180))
        if not done:
            raise RuntimeError("Unexpected battle duration")
    return prefix, dict(rollouts=budget-remaining, decisions=log, entry=policy.entry if policy else None)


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
            _, reward, _, info = env.step((card, cell), skipped_placement=unavailable)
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
