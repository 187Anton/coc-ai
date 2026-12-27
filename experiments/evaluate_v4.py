"""Read-only V4 archive analysis and isolated, frozen strategic pool diagnostics.

The standard-library archive path does not import the training implementation.
Native diagnostics require an exact historical checkout and matching engine.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import csv
import hashlib
from html import escape
from itertools import combinations
import json
import math
from pathlib import Path
import platform
import random
import re
import sqlite3
from statistics import mean, median, pstdev
import subprocess
import sys
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
TRAIN = tuple(f"Base{i:02}" for i in range(4, 17))
VALIDATION = tuple(f"Base{i:02}" for i in range(17, 20))
TEST = ("Base20", "Base21")
SEEDS = (731001, 731019, 731037, 731053, 731071, 731089, 731107, 731129, 731147, 731161)
MODES = (
    "strategy_standalone", "strategy_random_standalone", "strategy_search",
    "strategy_search_control", "strategy_mixed_control", "standalone",
    "imitation_only", "public_budgeted", "offline_oracle",
)
COMPARISONS = (
    ("strategy_standalone", "strategy_random_standalone"),
    ("strategy_search", "strategy_search_control"),
    ("strategy_search", "strategy_mixed_control"),
    ("standalone", "imitation_only"),
)


def unpack(blob):
    return json.loads(zlib.decompress(blob))


@contextmanager
def archive(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


def tables(db):
    return {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def config_for(db):
    return {k: unpack(v) for k, v in db.execute("SELECT key,value FROM meta")}


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def selection_rank(row):
    """Match the historical strategic selector, including invalidity and final tick."""
    if not row.get("valid"):
        return (-1, 0, 0)
    return row.get("stars", 0), row.get("destruction", 0), -row.get("tick", 11250)


def score(row):
    """Match reported metrics: invalid attacks are zero, never dropped."""
    if row.get("valid") is False:
        return (0, 0)
    if "score" in row:
        return tuple(row["score"][:2])
    if "stars" in row and "destruction" in row:
        return row["stars"], row["destruction"]
    return None


def avg(xs):
    return mean(xs) if xs else None


def summarize(rows):
    scores = [s for row in rows if (s := score(row)) is not None]
    valid = [row.get("valid") for row in rows]
    return dict(games=len(scores), mean_stars=avg([s[0] for s in scores]),
                mean_damage=avg([s[1] for s in scores]),
                triples=sum(s[0] == 3 for s in scores),
                triple_rate=sum(s[0] == 3 for s in scores) / len(scores) if scores else None,
                valid=valid.count(True), invalid=valid.count(False),
                validity_unknown=valid.count(None))


def difference(left, right):
    pairs = [(score(a), score(b)) for a, b in zip(left, right)]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    return dict(pairs=len(pairs), wins=sum(a > b for a, b in pairs),
                losses=sum(a < b for a, b in pairs), ties=sum(a == b for a, b in pairs),
                stars_delta=avg([a[0] - b[0] for a, b in pairs]),
                destruction_delta=avg([a[1] - b[1] for a, b in pairs]))


def aggregate_difference(pairs):
    """Both rows are aggregate statistics for the same base/budget, not individual games."""
    pairs = [(a, b) for a, b in pairs if a.get("mean_stars") is not None
             and b.get("mean_stars") is not None and a.get("games") == b.get("games")]
    return difference(
        [dict(score=[a["mean_stars"], a["mean_damage"]]) for a, _ in pairs],
        [dict(score=[b["mean_stars"], b["mean_damage"]]) for _, b in pairs])


def timed_commands(actions, cards):
    """Equivalent non-wait intent; not proof of native command acceptance."""
    tick, result = 0, []
    for card, cell in actions:
        c = cards[card]
        if c["kind"] == "wait":
            tick += c["source"]
        else:
            result.append((tick, card, 0 if c["kind"] == "hero_ability" else cell))
            tick += 6
    return result


def strategy_family(candidate):
    return candidate.get("operator", "unknown"), candidate.get("params", {}).get("style", "unknown")


def population(rows, cards_by_setup=None):
    grouped = defaultdict(list)
    for ident, base, setup, candidate, row in rows:
        kind = candidate.get("kind", "unknown")
        grouped[(base, kind)].append((ident, setup, candidate, row))
    result = []
    for (base, kind), group in sorted(grouped.items()):
        entries = [v for *_, v in group]
        exact, effective = set(), set()
        effective_rows = 0
        for _, setup, _, row in group:
            actions = row.get("actions")
            if row.get("valid") and actions:
                exact.add((setup, digest(actions)))
                if row.get("commands"):
                    effective.add((setup, digest(row["commands"])))
                    effective_rows += 1
                elif cards_by_setup and setup in cards_by_setup:
                    effective.add((setup, digest(timed_commands(actions, cards_by_setup[setup]))))
                    effective_rows += 1
        result.append(dict(base=base, kind=kind, **summarize(entries), distinct_candidates=len(group),
                           distinct_action_lists=len(exact), effective_rows_with_commands=effective_rows,
                           distinct_timed_sequences=len(effective) if effective_rows else None,
                           failure_flags=dict(Counter(flag for r in entries if r.get("valid") and r.get("stars", 0) < 3
                                                       for flag in r.get("diagnostic", {}).get("flags", [])))))
    return result


def analyze_rounds(rounds, evals):
    curves, per_base, training, comparisons = [], [], [], []
    selected = defaultdict(list)
    for report in sorted(rounds, key=lambda x: x["cycle"]):
        cycle = report["cycle"]
        for mode, metrics in report.get("metrics", {}).items():
            rows = []
            validation = dict(report.get("validation", {}))
            for b in VALIDATION:
                if (cycle, b, mode) in evals and mode not in validation.get(b, {}):
                    validation.setdefault(b, {})[mode] = evals[(cycle, b, mode)]
            for base, modes in validation.items():
                if base not in VALIDATION or mode not in modes:
                    continue
                row = dict(modes[mode], **evals.get((cycle, base, mode), {}))
                s = score(row)
                if s is None:
                    continue
                ready = row.get("ranker_ready")
                per_base.append(dict(cycle=cycle, base=base, mode=mode, stars=s[0], destruction=s[1],
                                     valid=row.get("valid"), logical_simulations=row.get("simulations"),
                                     ranker_ready=ready, candidate=row.get("candidate"),
                                     style=row.get("style"), operator=row.get("operator"),
                                     reason=row.get("reason")))
                rows.append(row)
                selected[(base, mode)].append(row)
            if rows:
                detail = summarize(rows)
            else:
                detail = dict(games=None, mean_stars=metrics.get("mean_stars"), mean_damage=metrics.get("mean_damage"),
                              triples=metrics.get("triples"), triple_rate=None, valid=None, invalid=None,
                              validity_unknown=None)
            curves.append(dict(cycle=cycle, mode=mode, **detail,
                               bases_observed=len(rows), stagnation=report.get("stagnation_rounds")))
        for base, data in report.get("training", {}).items():
            if base not in TRAIN:
                continue
            for arm in ("control", "learned"):
                if arm in data:
                    training.append(dict(cycle=cycle, base=base, component="offline_" + arm,
                                         ranker_ready=data.get("ranker_ready"), **data[arm]))
        for base, data in report.get("strategic_training", {}).items():
            if base in TRAIN:
                training.append(dict(cycle=cycle, base=base, component="strategic_mixed_exploration", **data))
        for arm, data in report.get("ranker_comparison", report.get("ranker", {})).items():
            training.append(dict(cycle=cycle, base="aggregate", component="offline_" + arm,
                                 ranker_ready=True, **data))
        if report.get("policy", {}).get("ppo"):
            training.append(dict(cycle=cycle, base="aggregate", component="ppo_rollouts", **report["policy"]["ppo"]))
    indexed = {(x["cycle"], x["base"], x["mode"]): x for x in per_base}
    for left, right in COMPARISONS:
        for base in (*VALIDATION, "all"):
            for state in ("learned", "fallback", "unknown") if left.startswith("strategy") else ("all",):
                eligible = []
                for (cycle, b, mode), row in indexed.items():
                    other = indexed.get((cycle, b, right))
                    if mode != left or other is None or base not in (b, "all"):
                        continue
                    a, c = row.get("logical_simulations"), other.get("logical_simulations")
                    if a is None or a != c:
                        continue
                    readiness = {True: "learned", False: "fallback", None: "unknown"}[row["ranker_ready"]]
                    if state != "all" and readiness != state:
                        continue
                    eligible.append((row, other))
                if eligible:
                    comparisons.append(dict(left=left, right=right, base=base, ranker_state=state,
                                            logical_simulations=sum(a["logical_simulations"] for a, _ in eligible),
                                            **difference([dict(score=[a["stars"], a["destruction"]]) for a, _ in eligible],
                                                         [dict(score=[b["stars"], b["destruction"]]) for _, b in eligible])))
    offline = defaultdict(dict)
    for row in training:
        if row.get("ranker_ready") and row["component"] in ("offline_control", "offline_learned"):
            offline[(row["cycle"], row["base"])][row["component"]] = row
    for base in (*TRAIN, "aggregate"):
        pairs = [(d["offline_learned"], d["offline_control"]) for (_, b), d in offline.items()
                 if b == base and len(d) == 2]
        if pairs:
            comparisons.append(dict(left="offline_learned", right="offline_control", base=base,
                                    ranker_state="learned", unit="base-round mean" if base != "aggregate" else "round mean",
                                    **aggregate_difference(pairs)))
    checkpoints = {}
    for mode in sorted({x["mode"] for x in curves}):
        rows = [x for x in curves if x["mode"] == mode and x["mean_stars"] is not None]
        if rows:
            best = max(rows, key=lambda x: (x["mean_stars"], x["mean_damage"]))
            checkpoints[mode] = dict(first=rows[0], middle=rows[len(rows)//2], best=best, final=rows[-1],
                                     rounds_observed=len(rows), rounds_since_best=rows[-1]["cycle"]-best["cycle"],
                                     final_minus_first=[rows[-1][k]-rows[0][k] for k in ("mean_stars","mean_damage")])
    behavior = []
    for (base, mode), rows in sorted(selected.items()):
        behavior.append(dict(base=base, mode=mode, styles=dict(Counter(r["style"] for r in rows if r.get("style"))),
                             operators=dict(Counter(r["operator"] for r in rows if r.get("operator"))),
                             unique_selected_candidates=len({r["candidate"] for r in rows if r.get("candidate")}),
                             rounds=len(rows)))
    return dict(curves=curves, per_base=per_base, training=training, comparisons=comparisons,
                checkpoints=checkpoints, behavior=behavior,
                policy=[dict(cycle=r["cycle"], **r.get("policy", {}),
                             **({"samples":r["policy_samples"]} if "policy_samples" in r and "samples" not in r.get("policy", {}) else {}),
                             **({"loss":r["policy_loss"]} if "policy_loss" in r and "loss" not in r.get("policy", {}) else {})) for r in rounds],
                cumulative_best=[dict(cycle=r["cycle"], scores=r.get("best_training"),
                                      triple_bases=r.get("training_triple_bases")) for r in rounds],
                missing_modes=[m for m in MODES if not any(x["mode"] == m for x in curves)])


def observed_cache_coverage(evaluations, pool_size=None):
    """Selected/cached candidates are a biased subset, never a reconstructed pool."""
    result = []
    for base in VALIDATION:
        public, actual = {}, {}
        for (cycle, b, mode), row in evaluations.items():
            if cycle != 0 or b != base:
                continue
            if mode.startswith("strategy_hypothesis:"):
                public[mode.split(":", 1)[1]] = row
            elif mode.startswith("strategy_actual:"):
                actual[mode.split(":", 1)[1]] = row
        common = sorted(public.keys() & actual.keys())
        if not (public or actual):
            continue
        result.append(dict(
            base=base, expected_pool_size=pool_size, hypothesis_records=len(public),
            actual_records=len(actual), matched_records=len(common),
            observed_actual=summarize(list(actual.values())),
            best_observed_actual=max((score(row) for row in actual.values()), default=None),
            observed_public_actual_agreement=avg([score(public[i]) == score(actual[i]) for i in common]),
            note="Biased observed subset; candidate identities and complete pool not verified.",
        ))
    return result


def command_diagnostics(row, cards):
    """Describe valid observed command sequences; do not infer tactical causality."""
    if not row.get("valid") or not row.get("commands"):
        return None
    commands = row["commands"]
    counts = Counter(name for _, name, _ in commands)
    initial = next(((tick, cell) for tick, name, cell in commands if name in ("Ice Hound", "Balloon Squad")), None)
    if initial:
        tick, cell = initial
        x, y = cell % 50 + .5, cell // 50 + .5
        entry = min(("west", "east", "north", "south"),
                    key={"west": x, "east": 50-x, "north": y, "south": 50-y}.get)
    else:
        tick, cell, entry = None, None, None
    first_balloon = next((t for t, name, _ in commands if name == "Balloon Squad"), None)
    warden = next((t for t, name, _ in commands if name == "Grand Warden"), None)
    remaining = {c["name"]: max(0, c["count"]-counts[c["name"]])
                 for c in cards if c["kind"] != "wait"}
    return dict(entry_side=entry, first_air_deployment_tick=tick, first_air_deployment_cell=cell,
                command_counts=dict(counts), remaining_command_inventory=remaining,
                warden_minus_first_balloon_ticks=warden-first_balloon if warden is not None and first_balloon is not None else None,
                visible_enemy_seen=row.get("visible_enemy_seen"), revealed_teslas=row.get("revealed_teslas"),
                note="Valid requested commands and local inventory estimate, not independent engine receipt verification.")


def inspect_run(folder):
    folder = Path(folder)
    path = folder / "experience.sqlite"
    metadata, evaluations, experiences, batches, counts, cards_by_setup = {}, {}, [], [], {}, {}
    batch_candidates = defaultdict(set)
    warnings = []
    reports = read_json(folder / "report.json", [])
    source = "report.json"
    if path.is_file():
        source = "SQLite read-only snapshot"
        with archive(path) as db:
            available = tables(db)
            if "meta" in available:
                metadata = config_for(db)
            for table in sorted(available & {"legacy", "experience", "setups", "batches", "evaluations",
                                               "lessons", "policy_rollouts", "rounds"}):
                counts[table] = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if "rounds" in available:
                archived = [unpack(v) for v, in db.execute("SELECT payload FROM rounds ORDER BY cycle")]
                if reports and reports != archived:
                    warnings.append("JSON report differs from SQLite snapshot; using SQLite rounds.")
                reports = archived
            if "evaluations" in available:
                for cycle, base, mode, raw in db.execute("SELECT cycle,base,mode,payload FROM evaluations"):
                    if base in VALIDATION:
                        evaluations[(cycle, base, mode)] = unpack(raw)
                    elif base in TEST:
                        warnings.append("Unexpected held-out evaluation exists; excluded.")
            if "experience" in available:
                for ident, base, setup, c, r in db.execute("SELECT id,base,setup,candidate,payload FROM experience"):
                    if base in TRAIN:
                        experiences.append((ident, base, setup, unpack(c), unpack(r)))
                    else:
                        warnings.append(f"Unexpected non-training experience for {base}; excluded.")
            if {"lessons", "experience"} <= available:
                for setup, raw in db.execute("SELECT e.setup,l.payload FROM lessons l JOIN experience e ON e.id=l.id"):
                    if setup in cards_by_setup:
                        continue
                    static = unpack(raw).get("static", {})
                    cards = static.get("cards")
                    if cards and all(c.get("kind") != "wait" or c.get("wait_ticks") is not None for c in cards):
                        cards_by_setup[setup] = [dict(c, source=c.get("wait_ticks")) for c in cards]
            if "batches" in available:
                for cycle, name, raw, done in db.execute("SELECT cycle,base,payload,done FROM batches"):
                    base = name.removeprefix("strategy:")
                    if base not in TRAIN:
                        continue
                    p = unpack(raw)
                    r = p.get("report", {})
                    pool = p.get("pool", [])
                    arms = p.get("arms", {})
                    indices = p.get("chosen", list(set(arms.get("control", []) + arms.get("learned", []))))
                    batch_candidates[cycle].update(pool[i]["id"] for i in indices if 0 <= i < len(pool))
                    batches.append(dict(cycle=cycle, base=base, stage="strategy" if name.startswith("strategy:") else "offline",
                                        done=bool(done), ranker_ready=p.get("ranker_ready", p.get("arms", {}).get("ranker_ready")),
                                        pool=len(p.get("pool", [])), physical_simulations=r.get("physical_simulations"),
                                        overlap=r.get("overlap"), simulator_s=r.get("simulator_s"),
                                        unique_executed=r.get("unique_executed")))
    actual_ids = {row[0] for row in experiences}
    if metadata.get("config", {}).get("bases") not in (None, {"training":list(TRAIN),"validation":list(VALIDATION),"test":list(TEST)}):
        warnings.append("Archived dataset split differs from the current V4 split.")
    observed_new = set()
    experience_by_round = []
    for r in sorted(reports,key=lambda x:x["cycle"]):
        cycle = r["cycle"]
        ids = batch_candidates[cycle] & actual_ids
        ids.update(ident for ident,_,_,c,_ in experiences if c.get("cycle") == cycle)
        new = ids - observed_new
        observed_new.update(ids)
        experience_by_round.append(dict(cycle=cycle, distinct_referenced_experiences=len(ids),
                                        first_seen_in_current_run_batches=len(new), cumulative_referenced=len(observed_new)))
    if not reports:
        warnings.append("No completed round records.")
    if not metadata.get("config"):
        warnings.append("Exact run configuration and revisions unavailable.")
    logical = {}
    for cycle, base, mode in sorted(evaluations):
        if cycle == 0:
            logical.setdefault(mode.split(":")[0], 0)
            logical[mode.split(":")[0]] += 1
    timings = [b for b in batches if b["done"] and b["stage"] == "offline" and b["simulator_s"] is not None]
    seconds = sum(b["simulator_s"] for b in timings)
    simulations = sum(b["physical_simulations"] or 0 for b in timings)
    return dict(id=str(folder.resolve()), source=source, metadata=metadata, completed_rounds=len(reports),
                progress=read_json(folder / "progress.json"), summary=read_json(folder / "summary.json"),
                checkpoint_files=sorted(p.name for p in folder.glob("*strategy*.json")),
                initial_policy=read_json(folder / "initial_policy.json"), best_policy=read_json(folder / "best_policy.json"),
                best_strategy_metadata={k:v for k,v in (read_json(folder/"best_strategy.json", {}) or {}).items() if k != "weights"},
                archive_counts=counts, experience_population=population(experiences, cards_by_setup), batches=batches,
                experience_by_round=experience_by_round,
                unique_cached_validation_records=logical,
                observed_cache_coverage=observed_cache_coverage(evaluations, metadata.get("config", {}).get("pool")),
                offline_timing=dict(simulator_seconds=seconds, union_candidate_records=simulations,
                                    records_per_simulator_second=simulations/seconds if seconds else None,
                                    note="Summed archived execution times; not end-to-end throughput or engine start count."),
                ranker_first_ready={stage: min((b["cycle"] for b in batches if b["stage"]==stage and b["ranker_ready"]), default=None)
                                    for stage in ("offline","strategy")},
                warnings=sorted(set(warnings)), **analyze_rounds(reports, evaluations))


def inspect_console(path):
    """Partial logs remain separate from complete archives; no fabricated per-base data."""
    rounds, progress = {}, None
    for line in path.read_text().splitlines():
        try:
            if line.startswith("ROUND "):
                _, cycle, payload = line.split(" ", 2)
                rounds[int(cycle)] = dict(json.loads(payload), cycle=int(cycle))
            elif line.startswith('{"cycle"'):
                row = json.loads(line)
                rounds[row["cycle"]] = row
            elif line.startswith("PROGRESS "):
                progress = json.loads(line.removeprefix("PROGRESS "))
        except (ValueError, KeyError):
            continue
    return dict(id=str(path.resolve()), source="partial console excerpt", metadata={}, progress=progress,
                completed_rounds_observed=len(rounds), warnings=["Console records omit per-base outcomes and exact configuration.",
                "Observed rounds are not necessarily all completed rounds."], **analyze_rounds(list(rounds.values()), {}))


def discover(inputs):
    found = set()
    for path in inputs:
        path = path.resolve()
        if path.is_file() and path.name in ("experience.sqlite", "report.json"):
            found.add(path.parent)
        elif path.is_dir():
            for pattern in ("experience.sqlite", "report.json"):
                found.update(p.parent for p in path.rglob(pattern))
    return sorted(found)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for index in order[i:j]:
            result[index] = (i+j-1)/2
        i = j
    return result


def correlation(x, y):
    a, b = ranks(x), ranks(y)
    if len(a) < 2 or not pstdev(a) or not pstdev(b):
        return None
    am, bm = mean(a), mean(b)
    value = sum((u-am)*(v-bm) for u, v in zip(a,b)) / (len(a)*pstdev(a)*pstdev(b))
    return max(-1., min(1., value))


def pairwise_accuracy(pred, actual):
    wins, count, ties = 0., 0, 0
    for i, j in combinations(range(len(actual)), 2):
        a = (actual[i] > actual[j]) - (actual[i] < actual[j])
        if not a:
            continue
        p = (pred[i] > pred[j]) - (pred[i] < pred[j])
        wins += 0.5 if not p else int(p == a)
        ties += not p
        count += 1
    return dict(accuracy=wins/count if count else None, comparable_pairs=count, prediction_ties=ties)


def exact_comparison(selected, alternatives):
    """Compare a fixed choice against each equally likely control outcome."""
    outcomes = [score(row) for row in alternatives]
    return dict(pairs=len(outcomes), wins=sum(selected > v for v in outcomes),
                losses=sum(selected < v for v in outcomes), ties=sum(selected == v for v in outcomes),
                stars_delta=selected[0]-mean(v[0] for v in outcomes) if outcomes else None,
                destruction_delta=selected[1]-mean(v[1] for v in outcomes) if outcomes else None)


def pool_metrics(entries, ranked, baseline=None):
    """Exact random expectation, including both random orderings of a public tie."""
    if not entries or set(ranked) != set(range(len(entries))) or len(ranked) != len(entries):
        raise ValueError("Require one complete pool and a permutation of its indices")
    if any("public" not in p or "actual" not in p for p in entries):
        raise ValueError("Incomplete pool")
    actual = [p["actual"] for p in entries]
    public = [p["public"] for p in entries]
    outcomes = [score(v) for v in actual]
    predictions = [selection_rank(v) for v in public]
    best = max(outcomes)
    worst = min(outcomes)
    top = {}
    for k in (1, 3, 5):
        ix = ranked[:k]
        chosen = max(ix, key=lambda i: predictions[i])
        top[str(k)] = dict(selected=chosen, selected_score=outcomes[chosen], oracle_score=max(outcomes[i] for i in ix),
                           contains_best=best in [outcomes[i] for i in ix],
                           contains_triple=any(outcomes[i][0]==3 for i in ix),
                           regret=[best[0]-outcomes[chosen][0], best[1]-outcomes[chosen][1]])
    pairs, tie_count = [], 0
    for i,j in combinations(range(len(entries)), 2):
        if predictions[i] == predictions[j]:
            tie_count += 1
            pairs.extend((actual[i],actual[j]))
        else:
            winner = actual[i if predictions[i] > predictions[j] else j]
            pairs.extend((winner,winner))
    selected = ranked[0]
    model_values = [e.get("model_score") for e in entries]
    model_available = all(v is not None for v in model_values)
    def ranked_score(values):
        return dict(spearman=correlation(values,outcomes), **pairwise_accuracy(values,outcomes))
    middle = sorted(outcomes)[(len(outcomes)-1)//2:len(outcomes)//2+1]
    result = dict(size=len(entries), actual_best=best, actual_worst=worst,
                  actual_middle_scores=middle, actual_pool=summarize(actual),
                  actual_best_indices=[i for i,v in enumerate(outcomes) if v==best],
                  actual_worst_indices=[i for i,v in enumerate(outcomes) if v==worst],
                  model_selected=outcomes[selected], model_regret=[best[0]-outcomes[selected][0],best[1]-outcomes[selected][1]],
                  model_missed_triple=best[0]==3 and outcomes[selected][0]!=3,
                  random_single=summarize(actual), random_pair=summarize(pairs),
                  learned_vs_random_single=exact_comparison(outcomes[selected],actual),
                  learned_top_two_vs_random_pair=exact_comparison(
                      outcomes[max(ranked[:2],key=lambda i:predictions[i])],pairs),
                  unordered_pairs=len(entries)*(len(entries)-1)//2, public_tied_pairs=tie_count,
                  top_k=top, model_ranking=ranked_score(model_values) if model_available else None,
                  public_ranking=ranked_score([score(v) for v in public]),
                  public_actual_exact_agreement=avg([score(a)==score(b) for a,b in zip(actual,public)]),
                  public_actual_validity_agreement=avg([a.get("valid")==b.get("valid") for a,b in zip(actual,public)]),
                  public_actual_mean_delta=[mean(score(p)[i]-score(a)[i] for a,p in zip(actual,public)) for i in range(2)],
                  distinct_action_lists=len({digest(a["actions"]) for a in actual if a.get("valid") and a.get("actions")}),
                  distinct_timed_commands=len({digest(a["commands"]) for a in actual if a.get("valid") and a.get("commands")}))
    if baseline is not None:
        result["training_preference_selected"]=outcomes[baseline[0]]
    return result


def git(root, *args):
    return subprocess.check_output(["git","-C",str(root),*args], text=True).strip()


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def evaluation_schedule(mode, seeds, historical_seeds):
    """Interleave validation layouts so a timed-out frozen run covers each seed fairly."""
    if mode == "historical":
        return [(base,historical_seeds[base]) for base in VALIDATION]
    return [(base,seed) for seed in seeds for base in VALIDATION]


def native_diagnostics(args, out):
    """Use the archived revision, never the active training checkout's current code."""
    source = args.native_run.resolve()
    with archive(source / "experience.sqlite") as db:
        metadata = config_for(db)
        config = metadata["config"]
        archived = {(c,b,m):unpack(v) for c,b,m,v in db.execute(
            "SELECT cycle,base,mode,payload FROM evaluations") if b in VALIDATION}
        train = [(unpack(c),unpack(r)) for c,r,b in db.execute("SELECT candidate,payload,base FROM experience")
                 if b in TRAIN]
        cycles = [c for c, in db.execute("SELECT cycle FROM rounds ORDER BY cycle")]
    repo = args.native_root.resolve()
    if git(repo,"rev-parse","HEAD") != config.get("project") or git(repo,"status","--porcelain"):
        raise ValueError("Native root must be a clean checkout at the archived project revision")
    if config.get("bases") != {"training":list(TRAIN),"validation":list(VALIDATION),"test":list(TEST)}:
        raise ValueError("Unexpected archived dataset split; refuse native validation")
    engine = repo.parent / "clash-battle-engine"
    if git(engine,"rev-parse","HEAD") != config.get("engine") or git(engine,"status","--porcelain"):
        raise ValueError("Engine revision or working tree differs from archive")
    if not cycles:
        raise ValueError("No complete checkpoint")
    checkpoint = (args.checkpoint or source / f"strategy_ranker_{cycles[-1]:05}.json").resolve()
    if checkpoint.parent != source:
        raise ValueError("Checkpoint must belong to the supplied run directory")
    raw = checkpoint.read_bytes()
    snapshot = json.loads(raw)
    if snapshot["cycle"] not in cycles or snapshot["pool"] != config["pool"]:
        raise ValueError("Checkpoint does not match a completed archived round and pool size")
    canonical = read_json(source / f"strategy_ranker_{snapshot['cycle']:05}.json")
    if not canonical or canonical.get("weights") != snapshot.get("weights"):
        raise ValueError("Checkpoint weights do not match archived round checkpoint")
    seeds = tuple(args.seeds or SEEDS)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct")
    pool_size = args.native_pool or config["pool"]
    search_budget = args.search_budget or config["search_budget"]
    if not 1 <= search_budget <= pool_size or pool_size < 2:
        raise ValueError("Invalid native pool or selection budget")
    if args.native_mode == "historical" and (pool_size != config["pool"] or search_budget != config["search_budget"]):
        raise ValueError("Historical mode requires original pool and search budgets")
    plan = dict(project=config["project"], engine=config["engine"], source=str(source),
                checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                cycle=snapshot["cycle"], mode=args.native_mode, pool=pool_size, seeds=seeds,
                bases=VALIDATION, limit_seconds=args.native_seconds,
                historical_seeds={b:600001+int(b[-2:])*101 for b in VALIDATION},
                selection_budget=search_budget, platform=platform.platform())
    schedule=evaluation_schedule(args.native_mode,seeds,plan["historical_seeds"])
    plan["schedule"]=schedule
    save_json(out/"native_plan.json",plan)
    for folder in ("attack","training"):
        sys.path.insert(0,str(repo/folder))
    import numpy as np
    import torch
    import continuous as c
    import continuous_strategy as strategy
    import multi3
    import lookahead
    from lalo_tactics import Layout
    if tuple(lookahead.VALIDATION_BASES) != VALIDATION or tuple(lookahead.TRAINING_BASES) != TRAIN:
        raise ValueError("Checkout split differs from evaluation protocol")
    weights = np.array(snapshot["weights"])
    pref = defaultdict(list)
    for candidate,row in train:
        if candidate.get("kind") == "public_macro" and score(row) is not None:
            pref[strategy_family(candidate)].append(score(row))
    preferences = {k:(mean(x[0] for x in v),mean(x[1] for x in v)) for k,v in pref.items()}
    # A preference derived from final training archive is diagnostic, not a historical checkpoint control.
    results = dict(plan=plan, pools=[], partial=None, status="running", physical_executions=0,
                   cached_results=0, timings=defaultdict(float))
    start = time.monotonic()
    cpu_start = time.process_time()
    deadline = start+args.native_seconds
    torch.set_num_threads(1)
    def persist(partial_only=False):
        results["wall_seconds"]=time.monotonic()-start
        results["python_process_cpu_seconds"]=time.process_time()-cpu_start
        try:
            import resource
            results["python_process_max_rss_native_units"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except ImportError:
            pass
        t=time.monotonic()
        # Do not rewrite all previous full battles after every candidate. A
        # separate atomic progress snapshot retains the in-flight pool if the
        # outer timeout stops execution before the next complete pool.
        if partial_only:
            save_json(out/"native_progress.json", {k: v for k,v in results.items() if k != "pools"})
        else:
            save_json(out/"native_results.json", results)
            if (out/"native_progress.json").exists():
                (out/"native_progress.json").unlink()
        results["timings"]["report_serialization_s"]+=time.monotonic()-t
    def check_time():
        if time.monotonic() >= deadline:
            raise TimeoutError("Native evaluation deadline reached between battles")
    try:
        check_time()
        with multi3.Engine(1) as native:
            results["timings"]["engine_initialization_s"]+=time.monotonic()-start
            environments={}
            for base,seed in schedule:
                check_time()
                if base not in environments:
                    t=time.monotonic()
                    actual, _, setup = c.setup_for(native,base)
                    public, layout = strategy.public_env(native,base,False)
                    environments[base]=(actual,setup,public,layout)
                    results["timings"]["environment_setup_s"]+=time.monotonic()-t
                actual,setup,public,layout=environments[base]
                t=time.monotonic()
                feature_seconds=0.
                def feature(*items):
                    nonlocal feature_seconds
                    begin=time.monotonic()
                    try:
                        return c.feature(*items)
                    finally:
                        feature_seconds+=time.monotonic()-begin
                pool=strategy.candidates(public,layout,base,setup,seed,pool_size,feature)
                results["timings"]["candidate_generation_s"]+=time.monotonic()-t
                results["timings"]["base_feature_extraction_s"]+=feature_seconds
                ids={p["id"] for p in pool}
                if len(ids)!=pool_size:
                    raise ValueError("Duplicate candidate IDs")
                known={mode.split(":",1)[1] for (cycle,b,mode) in archived
                       if cycle==0 and b==base and mode.startswith(("strategy_actual:","strategy_hypothesis:"))}
                known.update(r["candidate"] for (cycle,b,mode),r in archived.items()
                             if b==base and cycle>0 and mode.startswith("strategy_") and r.get("candidate"))
                historical=args.native_mode=="historical"
                if historical and (not known or not known <= ids):
                    raise ValueError(f"{base}: reconstructed pool fails archived identity validation")
                t=time.monotonic()
                ranked=strategy.order(pool,weights,seed)
                blind=strategy.order(pool,None,seed)
                baseline=sorted(blind,key=lambda i:preferences.get(strategy_family(pool[i]),(-1,0)),reverse=True)
                if historical:
                    selected=archived.get((snapshot["cycle"],base,"strategy_standalone"),{})
                    if selected.get("ranker_ready") is not True or selected.get("candidate")!=pool[ranked[0]]["id"]:
                        raise ValueError(f"{base}: checkpoint prediction does not match archived learned selection")
                results["timings"]["ranking_s"]+=time.monotonic()-t
                entries=[dict(id=p["id"],style=p["params"]["style"],operator=p["operator"],params=p["params"],
                              plan=p.get("plan"),model_score=float(np.dot(p["public_features"],weights))) for p in pool]
                # Freeze selection from model and hypothesis before actual outcomes are inspected.
                # Cache only in historical mode, after revision/identity checks.
                results["partial"]=dict(base=base,seed=seed,entries=entries,ranked=ranked)
                for target, env, prefix in (("public",public,"strategy_hypothesis:"),("actual",actual,"strategy_actual:")):
                    for i,candidate in enumerate(pool):
                        check_time()
                        cached=archived.get((0,base,prefix+candidate["id"])) if historical else None
                        if cached is not None:
                            row=cached
                            results["cached_results"]+=1
                        else:
                            t=time.monotonic()
                            row=strategy.play(env,public,layout,candidate)
                            results["physical_executions"]+=1
                            results["timings"][target+"_wall_s"]+=time.monotonic()-t
                            results["timings"][target+"_planning_s"]+=row.get("planning_s",0)
                        entries[i][target]=row
                        if target == "actual":
                            entries[i]["behavior"]=command_diagnostics(row, public.cards)
                        persist(partial_only=True)
                metrics=pool_metrics(entries,ranked,baseline if preferences else None)
                k=search_budget
                for name,order in (("learned",ranked),("blind",blind),("training_preference",baseline)):
                    index=max(order[:k],key=lambda i:selection_rank(entries[i]["public"]))
                    metrics[name+"_budgeted"]=score(entries[index]["actual"])
                results["pools"].append(dict(base=base,seed=seed,identity_matches=len(ids & known),
                                             historical_identity_check=historical,entries=entries,metrics=metrics))
                results["partial"]=None
                persist()
        results["status"]="completed"
    except TimeoutError:
        results["status"]="time_limit"
    except BaseException as e:
        results["status"]="failed"
        results["error"]=f"{type(e).__name__}: {e}"
        raise
    finally:
        rows=results["pools"]
        # Within-layout variability is distinct from the spread between layout means.
        by_base={}
        for base in VALIDATION:
            selected=[p["metrics"]["model_selected"] for p in rows if p["base"]==base]
            if selected:
                by_base[base]=dict(seeds=len(selected),mean_stars=mean(x[0] for x in selected),
                                   mean_damage=mean(x[1] for x in selected),
                                   seed_sd_stars=pstdev(x[0] for x in selected),
                                   seed_sd_damage=pstdev(x[1] for x in selected))
        results["variability"]=dict(by_base=by_base,
            layout_sd_stars=pstdev(x["mean_stars"] for x in by_base.values()) if len(by_base)>1 else None,
            layout_sd_damage=pstdev(x["mean_damage"] for x in by_base.values()) if len(by_base)>1 else None)
        results["candidate_execution_rate"]=results["physical_executions"]/max(time.monotonic()-start,1e-9)
        persist()
    return results


def write_csv(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows({k:json.dumps(v,sort_keys=True) if isinstance(v,(dict,list,tuple)) else v
                              for k,v in row.items()} for row in rows)


def plot(path, curves, field, ylabel, maximum):
    """Dependency-free SVG; one figure per run, no lines across missing checkpoints."""
    groups=defaultdict(list)
    for row in curves:
        if row.get(field) is not None:
            groups[row["mode"]].append(row)
    if not groups:
        return
    lo=min(r["cycle"] for rows in groups.values() for r in rows)
    hi=max(r["cycle"] for rows in groups.values() for r in rows)
    x=lambda cycle:65+600*(cycle-lo)/max(1,hi-lo)
    y=lambda v:280-230*v/maximum
    colors=("#2563eb","#dc2626","#059669","#7c3aed","#ea580c","#0891b2","#64748b","#a21caf","#202020")
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="340" viewBox="0 0 1000 340">',
         '<rect width="1000" height="340" fill="white"/>',
         f'<text x="65" y="24" font-size="16">{escape(ylabel)} by completed round</text>']
    for i in range(5):
        v=maximum*i/4
        svg.append(f'<path d="M65 {y(v)} H665" stroke="#ddd"/><text x="10" y="{y(v)+4}" font-size="12">{v:g}</text>')
    for i,(mode,rows) in enumerate(sorted(groups.items())):
        color=colors[i%len(colors)]
        for a,b in zip(rows,rows[1:]):
            if b["cycle"]==a["cycle"]+1:
                svg.append(f'<path d="M{x(a["cycle"])} {y(a[field])} L{x(b["cycle"])} {y(b[field])}" stroke="{color}" fill="none"/>')
        for r in rows:
            svg.append(f'<circle cx="{x(r["cycle"])}" cy="{y(r[field])}" r="2.5" fill="{color}"/>')
        svg.append(f'<text x="690" y="{55+i*23}" fill="{color}" font-size="13">{escape(mode)}</text>')
    svg.append(f'<text x="65" y="310" font-size="12">Round {lo}</text><text x="610" y="310" font-size="12">Round {hi}</text></svg>')
    path.write_text("\n".join(svg))


def native_summary(result):
    """Summarize only completed pools, separating layouts and seed variability."""
    plan = result["plan"]
    pool_size = plan["pool"]
    pool_rows = []
    exact_rows = []
    seen = set()
    for pool in result["pools"]:
        base, seed = pool["base"], pool["seed"]
        if base not in VALIDATION or (base, seed) in seen:
            raise ValueError("Unexpected layout or duplicate layout/seed in scored pools")
        seen.add((base, seed))
        entries = pool["entries"]
        if len(entries) != pool_size or len({e["id"] for e in entries}) != pool_size:
            raise ValueError("Expected complete, distinct candidate identities")
        if any("actual" not in e or "public" not in e for e in entries):
            raise ValueError("Incomplete scored pool")
        # Match the historical stable shuffle-before-sort tie break. Older
        # reports did not persist the rank permutation or exact comparisons.
        ranked = list(range(pool_size))
        random.Random(seed).shuffle(ranked)
        ranked.sort(key=lambda i: entries[i]["model_score"], reverse=True)
        measured = pool["metrics"]
        metrics = pool_metrics(entries, ranked)
        if tuple(measured["model_selected"]) != metrics["model_selected"]:
            raise ValueError("Saved model selection disagrees with score and tie-break order")
        if any(tuple(measured["top_k"][str(k)]["selected_score"]) != metrics["top_k"][str(k)]["selected_score"]
               for k in (1, 3, 5)):
            raise ValueError("Saved public selection disagrees with score and tie-break order")
        # Preserve the archived training-only preference controls; do not
        # estimate preferences from retrospective development scores.
        metrics.update({k: v for k, v in measured.items()
                        if k in ("training_preference_selected", "training_preference_budgeted",
                                 "learned_budgeted", "blind_budgeted")})
        random_single, random_pair = metrics["random_single"], metrics["random_pair"]
        scores = {
            "oracle": metrics["actual_best"],
            "learned_single": metrics["model_selected"],
            "random_single_expected": (random_single["mean_stars"], random_single["mean_damage"]),
            "random_pair_expected": (random_pair["mean_stars"], random_pair["mean_damage"]),
            "learned_top2": score(entries[max(ranked[:2], key=lambda i: selection_rank(entries[i]["public"]))]["actual"]),
            "top3_public": metrics["top_k"]["3"]["selected_score"],
            "top5_public": metrics["top_k"]["5"]["selected_score"],
            "top3_oracle": metrics["top_k"]["3"]["oracle_score"],
            "top5_oracle": metrics["top_k"]["5"]["oracle_score"],
        }
        for key in ("training_preference_selected", "training_preference_budgeted",
                    "learned_budgeted", "blind_budgeted"):
            if key in metrics:
                scores[key] = metrics[key]
        for mode, value in scores.items():
            pool_rows.append(dict(base=base, seed=seed, mode=mode,
                                  mean_stars=value[0], mean_damage=value[1],
                                  note="Retrospective upper bound" if "oracle" in mode else
                                  "Exact expectation, not sampled games" if "expected" in mode else
                                  "Deterministic choice"))
        for mode in ("learned_vs_random_single", "learned_top_two_vs_random_pair"):
            exact_rows.append(dict(base=base, seed=seed, mode=mode, **metrics[mode]))
    by_base = []
    for base in VALIDATION:
        for mode in sorted({r["mode"] for r in pool_rows}):
            values = [r for r in pool_rows if r["base"] == base and r["mode"] == mode]
            if values:
                by_base.append(dict(base=base, mode=mode, pools=len(values),
                    mean_stars=mean(r["mean_stars"] for r in values),
                    mean_damage=mean(r["mean_damage"] for r in values),
                    seed_sd_stars=pstdev(r["mean_stars"] for r in values),
                    seed_sd_damage=pstdev(r["mean_damage"] for r in values)))
    overall = []
    for mode in sorted({r["mode"] for r in by_base}):
        rows = [r for r in by_base if r["mode"] == mode]
        overall.append(dict(mode=mode, layouts=len(rows), pools=sum(r["pools"] for r in rows),
            mean_stars=mean(r["mean_stars"] for r in rows),
            mean_damage=mean(r["mean_damage"] for r in rows),
            layout_sd_stars=pstdev(r["mean_stars"] for r in rows) if len(rows) > 1 else None,
            layout_sd_damage=pstdev(r["mean_damage"] for r in rows) if len(rows) > 1 else None,
            mean_within_layout_seed_sd_stars=mean(r["seed_sd_stars"] for r in rows),
            mean_within_layout_seed_sd_damage=mean(r["seed_sd_damage"] for r in rows)))
    expected = {(b, int(seed)) for b, seed in evaluation_schedule(
        plan["mode"], plan["seeds"], plan["historical_seeds"])}
    if not seen <= expected:
        raise ValueError("Scored pools disagree with pre-registered schedule")
    return dict(status=result["status"], expected_pools=len(expected), complete_pools=len(seen),
                missing=[dict(base=b,seed=s) for b,s in sorted(expected-seen)],
                per_pool=pool_rows, per_layout=by_base, overall=overall, exact_comparisons=exact_rows,
                note="Overall means weight layouts equally; incomplete seed coverage is not a full benchmark.")


def plot_native(path, rows, field, ylabel, maximum):
    """Grouped layout means for the most important full-pool comparators."""
    modes = ("oracle", "learned_single", "random_single_expected", "learned_top2",
             "random_pair_expected", "training_preference_selected")
    colors = ("#64748b", "#2563eb", "#94a3b8", "#059669", "#f59e0b", "#9333ea")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="370" viewBox="0 0 1000 370">',
           '<rect width="1000" height="370" fill="white"/>',
           f'<text x="60" y="24" font-size="16">{escape(ylabel)} by layout (complete pools)</text>']
    y = lambda v: 300-250*v/maximum
    for i in range(5):
        val = maximum*i/4
        svg.append(f'<path d="M60 {y(val)} H650" stroke="#ddd"/><text x="10" y="{y(val)+4}" font-size="12">{val:g}</text>')
    lookup = {(r["base"],r["mode"]):r[field] for r in rows}
    for b, base in enumerate(VALIDATION):
        x = 70+b*195
        svg.append(f'<text x="{x+50}" y="322" font-size="13">{base}</text>')
        for i, mode in enumerate(modes):
            val = lookup.get((base,mode))
            if val is not None:
                svg.append(f'<rect x="{x+i*29}" y="{y(val)}" width="24" height="{300-y(val)}" fill="{colors[i]}"><title>{escape(mode)}: {val:.3f}</title></rect>')
    for i, mode in enumerate(modes):
        svg.append(f'<rect x="675" y="{48+i*30}" width="14" height="14" fill="{colors[i]}"/><text x="696" y="{60+i*30}" font-size="13">{escape(mode)}</text>')
    svg.append('</svg>')
    path.write_text("\n".join(svg))


def render_native(out, result):
    summary = native_summary(result)
    save_json(out/"native_summary.json", summary)
    for key in ("per_pool", "per_layout", "overall", "exact_comparisons"):
        write_csv(out/f"native_{key}.csv", summary[key])
    plot_native(out/"native_stars.svg", summary["per_layout"], "mean_stars", "Mean stars", 3)
    plot_native(out/"native_destruction.svg", summary["per_layout"], "mean_damage", "Mean damage (%)", 100)
    with (out/"report.md").open("a") as f:
        f.write("\n## Native diagnostics\n\n")
        f.write(f"Status: {summary['status']}; complete pools: {summary['complete_pools']}/{summary['expected_pools']}.\n\n")
        f.write("| Method | Mean stars | Mean destruction | Layouts / pools |\n|---|---:|---:|---:|\n")
        for r in summary["overall"]:
            f.write(f"| {r['mode']} | {r['mean_stars']:.3f} | {r['mean_damage']:.2f} | {r['layouts']} / {r['pools']} |\n")
        f.write("\n"+summary["note"]+"\n")
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,nargs="+",default=[ROOT/"results/training/continuous"])
    parser.add_argument("--console",type=Path,nargs="*",default=[])
    parser.add_argument("--aggregate",type=Path,nargs="*",default=[],help="Separate documented aggregate evidence; never treated as rounds")
    parser.add_argument("--out",type=Path,required=True,help="New directory under results/evaluation/")
    native_source=parser.add_mutually_exclusive_group()
    native_source.add_argument("--native-run",type=Path,help="Optional archived run to diagnose")
    native_source.add_argument("--scored-pools",type=Path,help="Re-analyze previously saved native_results.json without an engine")
    parser.add_argument("--native-root",type=Path,default=ROOT,help="Clean checkout at archived revision")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--native-mode",choices=("historical","frozen"),default="historical")
    parser.add_argument("--seeds",type=int,nargs="+")
    parser.add_argument("--native-seconds",type=float,default=3300)
    parser.add_argument("--native-pool",type=int,help="Frozen diagnostic pool size; historical mode must match archive")
    parser.add_argument("--search-budget",type=int,help="Frozen logical search budget")
    parser.add_argument("--profile",action="store_true",help="Save Python cProfile (does not measure engine process CPU)")
    args=parser.parse_args(argv)
    out=args.out.resolve()
    if not {"results","evaluation"} <= set(out.parts) or not any(
            a=="results" and b=="evaluation" for a,b in zip(out.parts,out.parts[1:])):
        parser.error("Output must be under results/evaluation/")
    if not 0<args.native_seconds<=3600:
        parser.error("Native evaluation must be limited to 60 minutes")
    sources=discover(args.input)
    protected=[p.resolve() for p in sources]
    if args.native_run:
        protected.append(args.native_run.resolve())
    if args.scored_pools:
        protected.append(args.scored_pools.resolve().parent)
    if any(p == out or p in out.parents for p in protected):
        parser.error("Output must not be inside an input archive or scored-pool directory")
    out.mkdir(parents=True,exist_ok=False)
    runs=[inspect_run(p) for p in sources]
    runs.extend(inspect_console(p) for p in args.console)
    report=dict(schema=1,runs=runs,aggregate_evidence=[dict(path=str(p.resolve()),data=json.loads(p.read_text())) for p in args.aggregate],notes=["Runs are never pooled across revisions or source types.",
                "Fixed validation bases/seeds are repeated observations, not independent layouts.",
                "Offline archive bests are not policy scores."],native=None)
    save_json(out/"evaluation.json",report)
    for index,run in enumerate(runs):
        label=f"run_{index+1:02}"
        for key in ("curves","per_base","training","comparisons","behavior","batches","experience_population","experience_by_round","policy","observed_cache_coverage"):
            write_csv(out/f"{label}_{key}.csv",run.get(key,[]))
        plot(out/f"{label}_stars.svg",run["curves"],"mean_stars","Mean stars",3)
        plot(out/f"{label}_destruction.svg",run["curves"],"mean_damage","Mean destruction (%)",100)
        ranker_curves=[dict(r, mode=r["component"]) for r in run["training"]
                       if r["base"] == "aggregate" and r["component"].startswith("offline_")]
        plot(out/f"{label}_offline_stars.svg",ranker_curves,"mean_stars","Offline candidate mean stars",3)
        plot(out/f"{label}_offline_destruction.svg",ranker_curves,"mean_damage","Offline candidate mean destruction (%)",100)
    lines=["# V4 evaluation","",f"Discovered {len(runs)} independent sources. No cross-run aggregation.",""]
    for run in runs:
        lines.extend([f"## {Path(run['id']).name}",f"Source: {run['source']}","",
                      "| Mode | First stars / damage | Best round | Final stars / damage |",
                      "|---|---:|---:|---:|"])
        for mode,x in run["checkpoints"].items():
            def fmt(y):
                return f"{y['mean_stars']:.3f} / {y['mean_damage']:.2f}"
            lines.append(f"| {mode} | {fmt(x['first'])} | {x['best']['cycle']} | {fmt(x['final'])} |")
        lines.extend(["","Missing modes: "+", ".join(run["missing_modes"]), *["- "+w for w in run.get("warnings",[])],""])
    if report["aggregate_evidence"]:
        lines.extend(["## Documented aggregate evidence", "", "Separate from round-level records. See evaluation.json for source and scope.", ""])
        for item in report["aggregate_evidence"]:
            lines.append("- "+Path(item["path"]).name)
    if not runs:
        lines.append("No archive available; no measured round-level learning metrics.")
    (out/"report.md").write_text("\n".join(lines)+"\n")
    if args.native_run:
        if args.profile:
            import cProfile
            profiler=cProfile.Profile()
            try:
                report["native"]=profiler.runcall(native_diagnostics,args,out)
            finally:
                profiler.dump_stats(str(out/"native_profile.pstats"))
        else:
            report["native"]=native_diagnostics(args,out)
        save_json(out/"evaluation.json",report)
        write_csv(out/"native_pool_metrics.csv",[dict(base=p["base"],seed=p["seed"],**p["metrics"])
                                                for p in report["native"]["pools"]])
        write_csv(out/"native_candidates.csv",[dict(base=p["base"],seed=p["seed"],**e)
                                               for p in report["native"]["pools"] for e in p["entries"]])
        render_native(out, report["native"])
    elif args.scored_pools:
        result=json.loads(args.scored_pools.read_text())
        render_native(out, result)
    print(out)


if __name__=="__main__":
    main()
