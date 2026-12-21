"""Run the 100-world exploratory Night Crossing experiment using its live tick API."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from src.game_server import GameApp


CONDITIONS = {
    "Baseline": (10, 5, 40, "baseline_abstract"),
    "Fewer seats": (10, 3, 40, "baseline_abstract"),
    "More passengers": (14, 5, 40, "baseline_abstract"),
    "Shorter deadline": (10, 5, 25, "baseline_abstract"),
    "Delayed boarding": (10, 5, 40, "delayed_boarding"),
}
SEEDS = range(42, 62)
ACTIONS = ("MOVE", "FOLLOW", "REUNITE", "HELP", "WAIT", "BOARD", "CONFRONT")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    app = GameApp()
    profiles = sorted(app.base_policy_cfg["profiles"]["archetypes"])
    rng = np.random.default_rng(20261221)
    roster_order = rng.permutation(profiles).tolist()
    worlds, passengers = [], []
    for i, seed in enumerate(SEEDS):
        offset = i % len(roster_order)
        lineup = roster_order[offset:] + roster_order[:offset]
        for condition, (count, seats, deadline, scenario) in CONDITIONS.items():
            assignment = (lineup * 2)[:count]
            live = app.start_pixel_live(dict(
                seed=seed, passengers=count, seats=seats, deadline_ticks=deadline,
                scenario=scenario, profiles=assignment,
            ))
            ids = [agent["id"] for agent in live["frame"]["agents"]]
            actions = {agent_id: Counter() for agent_id in ids}
            waits = Counter()
            peak_stress = {agent["id"]: agent["stress"] for agent in live["frame"]["agents"]}
            boarded_at = {}
            while not live["frame"]["finished"]:
                live = app.pixel_live_runs.step(live["session_id"], live["frame"]["tick"])
                tick = live["frame"]["tick"]
                for agent in live["frame"]["agents"]:
                    agent_id = agent["id"]
                    if agent["action"]:
                        actions[agent_id][agent["action"]] += 1
                    waits[agent_id] += int(agent["forced_wait"])
                    peak_stress[agent_id] = max(peak_stress[agent_id], agent["stress"])
                    if agent["status"] == "safe":
                        boarded_at.setdefault(agent_id, tick)
            final = live["frame"]
            safe = final["counts"]["safe"]
            assert safe <= seats < count and final["counts"]["active"] == 0
            worlds.append(dict(condition=condition, seed=seed, passengers=count, seats=seats,
                               deadline=deadline, scenario=scenario, safe=safe, safe_rate=safe/count,
                               final_tick=final["tick"]))
            for agent in final["agents"]:
                agent_id = agent["id"]
                passengers.append(dict(
                    condition=condition, seed=seed, agent_id=agent_id, personality=agent["archetype"],
                    safe=int(agent["status"] == "safe"), outcome=agent["terminal_reason"],
                    boarded_tick=boarded_at.get(agent_id), peak_stress=peak_stress[agent_id],
                    forced_wait=waits[agent_id], **{action.lower(): actions[agent_id][action] for action in ACTIONS},
                ))

    assert len(worlds) == 100
    write_csv(output / "worlds.csv", worlds)
    write_csv(output / "passengers.csv", passengers)
    breakdown = []
    for condition in CONDITIONS:
        for profile in profiles:
            group = [r for r in passengers if r["condition"] == condition and r["personality"] == profile]
            safe = sum(r["safe"] for r in group)
            breakdown.append(dict(condition=condition, personality=profile, assigned=len(group), safe=safe,
                                  rate=safe/len(group), mean_peak_stress=mean(r["peak_stress"] for r in group),
                                  **{f"mean_{action.lower()}": mean(r[action.lower()] for r in group)
                                     for action in ACTIONS}))
    write_csv(output / "by_personality.csv", breakdown)
    write_csv(output / "outcomes.csv", [dict(condition=condition, outcome=reason, count=count)
              for condition in CONDITIONS for reason, count in sorted(Counter(
                  r["outcome"] for r in passengers if r["condition"] == condition).items())])
    (output / "protocol.json").write_text(json.dumps(dict(seeds=list(SEEDS), conditions=CONDITIONS,
        condition_fields=["passengers", "seats", "sinking_tick", "scenario"], roster_order=roster_order,
        policy="local", independent_decision_streams=True, roster_rotation="one position per seed",
        live_jev_calls=0), indent=2) + "\n", encoding="utf-8")

    report = ["# Night Crossing exploratory experiment", "",
              "100 worlds across five conditions with 20 matched seeds each. The base roster contains all ten "
              "fictional personalities once per world. Personality placement rotates by seed. The 14-person "
              "condition adds four passengers and rotates their types across seeds. Decisions use the live "
              "simulator’s local policy and separate per-person decision streams. There were zero live Jev calls.",
              "", "| Condition | Passengers | Seats | Sink tick | Safe / aboard | Δ vs baseline |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    baseline = {r["seed"]: r["safe_rate"] for r in worlds if r["condition"] == "Baseline"}
    for condition, (count, seats, deadline, _) in CONDITIONS.items():
        group = [r for r in worlds if r["condition"] == condition]
        safe = sum(r["safe"] for r in group)
        total = count * len(group)
        delta = 100 * mean(r["safe_rate"] - baseline[r["seed"]] for r in group)
        report.append(f"| {condition} | {count} | {seats} | {deadline} | {safe}/{total} ({safe/total:.1%}) | {delta:+.1f} pp |")
    survivors = {(condition, seed): {r["personality"] for r in passengers
                 if r["condition"] == condition and r["seed"] == seed and r["safe"]}
                 for condition in ("Baseline", "Shorter deadline", "Delayed boarding") for seed in SEEDS}
    report.extend(["", "Every world filled its lifeboat seats. The following conditions kept the same survivor "
                   "count as baseline but changed which personalities survived:", ""])
    for condition in ("Shorter deadline", "Delayed boarding"):
        changed = sum(survivors[condition, seed] != survivors["Baseline", seed] for seed in SEEDS)
        report.append(f"- {condition} changed the survivor mix in {changed} of {len(SEEDS)} matched worlds.")
    report.extend(["", "## Baseline personalities", "",
                   "| Personality | Safe / assigned | Mean peak stress | MOVE / agent | HELP / agent | WAIT / agent |",
                   "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in sorted((r for r in breakdown if r["condition"] == "Baseline"), key=lambda r: -r["rate"]):
        report.append(f"| {row['personality'].replace('_', ' ')} | {row['safe']}/{row['assigned']} | "
                      f"{row['mean_peak_stress']:.2f} | {row['mean_move']:.2f} | {row['mean_help']:.2f} | {row['mean_wait']:.2f} |")
    report.extend(["", "Each baseline count is based on 20 worlds. Passengers share each world’s queues and seats. "
                   "Treat the table as descriptive, and avoid ranking tied or nearby estimates as distinct effects. "
                   "The crowd-size condition also changes composition and placement. The results describe fictional "
                   "profiles under the configured simulator rules.", ""])
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    run(parser.parse_args().output_dir)
