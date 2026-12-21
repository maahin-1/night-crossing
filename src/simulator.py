"""Seeded synchronous simulation runner and JSON-compatible trace/outcome exporter (Package 3)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.policy import ALL_ACTIONS, DecisionPolicy, DecisionResult, LocalSystem1Policy, update_stress
from src.traits import TraitProfile, load_policy_config, sample_profile
from src.world import (
    AgentSpec,
    AgentState,
    WorldSnapshot,
    WorldState,
    build_snapshot,
    initialize_agents,
    initialize_world,
    load_scenario_config,
    observable_kin_targets,
    observe_local,
    validate_partition_isolation,
)


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _derive_replicate_streams(base_seed: int, replicate_idx: int) -> dict[str, np.random.Generator]:
    ss = np.random.SeedSequence([int(base_seed), int(replicate_idx)])
    names = ("world", "profile", "decision", "contention")
    children = ss.spawn(len(names))
    return {name: np.random.default_rng(child) for name, child in zip(names, children)}


def validate_decision_result(result: DecisionResult, feasible_mask: dict[str, bool]) -> None:
    """Validate policy output strictly at the simulator application boundary."""
    if result.action not in ALL_ACTIONS:
        raise ValueError(f"Policy returned unknown action: {result.action!r}")
    if not feasible_mask.get(result.action, False):
        raise ValueError(f"Policy selected infeasible action: {result.action!r}")

    expected_keys = set(ALL_ACTIONS)
    if set(result.logits.keys()) != expected_keys:
        raise ValueError(f"Policy logits keys mismatch: {sorted(result.logits.keys())}")
    if set(result.probabilities.keys()) != expected_keys:
        raise ValueError(f"Policy probabilities keys mismatch: {sorted(result.probabilities.keys())}")

    for act in ALL_ACTIONS:
        prob = result.probabilities[act]
        logit = result.logits[act]
        if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not np.isfinite(prob) or not (0.0 <= prob <= 1.0):
            raise ValueError(f"Invalid probability for {act!r}: {prob!r}")
        if not feasible_mask.get(act, False) and prob > 0.0:
            raise ValueError(f"Infeasible action {act!r} received positive probability {prob!r}.")
        if not feasible_mask.get(act, False) and not (math.isinf(logit) and logit < 0):
            raise ValueError(f"Infeasible action {act!r} must have canonical -inf logit, got {logit!r}.")

    if result.probabilities[result.action] <= 0.0:
        raise ValueError(f"Selected action {result.action!r} has zero probability.")
    if not math.isfinite(result.logits[result.action]):
        raise ValueError(f"Selected action {result.action!r} must have finite logit.")

    total_prob = sum(float(result.probabilities[a]) for a in ALL_ACTIONS)
    if abs(total_prob - 1.0) > 1e-6:
        raise ValueError(f"Policy probabilities do not sum to 1.0: sum={total_prob}")

    if result.action == "FOLLOW":
        if result.follow_source not in {"crew", "crowd"}:
            raise ValueError(f"FOLLOW action requires follow_source in {{'crew', 'crowd'}}, got {result.follow_source!r}")
    elif result.follow_source is not None:
        raise ValueError(f"Non-FOLLOW action {result.action!r} must have follow_source=None, got {result.follow_source!r}")

    intents = result.active_terms.get("intents")
    if not isinstance(intents, dict):
        raise ValueError("active_terms['intents'] must be a dict.")
    for flag_name in ("impose_cost_intent", "rule_disregard_intent", "confront_intent"):
        if flag_name not in intents or not isinstance(intents[flag_name], bool):
            raise ValueError(f"active_terms['intents'][{flag_name!r}] must be a bool.")
    if intents["confront_intent"] and result.action != "CONFRONT":
        raise ValueError("confront_intent=True is only valid for selected action CONFRONT.")
    if (intents["impose_cost_intent"] or intents["rule_disregard_intent"]) and result.action != "BOARD":
        raise ValueError("impose_cost_intent and rule_disregard_intent are only valid for selected action BOARD.")


def _serialize_logits(logits: dict[str, float]) -> dict[str, float | None]:
    return {k: (None if not math.isfinite(v) else round(float(v), 6)) for k, v in logits.items()}


def _shortest_next_hop(graph: nx.DiGraph, src: str, targets: list[str]) -> str | None:
    best_dist = float("inf")
    best_hop: str | None = None
    for tgt in sorted(targets):
        if tgt == src:
            continue
        try:
            path = nx.shortest_path(graph, src, tgt)
            if len(path) >= 2 and (len(path) - 1) < best_dist:
                best_dist = len(path) - 1
                best_hop = path[1]
        except nx.NetworkXNoPath:
            continue
    return best_hop


def _choose_move_target(
    agent: AgentState,
    action: str,
    follow_source: str | None,
    world: WorldState,
    snapshot: WorldSnapshot,
    scenario_cfg: dict[str, Any],
) -> str | None:
    src = snapshot.agent_nodes[agent.id]
    neighbors = sorted(world.graph.successors(src))
    if not neighbors:
        return None

    if action == "REUNITE":
        sep_kin_nodes = list(observable_kin_targets(world, agent, snapshot, scenario_cfg).values())
        hop = _shortest_next_hop(world.graph, src, sep_kin_nodes)
        if hop is not None:
            return hop

    if action == "FOLLOW":
        if follow_source == "crowd":
            return max(neighbors, key=lambda n: (snapshot.occupancy.get(n, 0), -ord(n[0]), n))
        hop = _shortest_next_hop(world.graph, src, list(world.rescue_nodes))
        if hop is not None:
            return hop
        return max(neighbors, key=lambda n: (snapshot.guidance_signals.get(n, 0.0), n))

    hop = _shortest_next_hop(world.graph, src, list(world.rescue_nodes))
    return hop if hop is not None else neighbors[0]


class SimulationEngine:
    """Incremental tick-by-tick simulation engine shared by research runs and the Package 6 game."""

    def __init__(
        self,
        replicate_idx: int,
        agent_specs: list[AgentSpec],
        scenario_cfg: dict[str, Any],
        policy_cfg: dict[str, Any],
        policy: DecisionPolicy | None = None,
        profile_overrides: dict[str, dict[str, float]] | None = None,
        profiles_override: dict[str, TraitProfile] | None = None,
        profile_mixture: str | dict[str, float] | None = None,
        record_trace: bool = True,
        allow_mixed_partitions: bool = False,
        *,
        independent_decisions: bool = False,
        deadline_pressure: bool = False,
    ) -> None:
        validate_partition_isolation(agent_specs, allow_mixed_partitions=allow_mixed_partitions)
        self.replicate_idx = replicate_idx
        self.scenario_cfg = scenario_cfg
        self.policy_cfg = policy_cfg
        self.pol: DecisionPolicy = policy if policy is not None else LocalSystem1Policy()
        self.record_trace = record_trace

        base_seed = int(scenario_cfg["seed"])
        self.streams = _derive_replicate_streams(base_seed, replicate_idx)
        self.agent_decision_streams = {
            spec.agent_id: np.random.default_rng(
                np.random.SeedSequence([base_seed, replicate_idx, 4, *spec.agent_id.encode()])
            )
            for spec in agent_specs
        } if independent_decisions else {}
        self.deadline_pressure_enabled = deadline_pressure
        self.world = initialize_world(scenario_cfg, len(agent_specs), self.streams["world"])

        if profiles_override is not None:
            profiles = dict(profiles_override)
        else:
            profiles = {}
            ext_enabled = bool(policy_cfg["policy"].get("extensions_enabled", False))
            for spec in sorted(agent_specs, key=lambda s: s.agent_id):
                ov = (profile_overrides or {}).get(spec.agent_id)
                profiles[spec.agent_id] = sample_profile(
                    rng=self.streams["profile"],
                    config=policy_cfg,
                    mixture=profile_mixture,
                    overrides=ov,
                    profile_id=f"rep{replicate_idx}_{spec.agent_id}",
                    include_extensions=ext_enabled,
                )

        self.agents = initialize_agents(
            agent_specs,
            profiles,
            self.world,
            policy_cfg,
            allow_mixed_partitions=allow_mixed_partitions,
        )
        self.agent_by_id = {a.id: a for a in self.agents}
        self.horizon = self.world.horizon_ticks
        self.current_tick = 0
        self.finished = False
        self.trace_events: list[dict[str, Any]] = []
        self.confrontation_events = 0

        haz_cfg = scenario_cfg["hazard"]
        self.ramp_onset = int(haz_cfg.get("ramp_onset_tick", 20))
        self.ramp_rate = float(haz_cfg.get("ramp_rate_per_tick", 0.0025))
        self.max_cum_haz = float(haz_cfg.get("max_cumulative_hazard", 1.5))
        self.help_red = int(scenario_cfg.get("assistance", {}).get("help_delay_reduction", 1))
        ec_cfg = scenario_cfg.get("extended_consequences", {})
        self.scen_conf_enabled = bool(ec_cfg.get("confrontation_enabled", True))
        self.ci_bonus = float(ec_cfg.get("cost_imposition_priority_bonus", 0.25))
        self.rd_bonus = float(ec_cfg.get("rule_disregard_priority_bonus", 0.25))
        self.conf_delay = int(ec_cfg.get("confrontation_delay_ticks", 2))
        self.conf_block = int(ec_cfg.get("confrontation_block_ticks", 1))
        self.conf_probs_map = ec_cfg.get("confrontation_probs", {"delay_other": 1.0})

    @property
    def deadline_pressure(self) -> float:
        """Quadratic pressure ramp as the live evacuation deadline approaches."""
        return min(1.0, self.current_tick / self.horizon) ** 2 if self.deadline_pressure_enabled else 0.0

    def observe_current_tick(self) -> tuple[WorldSnapshot, list[AgentState], dict[str, Any], dict[str, dict[str, bool]]]:
        """Build immutable snapshot and local observations/masks for active agents at current_tick."""
        self.world.tick = self.current_tick
        snapshot = build_snapshot(self.world, self.agents)
        active_agents = [a for a in self.agents if not a.terminal]
        states, masks = observe_local(
            self.world, self.agents, snapshot, self.scenario_cfg, self.policy_cfg,
            deadline_pressure=self.deadline_pressure,
        )
        return snapshot, active_agents, states, masks

    def _finalize_horizon(self) -> None:
        for agent in self.agents:
            if not agent.terminal:
                agent.status = "not_safe"
                agent.terminal_reason = "horizon"
                agent.tick = self.horizon
                self.world.occupancy[agent.node] -= 1
        self.finished = True

    def step_tick(
        self,
        override_intents: dict[str, DecisionResult] | None = None,
    ) -> dict[str, Any]:
        """Advance the simulation by one synchronous tick, returning per-agent tick resolutions."""
        if self.finished:
            raise RuntimeError("SimulationEngine has already finished; no further ticks allowed.")

        tick = self.current_tick
        if tick >= self.horizon:
            self._finalize_horizon()
            return {"tick": tick, "resolutions": {}, "finished": True}

        snapshot, active_agents, states, masks = self.observe_current_tick()
        if not active_agents:
            self.finished = True
            return {"tick": tick, "resolutions": {}, "finished": True}

        intents: dict[str, DecisionResult] = {}
        overrides = override_intents or {}
        for agent in active_agents:
            if agent.id in overrides:
                res = overrides[agent.id]
            else:
                res = self.pol.decide(
                    profile=agent.profile,
                    perceived_state=states[agent.id],
                    feasible_mask=masks[agent.id],
                    rng=self.agent_decision_streams.get(agent.id, self.streams["decision"]),
                    config=self.policy_cfg,
                )
            validate_decision_result(res, masks[agent.id])
            intents[agent.id] = res
            agent.action_counts[res.action] += 1

        resolutions: dict[str, str] = {a.id: "wait" for a in active_agents}
        just_moved: set[str] = set()
        pending_confront_delay: dict[str, int] = {}
        pending_board_block: dict[str, int] = {}

        # 1. Resolve CONFRONT
        for agent in active_agents:
            res = intents[agent.id]
            if res.action == "CONFRONT" and res.active_terms["intents"]["confront_intent"] and self.scen_conf_enabled:
                node = snapshot.agent_nodes[agent.id]
                targets = [
                    aid
                    for aid, active in snapshot.agent_active.items()
                    if active and aid != agent.id and snapshot.agent_nodes[aid] == node
                ]
                if not targets:
                    resolutions[agent.id] = "confront_no_target"
                    continue
                target_id = str(self.streams["contention"].choice(sorted(targets)))
                target = self.agent_by_id[target_id]
                outcomes_list = list(self.conf_probs_map.keys())
                probs_list = [float(self.conf_probs_map[k]) for k in outcomes_list]
                outcome = str(self.streams["contention"].choice(outcomes_list, p=probs_list))
                agent.confrontations_initiated += 1
                target.confrontations_received += 1
                self.confrontation_events += 1

                if outcome == "delay_other":
                    pending_confront_delay[target_id] = pending_confront_delay.get(target_id, 0) + self.conf_delay
                elif outcome == "block_self":
                    pending_board_block[agent.id] = pending_board_block.get(agent.id, 0) + self.conf_block
                elif outcome == "delay_both":
                    pending_confront_delay[agent.id] = pending_confront_delay.get(agent.id, 0) + self.conf_delay
                    pending_confront_delay[target_id] = pending_confront_delay.get(target_id, 0) + self.conf_delay
                elif outcome == "fatal_escalation":
                    if not target.terminal:
                        target.status = "not_safe"
                        target.terminal_reason = "confrontation_escalation"
                        self.world.occupancy[target.node] -= 1
                resolutions[agent.id] = f"confront:{outcome}->{target_id}"

        # 2. Resolve BOARD across all co-located open pools
        board_requests_by_node: dict[str, list[AgentState]] = {}
        for agent in active_agents:
            if agent.terminal:
                continue
            if intents[agent.id].action == "BOARD":
                node = snapshot.agent_nodes[agent.id]
                board_requests_by_node.setdefault(node, []).append(agent)

        for node, contenders in sorted(board_requests_by_node.items()):
            open_pools = sorted(
                (pool for pid, pool in self.world.rescue_pools.items() if pool.node == node and snapshot.pool_open[pid] and pool.remaining > 0),
                key=lambda p: p.id,
            )
            if not open_pools:
                for c in contenders:
                    resolutions[c.id] = "board_no_open_pool"
                continue

            ref_policy = open_pools[0].boarding_policy
            scored: list[tuple[float, float, str, AgentState]] = []
            for idx, c in enumerate(contenders):
                act_intents = intents[c.id].active_terms["intents"]
                bonus = 0.0
                if act_intents["impose_cost_intent"]:
                    bonus += self.ci_bonus
                if act_intents["rule_disregard_intent"]:
                    bonus += self.rd_bonus

                if ref_policy == "fifo":
                    primary = bonus
                    tie = -float(idx)
                elif ref_policy == "priority_first":
                    primary = c.priority_tier + bonus
                    tie = float(self.streams["contention"].random())
                else:
                    primary = bonus
                    tie = float(self.streams["contention"].random())
                scored.append((primary, tie, c.id, c))

            scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
            pool_idx = 0
            for _, _, _, c in scored:
                if c.terminal:
                    continue
                while pool_idx < len(open_pools) and open_pools[pool_idx].remaining <= 0:
                    pool_idx += 1
                if pool_idx < len(open_pools):
                    pool = open_pools[pool_idx]
                    pool.remaining -= 1
                    self.world.occupancy[c.node] -= 1
                    c.status = "safe"
                    c.time_to_safe = tick + 1
                    c.terminal_reason = "boarded"
                    c.boarded_pool_id = pool.id
                    resolutions[c.id] = f"boarded:{pool.id}"
                else:
                    resolutions[c.id] = f"board_denied_full:{node}"

        # 3. Resolve HELP
        for agent in active_agents:
            if agent.terminal:
                continue
            if intents[agent.id].action == "HELP":
                node = snapshot.agent_nodes[agent.id]
                neighbors = [
                    aid
                    for aid, active in snapshot.agent_active.items()
                    if active and aid != agent.id and snapshot.agent_nodes[aid] == node and not self.agent_by_id[aid].terminal
                ]
                if not neighbors:
                    resolutions[agent.id] = "help_no_neighbor"
                    continue
                delayed = [aid for aid in neighbors if snapshot.agent_cooldowns[aid] > 0]
                pool_list = sorted(delayed if delayed else neighbors)
                helpee_id = str(self.streams["contention"].choice(pool_list))
                helpee = self.agent_by_id[helpee_id]
                helpee.action_cooldown = max(0, helpee.action_cooldown - self.help_red)
                agent.help_given += 1
                helpee.help_received += 1
                resolutions[agent.id] = f"helped:{helpee_id}"

        # 4. Resolve MOVE / FOLLOW / REUNITE against edge throughput
        edge_requests: dict[tuple[str, str], list[AgentState]] = {}
        for agent in active_agents:
            if agent.terminal:
                continue
            res = intents[agent.id]
            if res.action in {"MOVE", "FOLLOW", "REUNITE"}:
                target_node = _choose_move_target(agent, res.action, res.follow_source, self.world, snapshot, self.scenario_cfg)
                if target_node is None:
                    resolutions[agent.id] = "move_no_edge"
                else:
                    edge_requests.setdefault((snapshot.agent_nodes[agent.id], target_node), []).append(agent)

        for edge, movers in sorted(edge_requests.items()):
            cap = self.world.edge_throughput[edge]
            base_delay = self.world.edge_delay[edge]
            order = list(range(len(movers)))
            self.streams["contention"].shuffle(order)
            for slot_idx, m_idx in enumerate(order):
                mover = movers[m_idx]
                if slot_idx < cap:
                    self.world.occupancy[edge[0]] -= 1
                    self.world.occupancy[edge[1]] += 1
                    mover.node = edge[1]
                    delay = max(1, int(math.ceil(base_delay / mover.mobility)))
                    mover.action_cooldown = max(0, delay - 1)
                    just_moved.add(mover.id)
                    resolutions[mover.id] = f"moved:{edge[0]}->{edge[1]}"
                else:
                    resolutions[mover.id] = f"move_congested:{edge[0]}->{edge[1]}"

        # 5. Update hazards, stress, cooldowns, pending confrontation delays/blocks, and hazard termination
        if tick >= self.ramp_onset:
            for nid in self.world.hazard_per_node:
                self.world.hazard_per_node[nid] = float(min(1.0, self.world.hazard_per_node[nid] + self.ramp_rate))

        for agent in active_agents:
            if agent.terminal:
                continue
            if agent.id not in just_moved and agent.action_cooldown > 0:
                agent.action_cooldown -= 1
            if agent.board_blocked_ticks > 0:
                agent.board_blocked_ticks -= 1

            if agent.id in pending_confront_delay:
                agent.action_cooldown += pending_confront_delay[agent.id]
            if agent.id in pending_board_block:
                agent.board_blocked_ticks += pending_board_block[agent.id]

            agent.cumulative_hazard += self.world.hazard_per_node[agent.node]
            agent.stress = update_stress(
                stress=agent.stress,
                threat=states[agent.id].threat,
                ambiguity=states[agent.id].ambiguity,
                stress_tolerance=agent.profile.ST,
                config=self.policy_cfg,
            )
            agent.tick = tick + 1
            if agent.cumulative_hazard >= self.max_cum_haz:
                agent.status = "not_safe"
                agent.terminal_reason = "hazard_exposure"
                self.world.occupancy[agent.node] -= 1

        if self.record_trace:
            for agent in active_agents:
                res = intents[agent.id]
                self.trace_events.append(
                    {
                        "replicate": self.replicate_idx,
                        "tick": tick,
                        "agent_id": agent.id,
                        "node_before": snapshot.agent_nodes[agent.id],
                        "node_after": agent.node,
                        "intent": res.action,
                        "follow_source": res.follow_source,
                        "intents_flags": dict(res.active_terms["intents"]),
                        "logits": _serialize_logits(res.logits),
                        "probabilities": {k: round(float(v), 6) for k, v in res.probabilities.items()},
                        "resolution": resolutions[agent.id],
                        "cooldown_after": agent.action_cooldown,
                        "board_blocked_after": agent.board_blocked_ticks,
                        "status_after": agent.status,
                        "terminal_reason": agent.terminal_reason,
                    }
                )

        self.current_tick += 1
        if all(a.terminal for a in self.agents):
            self.finished = True
        elif self.current_tick >= self.horizon:
            self._finalize_horizon()

        return {"tick": tick, "resolutions": resolutions, "finished": self.finished}

    def summary(self) -> dict[str, Any]:
        """Return outcomes, group_outcomes, pool_utilization, and trace matching run_replicate."""
        outcome_rows = []
        for a in self.agents:
            row = {
                "replicate": self.replicate_idx,
                "agent_id": a.id,
                "partition_id": a.partition_id,
                "profile_id": a.profile_id,
                "archetype": a.profile.archetype,
                "status": a.status,
                "safe": int(a.status == "safe"),
                "time_to_safe": a.time_to_safe,
                "terminal_reason": a.terminal_reason,
                "boarded_pool_id": a.boarded_pool_id,
                "cumulative_hazard": round(float(a.cumulative_hazard), 6),
                "help_given": a.help_given,
                "help_received": a.help_received,
                "confrontations_initiated": a.confrontations_initiated,
                "confrontations_received": a.confrontations_received,
            }
            for act in ALL_ACTIONS:
                row[f"count_{act}"] = a.action_counts[act]
            outcome_rows.append(row)

        kin_graph = nx.Graph()
        for a in self.agents:
            if a.kin_links:
                kin_graph.add_node(a.id)
                for kid in a.kin_links:
                    kin_graph.add_edge(a.id, kid)

        kin_components = sorted(
            (sorted(comp) for comp in nx.connected_components(kin_graph)),
            key=lambda c: c[0],
        )
        group_outcomes: list[dict[str, Any]] = []
        for comp in kin_components:
            members = [self.agent_by_id[mid] for mid in comp]
            final_nodes = {m.node for m in members}
            final_pools = {m.boarded_pool_id for m in members}
            group_outcomes.append(
                {
                    "replicate": self.replicate_idx,
                    "members": comp,
                    "safe_fraction": float(sum(m.status == "safe" for m in members) / len(members)),
                    "reunited_at_end": len(final_nodes) == 1,
                    "same_final_pool": (len(final_pools) == 1 and None not in final_pools),
                }
            )

        pool_utilization = {}
        for pid, pool in self.world.rescue_pools.items():
            used = pool.capacity - pool.remaining
            pool_utilization[pid] = {
                "capacity": pool.capacity,
                "used": used,
                "remaining": pool.remaining,
                "utilization": float(used / pool.capacity) if pool.capacity > 0 else 0.0,
            }

        return {
            "replicate": self.replicate_idx,
            "outcomes": outcome_rows,
            "group_outcomes": group_outcomes,
            "pool_utilization": pool_utilization,
            "confrontation_events": self.confrontation_events,
            "trace": self.trace_events,
        }


def run_replicate(
    replicate_idx: int,
    agent_specs: list[AgentSpec],
    scenario_cfg: dict[str, Any],
    policy_cfg: dict[str, Any],
    policy: DecisionPolicy | None = None,
    profile_overrides: dict[str, dict[str, float]] | None = None,
    profiles_override: dict[str, TraitProfile] | None = None,
    profile_mixture: str | dict[str, float] | None = None,
    record_trace: bool = True,
    allow_mixed_partitions: bool = False,
) -> dict[str, Any]:
    """Execute one seeded synchronous simulation replicate using SimulationEngine."""
    engine = SimulationEngine(
        replicate_idx=replicate_idx,
        agent_specs=agent_specs,
        scenario_cfg=scenario_cfg,
        policy_cfg=policy_cfg,
        policy=policy,
        profile_overrides=profile_overrides,
        profiles_override=profiles_override,
        profile_mixture=profile_mixture,
        record_trace=record_trace,
        allow_mixed_partitions=allow_mixed_partitions,
    )
    while not engine.finished:
        engine.step_tick()
    return engine.summary()


def build_synthetic_fixture_specs(n_agents: int = 8) -> list[AgentSpec]:
    """Create invented, label-free synthetic agent specs for local smoke runs."""
    nodes = ("cabin_a", "cabin_b", "transit_1")
    specs: list[AgentSpec] = []
    for i in range(n_agents):
        aid = f"agent_{i:02d}"
        kin: tuple[str, ...] = ()
        if i == 0 and n_agents >= 2:
            kin = ("agent_01",)
        elif i == 1:
            kin = ("agent_00",)
        specs.append(
            AgentSpec(
                agent_id=aid,
                initial_node=nodes[i % len(nodes)],
                mobility=1.0 if i % 2 == 0 else 0.75,
                kin_links=kin,
                partition_id="synthetic",
            )
        )
    return specs


def run_simulation(
    scenario_path: str | Path,
    policy_path: str | Path,
    output_dir: str | Path,
    replicates: int = 5,
    n_agents: int = 8,
    profile_mixture: str | dict[str, float] | None = None,
    record_trace: bool = True,
    allow_mixed_partitions: bool = False,
) -> dict[str, Any]:
    """Run multiple replicates, export outcomes, trace, and manifest, and measure runtime."""
    t0 = time.perf_counter()
    scenario_cfg = load_scenario_config(scenario_path)
    policy_cfg = load_policy_config(policy_path)
    agent_specs = build_synthetic_fixture_specs(n_agents=n_agents)

    all_outcomes: list[dict[str, Any]] = []
    all_groups: list[dict[str, Any]] = []
    all_traces: list[dict[str, Any]] = []
    pool_utils: list[dict[str, Any]] = []
    total_confrontations = 0

    for rep in range(replicates):
        res = run_replicate(
            replicate_idx=rep,
            agent_specs=agent_specs,
            scenario_cfg=scenario_cfg,
            policy_cfg=policy_cfg,
            profile_mixture=profile_mixture,
            record_trace=(record_trace and rep == 0),
            allow_mixed_partitions=allow_mixed_partitions,
        )
        all_outcomes.extend(res["outcomes"])
        all_groups.extend(res["group_outcomes"])
        all_traces.extend(res["trace"])
        pool_utils.append(res["pool_utilization"])
        total_confrontations += res["confrontation_events"]

    elapsed = time.perf_counter() - t0
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    outcomes_df = pd.DataFrame(all_outcomes)
    outcomes_path = out_path / "outcomes.csv"
    outcomes_df.to_csv(outcomes_path, index=False)

    trace_path = out_path / "event_trace.json"
    with trace_path.open("w", encoding="utf-8") as f:
        json.dump(all_traces, f, indent=2)

    groups_path = out_path / "group_outcomes.json"
    with groups_path.open("w", encoding="utf-8") as f:
        json.dump(all_groups, f, indent=2)

    reason_counts = outcomes_df["terminal_reason"].value_counts().to_dict()
    mean_safe_rate = float(outcomes_df["safe"].mean())
    total_used = sum(p["used"] for pu in pool_utils for p in pu.values())
    total_cap = sum(p["capacity"] for pu in pool_utils for p in pu.values())

    manifest = {
        "schema_version": "0.1",
        "scenario_id": scenario_cfg["scenario_id"],
        "scenario_path": str(scenario_path),
        "scenario_sha256": compute_sha256(scenario_path),
        "policy_path": str(policy_path),
        "policy_sha256": compute_sha256(policy_path),
        "environment_mode": "fixed_topology_baseline",
        "seed": int(scenario_cfg["seed"]),
        "replicates": int(replicates),
        "n_agents": int(n_agents),
        "horizon_ticks": int(scenario_cfg["horizon_ticks"]),
        "tick_order": [
            "1.build_snapshot",
            "2.observe_local",
            "3.decide_and_validate",
            "4.resolve_confront",
            "5.resolve_board",
            "6.resolve_help",
            "7.resolve_movement",
            "8.update_hazard_stress_and_status",
        ],
        "aggregate_safe_rate": round(mean_safe_rate, 6),
        "aggregate_rescue_utilization": round(float(total_used / total_cap), 6) if total_cap > 0 else 0.0,
        "terminal_reason_counts": {str(k): int(v) for k, v in reason_counts.items()},
        "total_confrontation_events": int(total_confrontations),
        "runtime_seconds": round(float(elapsed), 4),
        "artifact_sizes_bytes": {
            "outcomes.csv": outcomes_path.stat().st_size,
            "event_trace.json": trace_path.stat().st_size,
            "group_outcomes.json": groups_path.stat().st_size,
        },
    }
    with (out_path / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Package 3 abstract Titanic evacuation simulation.")
    parser.add_argument("--scenario", default="configs/scenario_baseline.yaml")
    parser.add_argument("--policy", default="configs/policy.yaml")
    parser.add_argument("--output-dir", default="outputs/sim_demo")
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--n-agents", type=int, default=8)
    parser.add_argument("--mixture", default=None)
    args = parser.parse_args()
    manifest = run_simulation(
        scenario_path=args.scenario,
        policy_path=args.policy,
        output_dir=args.output_dir,
        replicates=args.replicates,
        n_agents=args.n_agents,
        profile_mixture=args.mixture,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
