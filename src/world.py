"""Abstract evacuation world, state objects, partition-safe initialization, and local observation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import yaml

from src.policy import ALL_ACTIONS, PerceivedState
from src.traits import TraitProfile, _validate_finite_float, _validate_unit_float

VALID_NODE_TYPES = {"cabin_area", "transit", "assembly", "rescue_access"}
VALID_BOARDING_POLICIES = {"random", "fifo", "priority_first"}
VALID_CONFRONTATION_OUTCOMES = {"delay_other", "block_self", "delay_both", "fatal_escalation"}


def _validate_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class AgentSpec:
    """Label-free, real-name-free agent input specification."""

    agent_id: str
    initial_node: str
    mobility: float = 1.0
    kin_links: tuple[str, ...] = ()
    partition_id: str = "default"
    priority_tier: float = 0.0
    known_kin_nodes: tuple[tuple[str, str], ...] = ()


@dataclass
class AgentState:
    """Mutable per-agent state inside a single world replicate."""

    id: str
    node: str
    stress: float
    mobility: float
    profile_id: str
    profile: TraitProfile
    kin_links: tuple[str, ...]
    partition_id: str
    priority_tier: float
    known_kin_nodes: dict[str, str] = field(default_factory=dict)
    tick: int = 0
    status: str = "active"  # "active", "safe", "not_safe"
    action_cooldown: int = 0
    board_blocked_ticks: int = 0
    cumulative_hazard: float = 0.0
    time_to_safe: int | None = None
    terminal_reason: str | None = None
    action_counts: dict[str, int] = field(default_factory=lambda: {a: 0 for a in ALL_ACTIONS})
    help_given: int = 0
    help_received: int = 0
    confrontations_initiated: int = 0
    confrontations_received: int = 0
    boarded_pool_id: str | None = None

    @property
    def terminal(self) -> bool:
        return self.status in {"safe", "not_safe"}


@dataclass
class RescuePool:
    """Rescue resource pool at a rescue_access node."""

    id: str
    node: str
    capacity: int
    remaining: int
    open_tick: int
    close_tick: int
    boarding_policy: str = "random"

    def is_open(self, tick: int) -> bool:
        return self.open_tick <= tick <= self.close_tick and self.remaining > 0


@dataclass
class WorldState:
    """Mutable abstract world state (fixed baseline geometry; world_rng reserved)."""

    scenario_id: str
    tick: int
    horizon_ticks: int
    graph: nx.DiGraph
    edge_throughput: dict[tuple[str, str], int]
    edge_delay: dict[tuple[str, str], int]
    hazard_per_node: dict[str, float]
    guidance_signals: dict[str, float]
    background_crowd: dict[str, float]
    occupancy: dict[str, int]
    rescue_pools: dict[str, RescuePool]
    rescue_nodes: tuple[str, ...]


@dataclass(frozen=True)
class WorldSnapshot:
    """Immutable tick snapshot used for synchronous observation and intent resolution."""

    tick: int
    hazard_per_node: dict[str, float]
    guidance_signals: dict[str, float]
    background_crowd: dict[str, float]
    occupancy: dict[str, int]
    agent_nodes: dict[str, str]
    agent_active: dict[str, bool]
    agent_cooldowns: dict[str, int]
    pool_remaining: dict[str, int]
    pool_open: dict[str, bool]


def load_scenario_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate scenario YAML configuration before execution."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Scenario config at {path} must be a mapping.")
    if cfg.get("schema_version") != "0.1":
        raise ValueError(f"Unsupported scenario schema_version: {cfg.get('schema_version')!r}")
    _validate_nonneg_int(cfg.get("seed"), "scenario.seed")
    horizon = cfg.get("horizon_ticks")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"scenario.horizon_ticks must be >= 1, got {horizon!r}")

    graph_cfg = cfg.get("graph", {})
    nodes = graph_cfg.get("nodes", {})
    if not isinstance(nodes, dict) or not nodes:
        raise ValueError("graph.nodes must be a non-empty mapping.")
    for nid, nspec in nodes.items():
        if not isinstance(nspec, dict) or nspec.get("type") not in VALID_NODE_TYPES:
            raise ValueError(f"Node {nid!r} has invalid type {nspec!r}")
        _validate_unit_float(nspec.get("base_hazard", 0.0), f"node.{nid}.base_hazard")
        _validate_unit_float(nspec.get("guidance", 0.0), f"node.{nid}.guidance")
        _validate_unit_float(nspec.get("initial_crowd", 0.0), f"node.{nid}.initial_crowd")

    edges = graph_cfg.get("edges", [])
    if not isinstance(edges, list):
        raise ValueError("graph.edges must be a list.")
    seen_edges: set[tuple[str, str]] = set()
    for idx, espec in enumerate(edges):
        if not isinstance(espec, dict):
            raise ValueError(f"Edge {idx} must be a mapping.")
        u, v = espec.get("from"), espec.get("to")
        if u not in nodes or v not in nodes:
            raise ValueError(f"Edge {idx} references unknown node: {espec!r}")
        if u == v:
            raise ValueError(f"Edge {idx} cannot be a self-loop ({u!r}).")
        tp = espec.get("throughput")
        dl = espec.get("base_delay")
        if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
            raise ValueError(f"Edge {idx} throughput must be >= 1, got {tp!r}")
        if isinstance(dl, bool) or not isinstance(dl, int) or dl < 1:
            raise ValueError(f"Edge {idx} base_delay must be >= 1, got {dl!r}")
        bidir = espec.get("bidirectional", True)
        if not isinstance(bidir, bool):
            raise ValueError(f"Edge {idx} bidirectional must be a bool.")
        if (u, v) in seen_edges or (bidir and (v, u) in seen_edges):
            raise ValueError(f"Duplicate edge detected at index {idx}: {u!r} -> {v!r}")
        seen_edges.add((u, v))
        if bidir:
            seen_edges.add((v, u))

    pools = cfg.get("rescue_pools", [])
    if not isinstance(pools, list) or not pools:
        raise ValueError("rescue_pools must be a non-empty list.")
    seen_pool_ids: set[str] = set()
    for pspec in pools:
        if not isinstance(pspec, dict) or not pspec.get("id"):
            raise ValueError(f"RescuePool must have a non-empty id: {pspec!r}")
        pid = str(pspec["id"])
        if pid in seen_pool_ids:
            raise ValueError(f"Duplicate rescue_pool id: {pid!r}")
        seen_pool_ids.add(pid)
        if pspec.get("node") not in nodes:
            raise ValueError(f"RescuePool {pid!r} references unknown node {pspec.get('node')!r}")
        if "capacity" in pspec:
            _validate_nonneg_int(pspec["capacity"], f"pool.{pid}.capacity")
        else:
            _validate_unit_float(pspec.get("capacity_fraction", 0.5), f"pool.{pid}.capacity_fraction")
            _validate_nonneg_int(pspec.get("min_capacity", 0), f"pool.{pid}.min_capacity")
        ot = _validate_nonneg_int(pspec.get("open_tick", 0), f"pool.{pid}.open_tick")
        ct = _validate_nonneg_int(pspec.get("close_tick", horizon), f"pool.{pid}.close_tick")
        if ct < ot:
            raise ValueError(f"RescuePool {pid!r} has invalid window [{ot}, {ct}].")
        if pspec.get("boarding_policy", "random") not in VALID_BOARDING_POLICIES:
            raise ValueError(f"RescuePool {pid!r} invalid boarding_policy {pspec.get('boarding_policy')!r}")

    haz = cfg.get("hazard", {})
    if not isinstance(haz, dict):
        raise ValueError("hazard must be a mapping.")
    _validate_nonneg_int(haz.get("ramp_onset_tick", 20), "hazard.ramp_onset_tick")
    ramp_rate = _validate_finite_float(haz.get("ramp_rate_per_tick", 0.0), "hazard.ramp_rate_per_tick")
    if ramp_rate < 0.0:
        raise ValueError("hazard.ramp_rate_per_tick must be >= 0.")
    max_haz = _validate_finite_float(haz.get("max_cumulative_hazard", 1.5), "hazard.max_cumulative_hazard")
    if max_haz <= 0.0:
        raise ValueError("hazard.max_cumulative_hazard must be > 0.")

    assist = cfg.get("assistance", {})
    if not isinstance(assist, dict):
        raise ValueError("assistance must be a mapping.")
    _validate_nonneg_int(assist.get("help_delay_reduction", 1), "assistance.help_delay_reduction")

    ec = cfg.get("extended_consequences", {})
    if not isinstance(ec, dict):
        raise ValueError("extended_consequences must be a mapping.")
    if not isinstance(ec.get("confrontation_enabled", True), bool):
        raise ValueError("extended_consequences.confrontation_enabled must be bool.")
    _validate_finite_float(ec.get("cost_imposition_priority_bonus", 0.25), "extended_consequences.cost_imposition_priority_bonus")
    _validate_finite_float(ec.get("rule_disregard_priority_bonus", 0.25), "extended_consequences.rule_disregard_priority_bonus")
    _validate_nonneg_int(ec.get("confrontation_delay_ticks", 2), "extended_consequences.confrontation_delay_ticks")
    _validate_nonneg_int(ec.get("confrontation_block_ticks", 1), "extended_consequences.confrontation_block_ticks")

    probs = ec.get("confrontation_probs", {"delay_other": 1.0})
    if not isinstance(probs, dict) or not probs:
        raise ValueError("extended_consequences.confrontation_probs must be non-empty.")
    unknown_outcomes = set(probs.keys()) - VALID_CONFRONTATION_OUTCOMES
    if unknown_outcomes:
        raise ValueError(f"Unknown confrontation outcome(s): {sorted(unknown_outcomes)}")
    p_vals = [_validate_unit_float(v, f"confrontation_probs.{k}") for k, v in probs.items()]
    if abs(sum(p_vals) - 1.0) > 1e-6:
        raise ValueError(f"confrontation_probs must sum to 1.0, got {sum(p_vals)}")

    return cfg


def initialize_world(
    scenario_cfg: dict[str, Any],
    n_agents: int,
    world_rng: np.random.Generator,
) -> WorldState:
    """Initialize fixed-topology WorldState from validated scenario config (world_rng reserved)."""
    _ = world_rng
    g = nx.DiGraph()
    hazard_per_node: dict[str, float] = {}
    guidance_signals: dict[str, float] = {}
    background_crowd: dict[str, float] = {}
    occupancy: dict[str, int] = {}
    rescue_nodes: list[str] = []

    for nid, nspec in scenario_cfg["graph"]["nodes"].items():
        g.add_node(nid, type=nspec["type"])
        hazard_per_node[nid] = float(nspec.get("base_hazard", 0.0))
        guidance_signals[nid] = float(nspec.get("guidance", 0.0))
        background_crowd[nid] = float(nspec.get("initial_crowd", 0.0))
        occupancy[nid] = 0
        if nspec["type"] == "rescue_access":
            rescue_nodes.append(nid)

    edge_throughput: dict[tuple[str, str], int] = {}
    edge_delay: dict[tuple[str, str], int] = {}
    for espec in scenario_cfg["graph"]["edges"]:
        u, v = espec["from"], espec["to"]
        tp = int(espec["throughput"])
        dl = int(espec["base_delay"])
        g.add_edge(u, v)
        edge_throughput[(u, v)] = tp
        edge_delay[(u, v)] = dl
        if espec.get("bidirectional", True):
            g.add_edge(v, u)
            edge_throughput[(v, u)] = tp
            edge_delay[(v, u)] = dl

    rescue_pools: dict[str, RescuePool] = {}
    for pspec in scenario_cfg["rescue_pools"]:
        pid = str(pspec["id"])
        if "capacity" in pspec:
            cap = int(pspec["capacity"])
        else:
            frac = float(pspec["capacity_fraction"])
            min_cap = int(pspec.get("min_capacity", 0))
            cap = int(round(frac * n_agents))
            if frac > 0.0:
                cap = max(min_cap, cap)
        rescue_pools[pid] = RescuePool(
            id=pid,
            node=str(pspec["node"]),
            capacity=cap,
            remaining=cap,
            open_tick=int(pspec.get("open_tick", 0)),
            close_tick=int(pspec.get("close_tick", scenario_cfg["horizon_ticks"])),
            boarding_policy=str(pspec.get("boarding_policy", "random")),
        )

    return WorldState(
        scenario_id=str(scenario_cfg["scenario_id"]),
        tick=0,
        horizon_ticks=int(scenario_cfg["horizon_ticks"]),
        graph=g,
        edge_throughput=edge_throughput,
        edge_delay=edge_delay,
        hazard_per_node=hazard_per_node,
        guidance_signals=guidance_signals,
        background_crowd=background_crowd,
        occupancy=occupancy,
        rescue_pools=rescue_pools,
        rescue_nodes=tuple(sorted(rescue_nodes)),
    )


def validate_partition_isolation(
    agent_specs: list[AgentSpec],
    allow_mixed_partitions: bool = False,
) -> None:
    """Reject mixed-partition inputs before profiles or world outcomes are produced."""
    if not agent_specs:
        raise ValueError("agent_specs must not be empty.")
    partitions = {s.partition_id for s in agent_specs}
    if not allow_mixed_partitions and len(partitions) > 1:
        raise ValueError(
            f"Mixed partition_id values rejected in predictive world: {sorted(partitions)}"
        )


def initialize_agents(
    agent_specs: list[AgentSpec],
    profiles: dict[str, TraitProfile],
    world: WorldState,
    policy_cfg: dict[str, Any],
    allow_mixed_partitions: bool = False,
) -> list[AgentState]:
    """Validate partition-scoped agent specs and instantiate canonically ordered AgentStates."""
    validate_partition_isolation(agent_specs, allow_mixed_partitions=allow_mixed_partitions)

    spec_by_id: dict[str, AgentSpec] = {}
    for spec in agent_specs:
        if spec.agent_id in spec_by_id:
            raise ValueError(f"Duplicate agent_id: {spec.agent_id!r}")
        if spec.initial_node not in world.graph:
            raise ValueError(f"Agent {spec.agent_id!r} initial_node {spec.initial_node!r} not in world graph.")
        if isinstance(spec.mobility, bool) or not np.isfinite(spec.mobility) or not (0.0 < spec.mobility <= 1.0):
            raise ValueError(f"Agent {spec.agent_id!r} mobility must be in (0, 1], got {spec.mobility!r}")
        if spec.agent_id not in profiles:
            raise ValueError(f"Missing TraitProfile for agent_id {spec.agent_id!r}")
        spec_by_id[spec.agent_id] = spec

    # Validate kin_links: no self-links, no unknown IDs, no cross-partition links.
    for spec in agent_specs:
        for other_id in spec.kin_links:
            if other_id == spec.agent_id:
                raise ValueError(f"Agent {spec.agent_id!r} has self-referential kin_link.")
            if other_id not in spec_by_id:
                raise ValueError(f"Agent {spec.agent_id!r} has unknown kin_link {other_id!r}.")
            if spec.partition_id != spec_by_id[other_id].partition_id:
                raise ValueError(
                    f"Cross-partition kin_link rejected: {spec.agent_id!r} ({spec.partition_id!r}) "
                    f"-> {other_id!r} ({spec_by_id[other_id].partition_id!r})."
                )

    init_stress = float(policy_cfg["policy"].get("initial_stress", 0.2))
    agents: list[AgentState] = []
    for agent_id in sorted(spec_by_id.keys()):
        spec = spec_by_id[agent_id]
        world.occupancy[spec.initial_node] += 1
        agents.append(
            AgentState(
                id=spec.agent_id,
                node=spec.initial_node,
                stress=init_stress,
                mobility=float(spec.mobility),
                profile_id=profiles[spec.agent_id].profile_id,
                profile=profiles[spec.agent_id],
                kin_links=tuple(sorted(spec.kin_links)),
                partition_id=spec.partition_id,
                priority_tier=float(spec.priority_tier),
                known_kin_nodes=dict(spec.known_kin_nodes),
            )
        )
    return agents


def observable_kin_targets(
    world: WorldState,
    agent: AgentState,
    snapshot: WorldSnapshot,
    scenario_cfg: dict[str, Any],
) -> dict[str, str]:
    """Return {kin_id: target_node} only for separated active kin whose location is observable or explicitly known."""
    src = snapshot.agent_nodes[agent.id]
    kin_cfg = scenario_cfg.get("kin_observation", {})
    distant_known = bool(kin_cfg.get("distant_kin_known", False))
    adj_observable = bool(kin_cfg.get("adjacent_kin_observable", False))
    neighbors = set(world.graph.successors(src))

    targets: dict[str, str] = {}
    for kid in agent.kin_links:
        if not snapshot.agent_active.get(kid, False):
            continue
        actual_node = snapshot.agent_nodes[kid]
        if actual_node == src:
            continue
        if distant_known and nx.has_path(world.graph, src, actual_node):
            targets[kid] = actual_node
        elif adj_observable and actual_node in neighbors:
            targets[kid] = actual_node
        elif kid in agent.known_kin_nodes:
            known_node = agent.known_kin_nodes[kid]
            if known_node != src and known_node in world.graph and nx.has_path(world.graph, src, known_node):
                targets[kid] = known_node
    return targets


def build_snapshot(world: WorldState, agents: list[AgentState]) -> WorldSnapshot:
    """Create an immutable tick snapshot for synchronous observation and resolution."""
    return WorldSnapshot(
        tick=world.tick,
        hazard_per_node=dict(world.hazard_per_node),
        guidance_signals=dict(world.guidance_signals),
        background_crowd=dict(world.background_crowd),
        occupancy=dict(world.occupancy),
        agent_nodes={a.id: a.node for a in agents},
        agent_active={a.id: not a.terminal for a in agents},
        agent_cooldowns={a.id: a.action_cooldown for a in agents},
        pool_remaining={pid: pool.remaining for pid, pool in world.rescue_pools.items()},
        pool_open={pid: pool.is_open(world.tick) for pid, pool in world.rescue_pools.items()},
    )


def observe_local(
    world: WorldState,
    agents: list[AgentState],
    snapshot: WorldSnapshot,
    scenario_cfg: dict[str, Any],
    policy_cfg: dict[str, Any],
    *,
    deadline_pressure: float = 0.0,
) -> tuple[dict[str, PerceivedState], dict[str, dict[str, bool]]]:
    """Compute local PerceivedState and explicit feasible_mask for each active agent."""
    n_total = max(1, len(agents))
    ext_enabled = bool(policy_cfg["policy"].get("extensions_enabled", False))
    allow_conf = bool(policy_cfg["policy"].get("allow_confrontation", True))
    scen_conf = bool(scenario_cfg.get("extended_consequences", {}).get("confrontation_enabled", True))

    states: dict[str, PerceivedState] = {}
    masks: dict[str, dict[str, bool]] = {}

    active_by_node: dict[str, list[str]] = {}
    delayed_count_by_node: dict[str, int] = {}
    for aid, active in snapshot.agent_active.items():
        if active:
            nd = snapshot.agent_nodes[aid]
            active_by_node.setdefault(nd, []).append(aid)
            if snapshot.agent_cooldowns[aid] > 0:
                delayed_count_by_node[nd] = delayed_count_by_node.get(nd, 0) + 1

    for agent in agents:
        if agent.terminal:
            continue
        node = snapshot.agent_nodes[agent.id]
        threat = float(np.clip(snapshot.hazard_per_node[node] * 25.0, 0.0, 1.0))
        guidance = float(np.clip(snapshot.guidance_signals[node], 0.0, 1.0))
        ambiguity = float(np.clip(1.0 - guidance, 0.0, 1.0))
        threat += (1.0 - threat) * 0.55 * deadline_pressure
        ambiguity += (1.0 - ambiguity) * 0.35 * deadline_pressure

        node_active = active_by_node.get(node, ())
        n_coloc = max(0, len(node_active) - 1)
        agent_crowd = float(np.clip(n_coloc / max(2.0, n_total * 0.5), 0.0, 1.0))
        bg_crowd = float(np.clip(snapshot.background_crowd.get(node, 0.0), 0.0, 1.0))
        crowd_cue = float(np.clip(0.5 * bg_crowd + 0.5 * agent_crowd, 0.0, 1.0))

        if n_coloc > 0:
            self_delayed = 1 if snapshot.agent_cooldowns[agent.id] > 0 else 0
            n_delayed_other = max(0, delayed_count_by_node.get(node, 0) - self_delayed)
            nearby_need = float(np.clip(n_delayed_other / n_coloc, 0.0, 1.0))
        else:
            nearby_need = 0.0

        # REUNITE targets only separated active kin whose location is observable or explicitly known
        out_edges = list(world.graph.successors(node))
        known_kin = observable_kin_targets(world, agent, snapshot, scenario_cfg)
        kin_sep = 1.0 if known_kin else 0.0

        has_open_pool_here = any(
            pool.node == node and snapshot.pool_open[pid]
            for pid, pool in world.rescue_pools.items()
        )
        perceived_access = 1.0 if has_open_pool_here else (0.5 if out_edges else 0.0)

        states[agent.id] = PerceivedState(
            threat=threat,
            ambiguity=ambiguity,
            visible_guidance=guidance,
            crowd_cue=crowd_cue,
            kin_separation=kin_sep,
            nearby_need=nearby_need,
            perceived_access=perceived_access,
            stress=agent.stress,
        )

        can_act = agent.action_cooldown == 0
        follow_weighted_positive = (agent.profile.AC * guidance > 0.0) or (agent.profile.CC * crowd_cue > 0.0)
        masks[agent.id] = {
            "MOVE": bool(can_act and len(out_edges) > 0),
            "FOLLOW": bool(can_act and len(out_edges) > 0 and follow_weighted_positive),
            "REUNITE": bool(can_act and len(out_edges) > 0 and len(known_kin) > 0),
            "HELP": bool(can_act and n_coloc > 0),
            "WAIT": True,
            "BOARD": bool(can_act and agent.board_blocked_ticks == 0 and has_open_pool_here),
            "CONFRONT": bool(
                can_act
                and ext_enabled
                and allow_conf
                and scen_conf
                and agent.profile.threat_escalation > 0.0
                and n_coloc > 0
                and threat > 0.0
            ),
        }

    return states, masks
