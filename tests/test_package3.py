"""Review fixtures and invariant tests for Package 3 (abstract world and simulator)."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from src.policy import ALL_ACTIONS, DecisionResult
from src.simulator import run_replicate, run_simulation
from src.traits import TraitProfile, load_policy_config
from src.world import AgentSpec, initialize_agents, initialize_world, load_scenario_config

SCENARIO_CFG_PATH = "configs/scenario_baseline.yaml"
SCENARIO_NO_CONF_PATH = "configs/scenario_no_confrontation.yaml"
POLICY_CFG_PATH = "configs/policy.yaml"


class _ScriptedPolicy:
    """Deterministic scripted policy for testing world mechanics."""

    def __init__(self, action_fn):
        self.action_fn = action_fn

    def decide(self, profile, perceived_state, feasible_mask, rng, config):
        act = self.action_fn(profile, perceived_state, feasible_mask)
        probs = {a: (1.0 if a == act else 0.0) for a in ALL_ACTIONS}
        logits = {a: (1.0 if a == act else -np.inf) for a in ALL_ACTIONS}
        return DecisionResult(
            action=act,
            follow_source=None,
            logits=logits,
            probabilities=probs,
            active_terms={"chosen_action_terms": {}, "intents": {"impose_cost_intent": False, "rule_disregard_intent": False, "confront_intent": act == "CONFRONT"}},
        )


def _neutral_profile(aid: str) -> TraitProfile:
    return TraitProfile(aid, "neutral", 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)


def test_two_agent_shared_capacity_contest_and_priority() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    scen["horizon_ticks"] = 10
    scen["rescue_pools"] = [{
        "id": "pool_1", "node": "rescue_1", "capacity": 1,
        "open_tick": 2, "close_tick": 5, "boarding_policy": "priority_first",
    }]

    specs = [
        AgentSpec("a1", "rescue_1", mobility=1.0, priority_tier=1.0),
        AgentSpec("a2", "rescue_1", mobility=1.0, priority_tier=2.0),
    ]
    profiles = {"a1": _neutral_profile("a1"), "a2": _neutral_profile("a2")}

    # Board whenever feasible at rescue_1, otherwise wait for the window to open
    scripted = _ScriptedPolicy(
        lambda p, s, m: "BOARD" if m["BOARD"] else "WAIT"
    )
    r1 = run_replicate(0, specs, scen, pol_cfg, policy=scripted, profiles_override=profiles)
    r2 = run_replicate(0, specs, scen, pol_cfg, policy=scripted, profiles_override=profiles)
    assert r1["outcomes"] == r2["outcomes"]
    assert r1["trace"] == r2["trace"]

    by_id = {row["agent_id"]: row for row in r1["outcomes"]}
    # Only 1 seat available, a2 has higher priority_tier, pool opens at tick 2 -> time_to_safe=3
    assert by_id["a2"]["safe"] == 1
    assert by_id["a2"]["time_to_safe"] == 3
    assert by_id["a1"]["safe"] == 0
    assert by_id["a1"]["terminal_reason"] == "horizon"
    assert r1["pool_utilization"]["pool_1"]["remaining"] == 0
    assert r1["pool_utilization"]["pool_1"]["used"] == 1


def test_zero_capacity_and_ample_capacity_invariants() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    specs = [AgentSpec(f"a{i}", "cabin_a", mobility=1.0) for i in range(4)]
    profiles = {s.agent_id: _neutral_profile(s.agent_id) for s in specs}

    scripted = _ScriptedPolicy(
        lambda p, s, m: "BOARD" if m["BOARD"] else ("MOVE" if m["MOVE"] else "WAIT")
    )

    # Zero capacity -> zero safe agents
    scen_zero = copy.deepcopy(scen)
    scen_zero["rescue_pools"][0] = {"id": "pool_1", "node": "rescue_1", "capacity": 0, "open_tick": 0, "close_tick": 100, "boarding_policy": "random"}
    r_zero = run_replicate(0, specs, scen_zero, pol_cfg, policy=scripted, profiles_override=profiles)
    assert sum(row["safe"] for row in r_zero["outcomes"]) == 0

    # Ample capacity -> all safe agents
    scen_ample = copy.deepcopy(scen)
    scen_ample["rescue_pools"][0] = {"id": "pool_1", "node": "rescue_1", "capacity": 10, "open_tick": 0, "close_tick": 100, "boarding_policy": "random"}
    r_ample = run_replicate(0, specs, scen_ample, pol_cfg, policy=scripted, profiles_override=profiles)
    assert sum(row["safe"] for row in r_ample["outcomes"]) == 4


def test_hazard_and_horizon_termination_and_immutability() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    scen["horizon_ticks"] = 5
    scen["hazard"] = {"ramp_onset_tick": 0, "ramp_rate_per_tick": 0.0, "max_cumulative_hazard": 0.04}
    scen["graph"]["nodes"]["cabin_b"]["base_hazard"] = 0.02  # 2 ticks -> 0.04 >= max_cum_haz
    scen["graph"]["nodes"]["cabin_a"]["base_hazard"] = 0.001  # survives to horizon

    specs = [
        AgentSpec("haz", "cabin_b"),
        AgentSpec("hor", "cabin_a"),
    ]
    profiles = {"haz": _neutral_profile("haz"), "hor": _neutral_profile("hor")}
    wait_only = _ScriptedPolicy(lambda p, s, m: "WAIT")

    res = run_replicate(0, specs, scen, pol_cfg, policy=wait_only, profiles_override=profiles)
    by_id = {r["agent_id"]: r for r in res["outcomes"]}
    assert by_id["haz"]["terminal_reason"] == "hazard_exposure"
    assert by_id["hor"]["terminal_reason"] == "horizon"
    # Terminal agent 'haz' stopped acting after tick 1 (2 ticks total)
    assert by_id["haz"]["count_WAIT"] == 2
    assert by_id["hor"]["count_WAIT"] == 5


def test_help_reunite_snapshot_isolation_and_cross_partition_rejection() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    scen["horizon_ticks"] = 4

    # Cross-partition kin_link must be rejected at initialization boundary
    world = initialize_world(scen, 2, np.random.default_rng(1))
    bad_specs = [
        AgentSpec("a1", "cabin_a", kin_links=("a2",), partition_id="fold_0"),
        AgentSpec("a2", "cabin_b", kin_links=("a1",), partition_id="fold_1"),
    ]
    with pytest.raises(ValueError, match="Cross-partition"):
        initialize_agents(
            bad_specs,
            {"a1": _neutral_profile("a1"), "a2": _neutral_profile("a2")},
            world,
            pol_cfg,
            allow_mixed_partitions=True,
        )

    # Unknown distant kin do NOT enable REUNITE
    specs_unknown = [
        AgentSpec("a1", "cabin_a", mobility=1.0, kin_links=("a2",), partition_id="p0"),
        AgentSpec("a2", "cabin_b", mobility=1.0, kin_links=("a1",), partition_id="p0"),
    ]
    profiles = {"a1": _neutral_profile("a1"), "a2": _neutral_profile("a2")}
    reunite_then_help = _ScriptedPolicy(
        lambda p, s, m: "REUNITE" if m["REUNITE"] else ("HELP" if m["HELP"] else "WAIT")
    )
    res_unknown = run_replicate(0, specs_unknown, scen, pol_cfg, policy=reunite_then_help, profiles_override=profiles)
    assert res_unknown["group_outcomes"][0]["reunited_at_end"] is False
    assert all(r["count_REUNITE"] == 0 for r in res_unknown["outcomes"])

    # Explicitly known distant kin DO enable REUNITE and HELP
    specs_known = [
        AgentSpec("a1", "cabin_a", mobility=1.0, kin_links=("a2",), partition_id="p0", known_kin_nodes=(("a2", "cabin_b"),)),
        AgentSpec("a2", "cabin_b", mobility=1.0, kin_links=("a1",), partition_id="p0", known_kin_nodes=(("a1", "cabin_a"),)),
    ]
    res = run_replicate(0, specs_known, scen, pol_cfg, policy=reunite_then_help, profiles_override=profiles)
    assert res["group_outcomes"][0]["reunited_at_end"] is True
    assert sum(r["help_given"] for r in res["outcomes"]) >= 1


def test_invalid_policy_output_rejected_at_boundary() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    specs = [AgentSpec("a1", "cabin_a")]
    profiles = {"a1": _neutral_profile("a1")}

    bad_policy = _ScriptedPolicy(lambda p, s, m: "BOARD")  # BOARD infeasible at cabin_a
    with pytest.raises(ValueError, match="infeasible"):
        run_replicate(0, specs, scen, pol_cfg, policy=bad_policy, profiles_override=profiles)


def test_same_seed_replay_and_changed_seed_stochastic() -> None:
    scen_a = load_scenario_config(SCENARIO_CFG_PATH)
    scen_b = copy.deepcopy(scen_a)
    scen_b["seed"] = 999
    pol_cfg = load_policy_config(POLICY_CFG_PATH)

    specs = [AgentSpec(f"a{i}", "cabin_a") for i in range(6)]
    r_a1 = run_replicate(0, specs, scen_a, pol_cfg)
    r_a2 = run_replicate(0, specs, scen_a, pol_cfg)
    r_b = run_replicate(0, specs, scen_b, pol_cfg)

    assert r_a1["outcomes"] == r_a2["outcomes"]
    assert r_a1["trace"] == r_a2["trace"]
    assert r_a1["outcomes"] != r_b["outcomes"]
    # Verify JSON-compatible trace serialization
    parsed = json.loads(json.dumps(r_a1["trace"]))
    assert len(parsed) == len(r_a1["trace"])


def test_confrontation_disabled_scenario_and_wait_never_triggers_consequence() -> None:
    scen_on = load_scenario_config(SCENARIO_CFG_PATH)
    scen_off = load_scenario_config(SCENARIO_NO_CONF_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    pol_cfg["policy"]["extensions_enabled"] = True

    specs = [AgentSpec(f"a{i}", "assembly_1") for i in range(6)]
    r_off = run_replicate(0, specs, scen_off, pol_cfg, profile_mixture="threat_reactive_aggressor")
    assert r_off["confrontation_events"] == 0
    assert all(row["count_CONFRONT"] == 0 for row in r_off["outcomes"])

    # WAIT-only scripted policy under confrontation-enabled scenario never triggers confrontation
    wait_only = _ScriptedPolicy(lambda p, s, m: "WAIT")
    r_wait = run_replicate(0, specs, scen_on, pol_cfg, policy=wait_only, profile_mixture="threat_reactive_aggressor")
    assert r_wait["confrontation_events"] == 0


def test_run_simulation_exports_artifacts(tmp_path) -> None:
    manifest = run_simulation(
        scenario_path=SCENARIO_CFG_PATH,
        policy_path=POLICY_CFG_PATH,
        output_dir=tmp_path,
        replicates=3,
        n_agents=6,
    )
    assert manifest["replicates"] == 3
    assert (tmp_path / "outcomes.csv").exists()
    assert (tmp_path / "event_trace.json").exists()
    assert (tmp_path / "group_outcomes.json").exists()
    assert (tmp_path / "manifest.json").exists()


def test_mixed_partition_world_rejected_before_execution() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    specs = [
        AgentSpec("a1", "rescue_1", partition_id="fold_0"),
        AgentSpec("a2", "rescue_1", partition_id="fold_1"),
    ]
    with pytest.raises(ValueError, match="Mixed partition_id"):
        run_replicate(0, specs, scen, pol_cfg)


def test_confrontation_delay_preserved_next_tick_block_and_help_interaction() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    pol_cfg["policy"]["extensions_enabled"] = True
    scen["horizon_ticks"] = 7
    scen["extended_consequences"]["confrontation_delay_ticks"] = 3
    scen["extended_consequences"]["confrontation_block_ticks"] = 1
    scen["extended_consequences"]["confrontation_probs"] = {"delay_other": 1.0}
    scen["graph"]["nodes"]["cabin_a"]["base_hazard"] = 0.04  # ensure threat > 0

    aggr = TraitProfile("aggr", "threat_reactive_aggressor", 0.75, 0.45, 0.20, 0.30, 0.40, 0.25, 0.80, 0.55, 0.55, 0.90)
    targ = _neutral_profile("targ")

    # Tick 0: aggr CONFRONTs targ while targ MOVEs cabin_a->transit_1 (base_delay=2 -> 1 + 3 = 4 cooldown ticks).
    # Targ cannot move at ticks 1, 2, 3, 4; next legal move is at tick 5!
    def _act(p, s, m):
        if p.profile_id == "aggr":
            return "CONFRONT" if m["CONFRONT"] else "WAIT"
        return "MOVE" if m["MOVE"] else "WAIT"

    res = run_replicate(
        0,
        [AgentSpec("aggr", "cabin_a"), AgentSpec("targ", "cabin_a", mobility=1.0)],
        scen,
        pol_cfg,
        policy=_ScriptedPolicy(_act),
        profiles_override={"aggr": aggr, "targ": targ},
    )
    targ_trace = [e for e in res["trace"] if e["agent_id"] == "targ"]
    assert targ_trace[0]["resolution"] == "moved:cabin_a->transit_1"
    assert targ_trace[0]["cooldown_after"] == 4
    for t_idx in (1, 2, 3, 4):
        assert targ_trace[t_idx]["intent"] == "WAIT"
    assert targ_trace[5]["intent"] == "MOVE"
    assert targ_trace[5]["resolution"] == "moved:transit_1->assembly_1"

    # Next-tick boarding block: block_self at tick 0 -> BOARD infeasible at tick 1, feasible at tick 2
    scen_blk = copy.deepcopy(scen)
    scen_blk["horizon_ticks"] = 4
    scen_blk["rescue_pools"][0] = {"id": "pool_1", "node": "rescue_1", "capacity": 2, "open_tick": 0, "close_tick": 10, "boarding_policy": "random"}
    scen_blk["graph"]["nodes"]["rescue_1"]["base_hazard"] = 0.04
    scen_blk["extended_consequences"]["confrontation_probs"] = {"block_self": 1.0}

    def _blk_act(p, s, m):
        if p.profile_id == "aggr":
            if m["CONFRONT"] and sum(1 for _ in [1]) and s.stress <= 0.25:
                return "CONFRONT"
            return "BOARD" if m["BOARD"] else "WAIT"
        return "WAIT"

    r_blk = run_replicate(
        0,
        [AgentSpec("aggr", "rescue_1"), AgentSpec("targ", "rescue_1")],
        scen_blk,
        pol_cfg,
        policy=_ScriptedPolicy(_blk_act),
        profiles_override={"aggr": aggr, "targ": targ},
    )
    aggr_blk = [e for e in r_blk["trace"] if e["agent_id"] == "aggr"]
    assert aggr_blk[0]["intent"] == "CONFRONT"
    assert aggr_blk[0]["board_blocked_after"] == 1
    assert aggr_blk[1]["intent"] == "WAIT"  # BOARD masked at tick 1
    assert aggr_blk[2]["intent"] == "BOARD"  # unblocked at tick 2

    # HELP interacting with a delayed agent reduces cooldown
    scen_help = copy.deepcopy(scen)
    scen_help["horizon_ticks"] = 4
    scen_help["assistance"]["help_delay_reduction"] = 2

    def _help_act(p, s, m):
        if p.profile_id == "aggr":
            if m["CONFRONT"] and s.stress <= 0.25:
                return "CONFRONT"
            return "HELP" if m["HELP"] else "WAIT"
        return "WAIT"

    r_help = run_replicate(
        0,
        [AgentSpec("aggr", "cabin_a"), AgentSpec("targ", "cabin_a")],
        scen_help,
        pol_cfg,
        policy=_ScriptedPolicy(_help_act),
        profiles_override={"aggr": aggr, "targ": targ},
    )
    targ_help = [e for e in r_help["trace"] if e["agent_id"] == "targ"]
    assert targ_help[0]["cooldown_after"] == 3  # delayed by 3
    # At tick 1, aggr HELPs targ (-2) and tick-1 decrement (-1) -> cooldown_after == 0
    assert targ_help[1]["cooldown_after"] == 0


def test_multi_pool_boarding_and_kin_connected_components() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    scen["horizon_ticks"] = 2
    scen["rescue_pools"] = [
        {"id": "pool_1", "node": "rescue_1", "capacity": 1, "open_tick": 0, "close_tick": 2, "boarding_policy": "random"},
        {"id": "pool_2", "node": "rescue_1", "capacity": 1, "open_tick": 0, "close_tick": 2, "boarding_policy": "random"},
    ]
    specs = [
        AgentSpec("a", "rescue_1", kin_links=("b",)),
        AgentSpec("b", "rescue_1", kin_links=("a", "c")),
        AgentSpec("c", "assembly_1", kin_links=("b",)),
    ]
    profiles = {s.agent_id: _neutral_profile(s.agent_id) for s in specs}
    board_script = _ScriptedPolicy(lambda p, s, m: "BOARD" if m["BOARD"] else "WAIT")
    res = run_replicate(0, specs, scen, pol_cfg, policy=board_script, profiles_override=profiles)

    assert res["pool_utilization"]["pool_1"]["used"] == 1
    assert res["pool_utilization"]["pool_2"]["used"] == 1
    assert sum(r["safe"] for r in res["outcomes"]) == 2
    # Reciprocal a-b-c chain emits ONE connected component
    assert len(res["group_outcomes"]) == 1
    assert res["group_outcomes"][0]["members"] == ["a", "b", "c"]
    assert res["group_outcomes"][0]["same_final_pool"] is False


def test_strict_adapter_boundary_rejects_malformed_results() -> None:
    scen = load_scenario_config(SCENARIO_CFG_PATH)
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    specs = [AgentSpec("a1", "cabin_a")]
    profiles = {"a1": _neutral_profile("a1")}

    class _BadProbPolicy:
        def decide(self, profile, perceived_state, feasible_mask, rng, config):
            # Chooses WAIT with 0.0 prob and puts 1.0 prob on masked BOARD
            probs = {a: (1.0 if a == "BOARD" else 0.0) for a in ALL_ACTIONS}
            logits = {a: (1.0 if a == "BOARD" else -np.inf) for a in ALL_ACTIONS}
            return DecisionResult(
                action="WAIT",
                follow_source=None,
                logits=logits,
                probabilities=probs,
                active_terms={"intents": {"impose_cost_intent": False, "rule_disregard_intent": False, "confront_intent": False}},
            )

    with pytest.raises(ValueError, match="positive probability"):
        run_replicate(0, specs, scen, pol_cfg, policy=_BadProbPolicy(), profiles_override=profiles)


def test_invalid_scenario_fields_rejected_and_initial_crowd_effective(tmp_path) -> None:
    import yaml
    base = load_scenario_config(SCENARIO_CFG_PATH)

    def _write_and_load(mutator):
        c = copy.deepcopy(base)
        mutator(c)
        p = tmp_path / "scen.yaml"
        p.write_text(yaml.safe_dump(c), encoding="utf-8")
        return load_scenario_config(p)

    with pytest.raises(ValueError, match="finite"):
        _write_and_load(lambda c: c["hazard"].__setitem__("ramp_rate_per_tick", float("nan")))

    with pytest.raises(ValueError, match="Duplicate rescue_pool"):
        _write_and_load(lambda c: c["rescue_pools"].append(copy.deepcopy(c["rescue_pools"][0])))

    with pytest.raises(ValueError, match="Unknown confrontation"):
        _write_and_load(lambda c: c["extended_consequences"].__setitem__("confrontation_probs", {"teleport": 1.0}))

    # Changing initial_crowd changes crowd_cue and matched trace
    pol_cfg = load_policy_config(POLICY_CFG_PATH)
    scen_low = copy.deepcopy(base)
    scen_high = copy.deepcopy(base)
    for nspec in scen_low["graph"]["nodes"].values():
        nspec["initial_crowd"] = 0.0
    for nspec in scen_high["graph"]["nodes"].values():
        nspec["initial_crowd"] = 1.0

    specs = [AgentSpec("a0", "cabin_a"), AgentSpec("a1", "cabin_b")]
    r_low = run_replicate(0, specs, scen_low, pol_cfg)
    r_high = run_replicate(0, specs, scen_high, pol_cfg)
    assert r_low["trace"][0]["probabilities"] != r_high["trace"][0]["probabilities"]
