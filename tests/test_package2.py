"""Focused tests for Package 2: synthetic profile sampler and local System 1 policy."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.policy import (
    ALL_ACTIONS,
    HANDOFF_ACTIONS,
    PerceivedState,
    decide,
    update_stress,
)
from src.traits import (
    CORE_TRAITS,
    TraitProfile,
    derive_rng_streams,
    load_policy_config,
    sample_profile,
)

POLICY_CFG_PATH = "configs/policy.yaml"


def _all_feasible(include_confront: bool = False) -> dict[str, bool]:
    mask = {a: True for a in HANDOFF_ACTIONS}
    mask["CONFRONT"] = include_confront
    return mask


def test_handoff_move_logit_fixtures() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    rng = np.random.default_rng(42)

    p_base = TraitProfile(
        profile_id="fix1",
        archetype="fixture",
        SP=0.5,
        KA=0.5,
        HP=0.5,
        AC=0.5,
        CC=0.5,
        ST=0.5,
        DE=0.5,
    )
    state = PerceivedState(
        threat=0.5,
        ambiguity=0.5,
        visible_guidance=0.5,
        crowd_cue=0.5,
        kin_separation=0.5,
        nearby_need=0.5,
        perceived_access=0.5,
        stress=0.2,
    )
    res_base = decide(p_base, state, _all_feasible(), rng, cfg)
    assert res_base.logits["MOVE"] == pytest.approx(0.75, abs=1e-12)

    p_high_sp = p_base.with_overrides({"SP": 0.9})
    res_high_sp = decide(p_high_sp, state, _all_feasible(), rng, cfg)
    assert res_high_sp.logits["MOVE"] == pytest.approx(1.03, abs=1e-12)


def test_mask_and_normalization_invariants() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    rng = np.random.default_rng(7)
    prof = sample_profile(rng, cfg, mixture="neutral")
    state = PerceivedState(0.6, 0.3, 0.4, 0.5, 0.2, 0.4, 0.7, 0.3)

    mask = {
        "MOVE": True,
        "FOLLOW": True,
        "REUNITE": False,
        "HELP": False,
        "WAIT": True,
        "BOARD": False,
        "CONFRONT": False,
    }
    res = decide(prof, state, mask, rng, cfg)
    for act in ("REUNITE", "HELP", "BOARD", "CONFRONT"):
        assert res.logits[act] == -np.inf
        assert res.probabilities[act] == 0.0

    probs = np.array([res.probabilities[a] for a in ALL_ACTIONS])
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.sum(probs) == pytest.approx(1.0, abs=1e-12)


def test_zero_cue_follow_masked_and_follow_source_sampled() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    rng = np.random.default_rng(11)
    prof = sample_profile(rng, cfg, mixture="authority_follower")

    state_zero = PerceivedState(0.5, 0.2, 0.0, 0.0, 0.3, 0.3, 0.4, 0.2)
    res_zero = decide(prof, state_zero, _all_feasible(), rng, cfg)
    assert res_zero.logits["FOLLOW"] == -np.inf
    assert res_zero.probabilities["FOLLOW"] == 0.0

    state_both = PerceivedState(0.1, 0.0, 0.9, 0.8, 0.0, 0.0, 0.0, 0.1)
    follow_sources = set()
    for i in range(50):
        r = decide(
            prof,
            state_both,
            {"MOVE": False, "FOLLOW": True, "REUNITE": False, "HELP": False, "WAIT": True, "BOARD": False},
            np.random.default_rng(100 + i),
            cfg,
        )
        if r.action == "FOLLOW":
            follow_sources.add(r.follow_source)
    assert follow_sources == {"crew", "crowd"}


def test_wait_only_and_wait_mandatory_feasible() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    rng = np.random.default_rng(5)
    prof = sample_profile(rng, cfg, mixture="neutral")
    state = PerceivedState(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)

    wait_only_mask = {a: False for a in ALL_ACTIONS}
    wait_only_mask["WAIT"] = True
    res = decide(prof, state, wait_only_mask, rng, cfg)
    assert res.action == "WAIT"
    assert res.probabilities["WAIT"] == pytest.approx(1.0, abs=1e-12)

    bad_mask = dict(wait_only_mask)
    bad_mask["WAIT"] = False
    with pytest.raises(ValueError, match="WAIT must remain feasible"):
        decide(prof, state, bad_mask, rng, cfg)


def test_bounded_traits_and_deterministic_stress_update() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    rng = np.random.default_rng(42)

    for mix in ("uniform_handoff", "uniform_all", "continuous_uniform", "neutral"):
        prof = sample_profile(rng, cfg, mixture=mix, include_extensions=True)
        for t in CORE_TRAITS:
            assert 0.0 <= getattr(prof, t) <= 1.0

    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        TraitProfile("bad", "bad", 1.2, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        PerceivedState(-0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.2)

    s1 = update_stress(0.2, threat=0.8, ambiguity=0.4, stress_tolerance=0.6, config=cfg)
    s2 = update_stress(0.2, threat=0.8, ambiguity=0.4, stress_tolerance=0.6, config=cfg)
    # 0.65*0.2 + 0.35*0.8 + 0.10*0.4 - 0.15*0.6 = 0.13 + 0.28 + 0.04 - 0.09 = 0.36
    assert s1 == pytest.approx(0.36, abs=1e-12)
    assert s1 == s2
    assert update_stress(1.0, threat=1.0, ambiguity=1.0, stress_tolerance=0.0, config=cfg) == 1.0
    assert update_stress(0.0, threat=0.0, ambiguity=0.0, stress_tolerance=1.0, config=cfg) == 0.0


def test_same_seed_replay_and_distinct_streams() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    state = PerceivedState(0.7, 0.3, 0.6, 0.4, 0.5, 0.3, 0.6, 0.2)

    streams_a = derive_rng_streams(42)
    streams_b = derive_rng_streams(42)
    prof_a = sample_profile(streams_a["profile"], cfg, mixture="uniform_handoff")
    prof_b = sample_profile(streams_b["profile"], cfg, mixture="uniform_handoff")
    assert prof_a == prof_b

    res_a = decide(prof_a, state, _all_feasible(), streams_a["decision"], cfg)
    res_b = decide(prof_b, state, _all_feasible(), streams_b["decision"], cfg)
    assert res_a == res_b

    # Drawing extra profiles from stream_c["profile"] must not alter stream_c["decision"]
    streams_c = derive_rng_streams(42)
    for _ in range(10):
        _ = sample_profile(streams_c["profile"], cfg, mixture="uniform_handoff")
    res_c = decide(prof_a, state, _all_feasible(), streams_c["decision"], cfg)
    assert res_c == res_a


def test_invalid_config_values_rejected(tmp_path) -> None:
    bad_cfg_path = tmp_path / "bad_policy.yaml"
    bad_cfg_path.write_text("schema_version: '0.1'\nseed: 42\nprofiles:\n  concentration: -1\n  archetypes: {}\npolicy:\n  temperature: 0.8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="concentration"):
        load_policy_config(bad_cfg_path)

    bad_temp_path = tmp_path / "bad_temp.yaml"
    bad_temp_path.write_text(
        "schema_version: '0.1'\nseed: 42\nprofiles:\n  concentration: 12\n  archetypes:\n    a: {SP: 0.5, KA: 0.5, HP: 0.5, AC: 0.5, CC: 0.5, ST: 0.5, DE: 0.5}\npolicy:\n  temperature: 0.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="temperature"):
        load_policy_config(bad_temp_path)


def test_handoff_equivalence_when_extensions_disabled_and_propensity_sensitivity() -> None:
    cfg_disabled = load_policy_config(POLICY_CFG_PATH)
    cfg_enabled = copy.deepcopy(cfg_disabled)
    cfg_enabled["policy"]["extensions_enabled"] = True

    state_low_t = PerceivedState(0.2, 0.3, 0.6, 0.4, 0.2, 0.7, 0.5, 0.3)
    state_high_t = PerceivedState(0.9, 0.3, 0.6, 0.4, 0.2, 0.7, 0.5, 0.3)

    prof_handoff = TraitProfile("p0", "handoff", 0.75, 0.45, 0.20, 0.30, 0.40, 0.25, 0.80)
    prof_antisocial = prof_handoff.with_overrides(
        {"cost_imposition": 0.85, "rule_disregard": 0.90, "threat_escalation": 0.90}
    )

    # With extensions_enabled=False, antisocial propensities have zero effect on handoff probabilities
    r0 = decide(prof_handoff, state_high_t, _all_feasible(include_confront=True), np.random.default_rng(1), cfg_disabled)
    r1 = decide(prof_antisocial, state_high_t, _all_feasible(include_confront=True), np.random.default_rng(1), cfg_disabled)
    assert r0.probabilities["CONFRONT"] == 0.0
    assert r1.probabilities["CONFRONT"] == 0.0
    for act in HANDOFF_ACTIONS:
        assert r0.probabilities[act] == pytest.approx(r1.probabilities[act], abs=1e-12)

    # With extensions_enabled=True, threat and antisocial propensities shift intended logits
    r_ext_low_t = decide(prof_antisocial, state_low_t, _all_feasible(include_confront=True), np.random.default_rng(1), cfg_enabled)
    r_ext_high_t = decide(prof_antisocial, state_high_t, _all_feasible(include_confront=True), np.random.default_rng(1), cfg_enabled)
    r_ext_no_anti = decide(prof_handoff, state_high_t, _all_feasible(include_confront=True), np.random.default_rng(1), cfg_enabled)

    assert r_ext_high_t.logits["CONFRONT"] > r_ext_low_t.logits["CONFRONT"]
    assert r_ext_high_t.logits["CONFRONT"] > r_ext_no_anti.logits["CONFRONT"]
    assert r_ext_high_t.logits["BOARD"] > r_ext_no_anti.logits["BOARD"]
    assert r_ext_high_t.logits["HELP"] < r_ext_no_anti.logits["HELP"]
    assert r_ext_high_t.logits["FOLLOW"] < r_ext_no_anti.logits["FOLLOW"]


def test_action_bound_intents_wait_only_masked_confront_board_and_confront() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    cfg["policy"]["extensions_enabled"] = True

    aggressor = TraitProfile(
        "aggr", "threat_reactive_aggressor",
        SP=0.75, KA=0.45, HP=0.20, AC=0.30, CC=0.40, ST=0.25, DE=0.80,
        cost_imposition=0.55, rule_disregard=0.55, threat_escalation=0.90,
    )
    state = PerceivedState(0.9, 0.3, 0.2, 0.4, 0.2, 0.3, 0.8, 0.5)

    # 1. WAIT-only call with threat-reactive aggressor: all intents must be False
    wait_only = {a: False for a in ALL_ACTIONS}
    wait_only["WAIT"] = True
    r_wait = decide(aggressor, state, wait_only, np.random.default_rng(1), cfg)
    assert r_wait.action == "WAIT"
    assert r_wait.active_terms["intents"] == {
        "impose_cost_intent": False,
        "rule_disregard_intent": False,
        "confront_intent": False,
    }
    assert r_wait.active_terms["diagnostics"]["profile_propensities"]["threat_escalation"] == 0.90

    # 2. Masked CONFRONT
    masked_confront = _all_feasible(include_confront=False)
    r_no_conf = decide(aggressor, state, masked_confront, np.random.default_rng(1), cfg)
    assert r_no_conf.logits["CONFRONT"] == -np.inf
    assert r_no_conf.probabilities["CONFRONT"] == 0.0
    assert r_no_conf.active_terms["intents"]["confront_intent"] is False

    # 3. Selected BOARD (only BOARD and WAIT feasible, low temperature so BOARD is chosen)
    cfg_det = copy.deepcopy(cfg)
    cfg_det["policy"]["temperature"] = 1e-3
    board_vs_wait = {a: False for a in ALL_ACTIONS}
    board_vs_wait["WAIT"] = True
    board_vs_wait["BOARD"] = True
    r_board = decide(aggressor, state, board_vs_wait, np.random.default_rng(1), cfg_det)
    assert r_board.action == "BOARD"
    assert r_board.active_terms["intents"] == {
        "impose_cost_intent": True,
        "rule_disregard_intent": True,
        "confront_intent": False,
    }

    # 4. Selected CONFRONT (only CONFRONT and WAIT feasible, low temperature so CONFRONT is chosen)
    confront_vs_wait = {a: False for a in ALL_ACTIONS}
    confront_vs_wait["WAIT"] = True
    confront_vs_wait["CONFRONT"] = True
    r_conf = decide(aggressor, state, confront_vs_wait, np.random.default_rng(1), cfg_det)
    assert r_conf.action == "CONFRONT"
    assert r_conf.active_terms["intents"] == {
        "impose_cost_intent": False,
        "rule_disregard_intent": False,
        "confront_intent": True,
    }


def test_zero_weight_follow_and_neutral_and_confrontation_disabled_controls() -> None:
    cfg = load_policy_config(POLICY_CFG_PATH)
    cfg_ext = copy.deepcopy(cfg)
    cfg_ext["policy"]["extensions_enabled"] = True

    # Zero AC and CC with positive G and C -> FOLLOW must be masked
    zero_follow_prof = TraitProfile("zf", "fixture", 0.5, 0.5, 0.5, AC=0.0, CC=0.0, ST=0.5, DE=0.5)
    state_vis = PerceivedState(0.5, 0.2, visible_guidance=0.9, crowd_cue=0.8, kin_separation=0.0, nearby_need=0.0, perceived_access=0.5, stress=0.2)
    r_zf = decide(zero_follow_prof, state_vis, _all_feasible(), np.random.default_rng(1), cfg)
    assert r_zf.logits["FOLLOW"] == -np.inf
    assert r_zf.probabilities["FOLLOW"] == 0.0

    # Neutral profile in WAIT vs CONFRONT under extensions_enabled=True -> CONFRONT masked (P=0.0)
    neutral = sample_profile(np.random.default_rng(1), cfg_ext, mixture="neutral")
    wait_vs_confront = {a: False for a in ALL_ACTIONS}
    wait_vs_confront["WAIT"] = True
    wait_vs_confront["CONFRONT"] = True
    r_neut = decide(neutral, state_vis, wait_vs_confront, np.random.default_rng(1), cfg_ext)
    assert r_neut.logits["CONFRONT"] == -np.inf
    assert r_neut.probabilities["CONFRONT"] == 0.0
    assert r_neut.probabilities["WAIT"] == pytest.approx(1.0, abs=1e-12)

    # Matched confrontation-disabled control: allow_confrontation=False disables CONFRONT while keeping cost/rule terms
    cfg_no_conf = copy.deepcopy(cfg_ext)
    cfg_no_conf["policy"]["allow_confrontation"] = False
    aggressor = TraitProfile(
        "aggr", "threat_reactive_aggressor",
        0.75, 0.45, 0.20, 0.30, 0.40, 0.25, 0.80,
        cost_imposition=0.55, rule_disregard=0.55, threat_escalation=0.90,
    )
    r_with_conf = decide(aggressor, state_vis, _all_feasible(include_confront=True), np.random.default_rng(1), cfg_ext)
    r_ctrl = decide(aggressor, state_vis, _all_feasible(include_confront=True), np.random.default_rng(1), cfg_no_conf)
    assert r_with_conf.probabilities["CONFRONT"] > 0.0
    assert r_ctrl.logits["CONFRONT"] == -np.inf
    assert r_ctrl.probabilities["CONFRONT"] == 0.0
    for act in HANDOFF_ACTIONS:
        assert r_ctrl.logits[act] == pytest.approx(r_with_conf.logits[act], abs=1e-12)


def test_invalid_policy_settings_and_mask_types_rejected(tmp_path) -> None:
    base = load_policy_config(POLICY_CFG_PATH)

    def _write_and_load(mutator):
        import yaml
        c = copy.deepcopy(base)
        mutator(c)
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(c), encoding="utf-8")
        return load_policy_config(p)

    # String "false" for boolean toggle
    with pytest.raises(ValueError, match="extensions_enabled"):
        _write_and_load(lambda c: c["policy"].__setitem__("extensions_enabled", "false"))

    # Empty handoff_coefficients
    with pytest.raises(ValueError, match="handoff_coefficients"):
        _write_and_load(lambda c: c["policy"].__setitem__("handoff_coefficients", {}))

    # NaN stress coefficient
    with pytest.raises(ValueError, match="finite"):
        _write_and_load(lambda c: c["policy"]["stress_update"].__setitem__("threat_weight", float("nan")))

    # Underflow-prone temperature 1e-309
    with pytest.raises(ValueError, match="temperature"):
        _write_and_load(lambda c: c["policy"].__setitem__("temperature", 1e-309))

    # Unknown default_mixture
    with pytest.raises(ValueError, match="Unknown mixture"):
        _write_and_load(lambda c: c["profiles"].__setitem__("default_mixture", "nonexistent"))

    # Non-boolean feasible_mask entry
    prof = sample_profile(np.random.default_rng(1), base, mixture="neutral")
    state = PerceivedState(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.2)
    bad_mask = _all_feasible()
    bad_mask["MOVE"] = 1  # type: ignore[assignment]
    with pytest.raises(ValueError, match="boolean"):
        decide(prof, state, bad_mask, np.random.default_rng(1), base)

    # Small valid temperature normalizes cleanly via shift-before-divide
    cfg_small_t = copy.deepcopy(base)
    cfg_small_t["policy"]["temperature"] = 1e-4
    r_small = decide(prof, state, _all_feasible(), np.random.default_rng(1), cfg_small_t)
    assert sum(r_small.probabilities.values()) == pytest.approx(1.0, abs=1e-12)
