"""Local System 1 decision policy and deterministic stress update (Package 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from src.traits import (
    MAX_TEMPERATURE,
    MIN_TEMPERATURE,
    TraitProfile,
    _validate_finite_float,
    _validate_unit_float,
)

HANDOFF_ACTIONS = ("MOVE", "FOLLOW", "REUNITE", "HELP", "WAIT", "BOARD")
EXTENDED_ACTIONS = ("CONFRONT",)
ALL_ACTIONS = HANDOFF_ACTIONS + EXTENDED_ACTIONS


@dataclass(frozen=True)
class PerceivedState:
    """Clipped [0, 1] local cues and transient stress observed at a decision tick."""

    threat: float
    ambiguity: float
    visible_guidance: float
    crowd_cue: float
    kin_separation: float
    nearby_need: float
    perceived_access: float
    stress: float

    def __post_init__(self) -> None:
        for name in (
            "threat",
            "ambiguity",
            "visible_guidance",
            "crowd_cue",
            "kin_separation",
            "nearby_need",
            "perceived_access",
            "stress",
        ):
            _validate_unit_float(getattr(self, name), name)


@dataclass(frozen=True)
class DecisionResult:
    """Output of a single local decision step (never mutates world state)."""

    action: str
    follow_source: str | None
    logits: dict[str, float]
    probabilities: dict[str, float]
    active_terms: dict[str, Any]


class DecisionPolicy(Protocol):
    """Interface for local System 1 and future Package 4 Jev decision adapters."""

    def decide(
        self,
        profile: TraitProfile,
        perceived_state: PerceivedState,
        feasible_mask: dict[str, bool],
        rng: np.random.Generator,
        config: dict[str, Any],
    ) -> DecisionResult: ...


def update_stress(
    stress: float,
    threat: float,
    ambiguity: float,
    stress_tolerance: float,
    config: dict[str, Any],
) -> float:
    """Deterministic stress update: clip(0.65*stress + 0.35*T + 0.10*U - 0.15*ST, 0, 1)."""
    s = _validate_unit_float(stress, "stress")
    t = _validate_unit_float(threat, "threat")
    u = _validate_unit_float(ambiguity, "ambiguity")
    st = _validate_unit_float(stress_tolerance, "stress_tolerance")

    su_cfg = config.get("policy", {}).get("stress_update", {})
    w_prev = _validate_finite_float(su_cfg.get("prev_weight", 0.65), "stress_update.prev_weight")
    w_t = _validate_finite_float(su_cfg.get("threat_weight", 0.35), "stress_update.threat_weight")
    w_u = _validate_finite_float(su_cfg.get("ambiguity_weight", 0.10), "stress_update.ambiguity_weight")
    w_st = _validate_finite_float(su_cfg.get("tolerance_weight", 0.15), "stress_update.tolerance_weight")

    raw = w_prev * s + w_t * t + w_u * u - w_st * st
    return float(np.clip(raw, 0.0, 1.0))


def _softmax_masked(logits_vec: np.ndarray, temperature: float) -> np.ndarray:
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not np.isfinite(temperature)
        or not (MIN_TEMPERATURE <= float(temperature) <= MAX_TEMPERATURE)
    ):
        raise ValueError(
            f"policy.temperature must be finite in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], got {temperature!r}"
        )
    finite_mask = np.isfinite(logits_vec)
    if not finite_mask.any():
        raise ValueError("At least one action (WAIT) must be feasible.")
    # Shift feasible logits before dividing by temperature to prevent overflow/underflow.
    max_val = float(np.max(logits_vec[finite_mask]))
    shifted_scaled = np.full_like(logits_vec, -np.inf, dtype=float)
    shifted_scaled[finite_mask] = (logits_vec[finite_mask] - max_val) / float(temperature)
    exp_vals = np.zeros_like(logits_vec, dtype=float)
    exp_vals[finite_mask] = np.exp(shifted_scaled[finite_mask])
    total = float(np.sum(exp_vals))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("Softmax normalization failed.")
    return exp_vals / total


class LocalSystem1Policy:
    """Rule-based System 1 local cue-scoring policy with optional antisocial extensions."""

    def decide(
        self,
        profile: TraitProfile,
        perceived_state: PerceivedState,
        feasible_mask: dict[str, bool],
        rng: np.random.Generator,
        config: dict[str, Any],
    ) -> DecisionResult:
        for act, flag in feasible_mask.items():
            if not isinstance(flag, bool):
                raise ValueError(f"feasible_mask[{act!r}] must be a boolean, got {flag!r}")
        if not feasible_mask.get("WAIT", False):
            raise ValueError("WAIT must remain feasible in feasible_mask.")

        pol_cfg = config["policy"]
        temperature = pol_cfg["temperature"]
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not np.isfinite(temperature)
            or not (MIN_TEMPERATURE <= float(temperature) <= MAX_TEMPERATURE)
        ):
            raise ValueError(
                f"policy.temperature must be finite in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], got {temperature!r}"
            )
        temperature = float(temperature)

        extensions_enabled = pol_cfg.get("extensions_enabled", False)
        if not isinstance(extensions_enabled, bool):
            raise ValueError(f"policy.extensions_enabled must be a boolean, got {extensions_enabled!r}")
        allow_confrontation = pol_cfg.get("allow_confrontation", True)
        if not isinstance(allow_confrontation, bool):
            raise ValueError(f"policy.allow_confrontation must be a boolean, got {allow_confrontation!r}")

        hc = pol_cfg["handoff_coefficients"]
        ec = pol_cfg.get("extension_coefficients", {})

        T = perceived_state.threat
        U = perceived_state.ambiguity
        G = perceived_state.visible_guidance
        C = perceived_state.crowd_cue
        K = perceived_state.kin_separation
        N = perceived_state.nearby_need
        A = perceived_state.perceived_access
        stress = perceived_state.stress

        # Core handoff logit terms
        move_terms = {
            "sp_t": float(hc["move_sp_t"]) * profile.SP * T,
            "de": float(hc["move_de"]) * profile.DE,
            "a": float(hc["move_a"]) * A,
            "u": float(hc["move_u"]) * U,
        }
        follow_crew_term = float(hc["follow_ac_g"]) * profile.AC * G
        follow_crowd_term = float(hc["follow_cc_c"]) * profile.CC * C
        follow_terms = {
            "crew_ac_g": follow_crew_term,
            "crowd_cc_c": follow_crowd_term,
        }
        reunite_terms = {
            "ka_k": float(hc["reunite_ka_k"]) * profile.KA * K,
            "t": float(hc["reunite_t"]) * T,
        }
        help_terms = {
            "hp_n": float(hc["help_hp_n"]) * profile.HP * N,
            "sp_t": float(hc["help_sp_t"]) * profile.SP * T,
        }
        wait_terms = {
            "u": float(hc["wait_u"]) * U,
            "stress_inv_st": float(hc["wait_stress_inv_st"]) * stress * (1.0 - profile.ST),
            "de": float(hc["wait_de"]) * profile.DE,
        }
        board_terms = {
            "sp_t": float(hc["board_sp_t"]) * profile.SP * T,
            "de": float(hc["board_de"]) * profile.DE,
            "a": float(hc["board_a"]) * A,
        }

        raw_logits: dict[str, float] = {
            "MOVE": sum(move_terms.values()),
            "FOLLOW": sum(follow_terms.values()),
            "REUNITE": sum(reunite_terms.values()),
            "HELP": sum(help_terms.values()),
            "WAIT": sum(wait_terms.values()),
            "BOARD": sum(board_terms.values()),
            "CONFRONT": -np.inf,
        }

        if extensions_enabled:
            ci = profile.cost_imposition
            rd = profile.rule_disregard
            te = profile.threat_escalation

            board_ci = float(ec.get("board_cost_imposition_t", 0.6)) * ci * T
            help_ci = float(ec.get("help_cost_imposition", -0.8)) * ci
            board_rd = float(ec.get("board_rule_disregard_no_g", 0.6)) * rd * (1.0 - G)
            follow_rd = float(ec.get("follow_rule_disregard_g", -0.6)) * rd * G

            raw_logits["BOARD"] += board_ci + board_rd
            raw_logits["HELP"] += help_ci
            raw_logits["FOLLOW"] += follow_rd

            confront_logit = (
                float(ec.get("confront_escalation_t", 1.5)) * te * T
                + float(ec.get("confront_stress_inv_st", 0.6)) * stress * (1.0 - profile.ST)
                + float(ec.get("confront_de", 0.3)) * profile.DE
            )
            raw_logits["CONFRONT"] = confront_logit

            board_terms["cost_imposition_t"] = board_ci
            board_terms["rule_disregard_no_g"] = board_rd
            help_terms["cost_imposition"] = help_ci
            follow_terms["rule_disregard_g"] = follow_rd

        # Positive weighted FOLLOW source terms; mask FOLLOW if neither cue offers a positive weighted source.
        w_crew = max(0.0, follow_crew_term)
        w_crowd = max(0.0, follow_crowd_term)

        # Apply feasibility masking:
        # - FOLLOW masked if positive weighted source terms sum to 0 (covers zero cues or zero AC/CC).
        # - CONFRONT masked if extensions disabled, allow_confrontation=False, threat == 0, or threat_escalation == 0.
        masked_logits: dict[str, float] = {}
        for act in ALL_ACTIONS:
            is_feasible = bool(feasible_mask.get(act, False))
            if act == "FOLLOW" and (w_crew + w_crowd <= 0.0):
                is_feasible = False
            if act == "CONFRONT" and (
                not extensions_enabled
                or not allow_confrontation
                or T <= 0.0
                or profile.threat_escalation <= 0.0
            ):
                is_feasible = False
            masked_logits[act] = float(raw_logits[act]) if is_feasible else -np.inf

        logits_vec = np.array([masked_logits[a] for a in ALL_ACTIONS], dtype=float)
        probs_vec = _softmax_masked(logits_vec, temperature=temperature)
        probabilities = {a: float(p) for a, p in zip(ALL_ACTIONS, probs_vec)}

        chosen_idx = int(rng.choice(len(ALL_ACTIONS), p=probs_vec))
        chosen_action = ALL_ACTIONS[chosen_idx]

        follow_source: str | None = None
        if chosen_action == "FOLLOW":
            p_crew = w_crew / (w_crew + w_crowd)
            follow_source = "crew" if rng.random() < p_crew else "crowd"

        # Bind intents strictly to the selected, feasible action.
        selected_intents: dict[str, bool] = {
            "impose_cost_intent": bool(
                chosen_action == "BOARD"
                and extensions_enabled
                and profile.cost_imposition > 0.0
                and T > 0.0
            ),
            "rule_disregard_intent": bool(
                chosen_action == "BOARD"
                and extensions_enabled
                and profile.rule_disregard > 0.0
                and (1.0 - G) > 0.0
            ),
            "confront_intent": bool(chosen_action == "CONFRONT" and extensions_enabled),
        }

        term_map = {
            "MOVE": move_terms,
            "FOLLOW": follow_terms,
            "REUNITE": reunite_terms,
            "HELP": help_terms,
            "WAIT": wait_terms,
            "BOARD": board_terms,
            "CONFRONT": {
                "escalation_t": float(ec.get("confront_escalation_t", 1.5)) * profile.threat_escalation * T,
                "stress_inv_st": float(ec.get("confront_stress_inv_st", 0.6)) * stress * (1.0 - profile.ST),
                "de": float(ec.get("confront_de", 0.3)) * profile.DE,
            }
            if extensions_enabled
            else {},
        }
        chosen_terms = term_map[chosen_action]
        ranked_terms = sorted(
            ((k, round(float(v), 6)) for k, v in chosen_terms.items()),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )

        return DecisionResult(
            action=chosen_action,
            follow_source=follow_source,
            logits=masked_logits,
            probabilities=probabilities,
            active_terms={
                "chosen_action_terms": dict(ranked_terms),
                "intents": selected_intents,
                "diagnostics": {
                    "extensions_enabled": extensions_enabled,
                    "allow_confrontation": allow_confrontation,
                    "profile_propensities": {
                        "cost_imposition": profile.cost_imposition,
                        "rule_disregard": profile.rule_disregard,
                        "threat_escalation": profile.threat_escalation,
                    },
                },
            },
        )


_DEFAULT_POLICY = LocalSystem1Policy()


def decide(
    profile: TraitProfile,
    perceived_state: PerceivedState,
    feasible_mask: dict[str, bool],
    rng: np.random.Generator,
    config: dict[str, Any],
) -> DecisionResult:
    """Handoff-contract entrypoint for the local System 1 decision policy."""
    return _DEFAULT_POLICY.decide(
        profile=profile,
        perceived_state=perceived_state,
        feasible_mask=feasible_mask,
        rng=rng,
        config=config,
    )
