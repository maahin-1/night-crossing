"""Synthetic personality trait profiles and Beta-mixture sampling (Package 2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

CORE_TRAITS = ("SP", "KA", "HP", "AC", "CC", "ST", "DE")
EXTENDED_PROPENSITIES = ("cost_imposition", "rule_disregard", "threat_escalation")
ALL_PROFILE_FIELDS = CORE_TRAITS + EXTENDED_PROPENSITIES

MIN_TEMPERATURE = 1e-6
MAX_TEMPERATURE = 100.0
REQUIRED_STRESS_KEYS = ("prev_weight", "threat_weight", "ambiguity_weight", "tolerance_weight")
REQUIRED_HANDOFF_COEFFS = (
    "move_sp_t",
    "move_de",
    "move_a",
    "move_u",
    "follow_ac_g",
    "follow_cc_c",
    "reunite_ka_k",
    "reunite_t",
    "help_hp_n",
    "help_sp_t",
    "wait_u",
    "wait_stress_inv_st",
    "wait_de",
    "board_sp_t",
    "board_de",
    "board_a",
)


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite numeric float, got {value!r}")
    fval = float(value)
    if not np.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {fval!r}")
    return fval


def _validate_unit_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric float in [0, 1], got {value!r}")
    fval = float(value)
    if not np.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {fval!r}")
    return fval


@dataclass(frozen=True)
class TraitProfile:
    """Bounded [0, 1] synthetic trait and behavioural propensity profile."""

    profile_id: str
    archetype: str
    SP: float
    KA: float
    HP: float
    AC: float
    CC: float
    ST: float
    DE: float
    cost_imposition: float = 0.0
    rule_disregard: float = 0.0
    threat_escalation: float = 0.0

    def __post_init__(self) -> None:
        for field_name in ALL_PROFILE_FIELDS:
            _validate_unit_float(getattr(self, field_name), field_name)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_overrides(self, overrides: dict[str, float]) -> "TraitProfile":
        """Return a new TraitProfile with explicit trait/propensity overrides."""
        data = self.to_dict()
        for k, v in overrides.items():
            if k not in ALL_PROFILE_FIELDS:
                raise ValueError(f"Unknown profile field override: {k!r}")
            data[k] = _validate_unit_float(v, k)
        return TraitProfile(**data)


def load_policy_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate Package 2 profile and System 1 policy YAML config."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Policy config at {path} must be a mapping.")
    if cfg.get("schema_version") != "0.1":
        raise ValueError(f"Unsupported schema_version: {cfg.get('schema_version')!r}")
    seed = cfg.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    prof_cfg = cfg.get("profiles", {})
    conc = prof_cfg.get("concentration")
    if isinstance(conc, bool) or not isinstance(conc, (int, float)) or not np.isfinite(conc) or conc <= 0:
        raise ValueError(f"profiles.concentration must be > 0, got {conc!r}")

    archetypes = prof_cfg.get("archetypes", {})
    if not isinstance(archetypes, dict) or not archetypes:
        raise ValueError("profiles.archetypes must be a non-empty mapping.")
    for arch_name, spec in archetypes.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Archetype {arch_name!r} must be a mapping.")
        for field_name in CORE_TRAITS:
            if field_name not in spec:
                raise ValueError(f"Archetype {arch_name!r} missing required trait {field_name!r}")
            _validate_unit_float(spec[field_name], f"{arch_name}.{field_name}")
        for field_name in EXTENDED_PROPENSITIES:
            if field_name in spec:
                _validate_unit_float(spec[field_name], f"{arch_name}.{field_name}")

    pol_cfg = cfg.get("policy", {})
    if not isinstance(pol_cfg, dict):
        raise ValueError("policy must be a mapping.")
    temp = pol_cfg.get("temperature")
    if (
        isinstance(temp, bool)
        or not isinstance(temp, (int, float))
        or not np.isfinite(temp)
        or not (MIN_TEMPERATURE <= float(temp) <= MAX_TEMPERATURE)
    ):
        raise ValueError(
            f"policy.temperature must be finite in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}], got {temp!r}"
        )
    _validate_unit_float(pol_cfg.get("initial_stress", 0.2), "policy.initial_stress")

    ext_enabled = pol_cfg.get("extensions_enabled", False)
    if not isinstance(ext_enabled, bool):
        raise ValueError(f"policy.extensions_enabled must be a boolean, got {ext_enabled!r}")
    allow_conf = pol_cfg.get("allow_confrontation", True)
    if not isinstance(allow_conf, bool):
        raise ValueError(f"policy.allow_confrontation must be a boolean, got {allow_conf!r}")

    su_cfg = pol_cfg.get("stress_update")
    if not isinstance(su_cfg, dict):
        raise ValueError("policy.stress_update must be a mapping.")
    for k in REQUIRED_STRESS_KEYS:
        if k not in su_cfg:
            raise ValueError(f"policy.stress_update missing required key {k!r}")
        _validate_finite_float(su_cfg[k], f"policy.stress_update.{k}")

    hc_cfg = pol_cfg.get("handoff_coefficients")
    if not isinstance(hc_cfg, dict):
        raise ValueError("policy.handoff_coefficients must be a mapping.")
    for k in REQUIRED_HANDOFF_COEFFS:
        if k not in hc_cfg:
            raise ValueError(f"policy.handoff_coefficients missing required key {k!r}")
        _validate_finite_float(hc_cfg[k], f"policy.handoff_coefficients.{k}")

    ec_cfg = pol_cfg.get("extension_coefficients", {})
    if not isinstance(ec_cfg, dict):
        raise ValueError("policy.extension_coefficients must be a mapping.")
    for k, v in ec_cfg.items():
        _validate_finite_float(v, f"policy.extension_coefficients.{k}")

    # Validate default_mixture against archetypes
    def_mix = prof_cfg.get("default_mixture", "uniform_handoff")
    _resolve_mixture_weights(def_mix, archetypes)

    return cfg


def _resolve_mixture_weights(
    mix_spec: Any,
    archetypes: dict[str, Any],
) -> tuple[list[str], np.ndarray] | None:
    """Validate and resolve mixture specification; returns None for neutral/continuous_uniform."""
    if mix_spec in ("neutral", "continuous_uniform"):
        return None
    if isinstance(mix_spec, str):
        if mix_spec == "uniform_handoff":
            names = [k for k, v in archetypes.items() if v.get("group", "handoff") == "handoff"]
            if not names:
                raise ValueError("uniform_handoff requires at least one archetype with group='handoff'.")
            return names, np.full(len(names), 1.0 / len(names))
        if mix_spec == "uniform_all":
            names = list(archetypes.keys())
            return names, np.full(len(names), 1.0 / len(names))
        if mix_spec in archetypes:
            return [mix_spec], np.array([1.0])
        raise ValueError(f"Unknown mixture or archetype: {mix_spec!r}")
    if isinstance(mix_spec, dict):
        if not mix_spec:
            raise ValueError("Custom mixture dict must not be empty.")
        names = []
        raw_w = []
        for k, w in mix_spec.items():
            if k not in archetypes:
                raise ValueError(f"Unknown archetype in mixture: {k!r}")
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not np.isfinite(w) or w < 0:
                raise ValueError(f"Mixture weight for {k!r} must be >= 0, got {w!r}")
            names.append(k)
            raw_w.append(float(w))
        total_w = sum(raw_w)
        if total_w <= 0.0:
            raise ValueError("Mixture weights must sum to > 0.")
        return names, np.asarray(raw_w, dtype=float) / total_w
    raise ValueError(f"Invalid mixture specification: {mix_spec!r}")


def derive_rng_streams(seed: int, stream_names: tuple[str, ...] = ("profile", "decision")) -> dict[str, np.random.Generator]:
    """Derive independent named RNG streams from a single integer seed."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    ss = np.random.SeedSequence(seed)
    children = ss.spawn(len(stream_names))
    return {name: np.random.default_rng(child) for name, child in zip(stream_names, children)}


def _sample_beta_mean(rng: np.random.Generator, mean: float, concentration: float) -> float:
    if mean <= 0.0:
        return 0.0
    if mean >= 1.0:
        return 1.0
    alpha = concentration * mean
    beta = concentration * (1.0 - mean)
    return float(np.clip(rng.beta(alpha, beta), 0.0, 1.0))


def sample_profile(
    rng: np.random.Generator,
    config: dict[str, Any],
    mixture: str | dict[str, float] | None = None,
    concentration: float | None = None,
    overrides: dict[str, float] | None = None,
    profile_id: str = "synthetic_0",
    include_extensions: bool = False,
) -> TraitProfile:
    """Sample a synthetic TraitProfile using only the supplied RNG and config.

    Accepts no passenger identity, demographic, or survival inputs.
    """
    prof_cfg = config["profiles"]
    conc = float(concentration if concentration is not None else prof_cfg["concentration"])
    if not np.isfinite(conc) or conc <= 0.0:
        raise ValueError(f"concentration must be > 0, got {conc!r}")

    mix_spec = mixture if mixture is not None else prof_cfg.get("default_mixture", "uniform_handoff")
    archetypes = prof_cfg["archetypes"]

    if mix_spec == "neutral":
        vals = {t: 0.5 for t in CORE_TRAITS}
        vals.update({p: 0.0 for p in EXTENDED_PROPENSITIES})
        prof = TraitProfile(profile_id=profile_id, archetype="neutral", **vals)
        return prof.with_overrides(overrides) if overrides else prof

    if mix_spec == "continuous_uniform":
        vals = {t: float(rng.uniform(0.0, 1.0)) for t in CORE_TRAITS}
        vals.update({p: 0.0 for p in EXTENDED_PROPENSITIES})
        prof = TraitProfile(profile_id=profile_id, archetype="continuous_uniform", **vals)
        return prof.with_overrides(overrides) if overrides else prof

    resolved = _resolve_mixture_weights(mix_spec, archetypes)
    assert resolved is not None
    names, weights = resolved

    chosen_arch = str(rng.choice(names, p=weights))
    spec = archetypes[chosen_arch]

    vals: dict[str, float] = {}
    for t in CORE_TRAITS:
        vals[t] = _sample_beta_mean(rng, float(spec[t]), conc)
    for p in EXTENDED_PROPENSITIES:
        mean_p = float(spec.get(p, 0.0)) if (include_extensions or spec.get("group") == "extended") else 0.0
        vals[p] = _sample_beta_mean(rng, mean_p, conc)

    prof = TraitProfile(profile_id=profile_id, archetype=chosen_arch, **vals)
    return prof.with_overrides(overrides) if overrides else prof
