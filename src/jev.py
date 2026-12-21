"""TypeSafe System One (Jev) DecisionPolicy adapter, budget accounting, and ordered replay (Package 4)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import yaml
from typesafe_sdk import Choice, ChoiceAnswer, RetryPolicy, TypeSafeClient, TypeSafeError

from src.policy import ALL_ACTIONS, DecisionResult
from src.traits import CORE_TRAITS, EXTENDED_PROPENSITIES, TraitProfile

TEMPLATE_VERSION = "jev_sys1_choice_v1"

ACTION_DESCRIPTIONS: dict[str, str] = {
    "MOVE": "Move toward a safer transit, assembly, or rescue-access location.",
    "FOLLOW": "Follow visible crew guidance or nearby crowd movement.",
    "REUNITE": "Move toward a separated kin member whose location is known or observed.",
    "HELP": "Assist a co-located agent to reduce their movement delay.",
    "WAIT": "Hold position and wait in place.",
    "BOARD": "Attempt to board an open rescue resource at the current location.",
    "CONFRONT": "Initiate an abstract confrontation under high threat.",
}

CHOICE_INSTRUCTIONS = (
    "Select the single most plausible immediate System 1 action for a synthetic agent "
    "based only on the provided normalized traits and local cues. Return calibrated "
    "probabilities across the provided feasible actions."
)
INSTRUCTIONS_SHA256 = hashlib.sha256(CHOICE_INSTRUCTIONS.encode("utf-8")).hexdigest()[:16]


class MissingCredentialsError(ValueError):
    """Raised when TYPESAFE_API_KEY is missing from environment and .env."""


class BudgetExhaustedError(RuntimeError):
    """Raised when the outbound attempt budget is exhausted."""


def sanitize_text(text: str, secret: str | None = None) -> str:
    """Scrub API keys and bearer tokens from error messages and exported diagnostics."""
    out = str(text)
    if secret:
        out = out.replace(secret, "[REDACTED]")
    env_secret = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if env_secret:
        out = out.replace(env_secret, "[REDACTED]")
    out = re.sub(r"Bearer\s+[A-Za-z0-9._\-]+", "Bearer [REDACTED]", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(?:sk|ts|api)[_-][A-Za-z0-9._\-]{6,}", "[REDACTED]", out, flags=re.IGNORECASE)
    return out


def load_jev_pilot_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate Package 4 Jev pilot YAML configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Jev pilot config at {path} must be a mapping.")
    if cfg.get("schema_version") != "0.1":
        raise ValueError(f"Unsupported jev_pilot schema_version: {cfg.get('schema_version')!r}")
    max_att = cfg.get("max_outbound_attempts", 20)
    if isinstance(max_att, bool) or not isinstance(max_att, int) or max_att < 1:
        raise ValueError(f"max_outbound_attempts must be >= 1, got {max_att!r}")
    timeout = cfg.get("timeout_seconds", 15.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout_seconds must be > 0, got {timeout!r}")
    retries = cfg.get("max_retries", 1)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {retries!r}")
    model_req = cfg.get("model_requested")
    if not isinstance(model_req, str) or not model_req.strip():
        raise ValueError(f"model_requested must be a non-empty string, got {model_req!r}")
    return cfg


def load_typesafe_api_key(env_path: str | Path = ".env") -> str:
    """Load TYPESAFE_API_KEY from process environment or ignored .env without exposing it."""
    env_val = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if env_val:
        return env_val

    p = Path(env_path)
    if p.exists():
        for raw_line in p.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "TYPESAFE_API_KEY":
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned

    raise MissingCredentialsError(
        "TYPESAFE_API_KEY not found in environment or .env; refusing to call live API."
    )


@dataclass
class JevPilotStats:
    """Usage, attempt, retry, latency, and mode accounting for a Jev pilot run."""

    max_attempts: int = 20
    outbound_attempts: int = 0
    live_calls: int = 0
    retry_count: int = 0
    mocked_calls: int = 0
    replayed_calls: int = 0
    forced_wait_calls: int = 0
    fallback_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    models_resolved: set[str] = field(default_factory=set)
    failures: list[dict[str, Any]] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        lats = self.latencies_ms
        return {
            "max_attempts": self.max_attempts,
            "outbound_attempts": self.outbound_attempts,
            "live_calls": self.live_calls,
            "retry_count": self.retry_count,
            "mocked_calls": self.mocked_calls,
            "replayed_calls": self.replayed_calls,
            "forced_wait_calls": self.forced_wait_calls,
            "fallback_calls": self.fallback_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "latency_ms_mean": round(float(np.mean(lats)), 2) if lats else None,
            "latency_ms_p50": round(float(np.percentile(lats, 50)), 2) if lats else None,
            "latency_ms_max": round(float(np.max(lats)), 2) if lats else None,
            "models_resolved": sorted(self.models_resolved),
            "failures": list(self.failures),
        }


class _BudgetCountingTransport(httpx2.BaseTransport):
    """Wraps an httpx2 transport to enforce and count every outbound HTTP attempt (including retries)."""

    def __init__(self, inner: httpx2.BaseTransport, stats: JevPilotStats) -> None:
        self._inner = inner
        self._stats = stats

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        if self._stats.outbound_attempts >= self._stats.max_attempts:
            raise BudgetExhaustedError(
                f"Outbound attempt budget exhausted ({self._stats.outbound_attempts}/{self._stats.max_attempts})."
            )
        self._stats.outbound_attempts += 1
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


def build_sanitized_jev_request(
    profile: TraitProfile,
    perceived_state: Any,
    feasible_mask: dict[str, bool],
    config: dict[str, Any],
    model_requested: str = "jev-latest",
    template_version: str = TEMPLATE_VERSION,
) -> dict[str, Any]:
    """Construct an allowlisted, identity-free, label-free System One Choice payload."""
    pol_cfg = config.get("policy", {})
    extensions_enabled = bool(pol_cfg.get("extensions_enabled", False))
    hc = pol_cfg.get("handoff_coefficients", {})

    traits_payload = {t: round(float(getattr(profile, t)), 4) for t in CORE_TRAITS}
    if extensions_enabled:
        for p in EXTENDED_PROPENSITIES:
            traits_payload[p] = round(float(getattr(profile, p)), 4)

    cues_payload = {
        "threat": round(float(perceived_state.threat), 4),
        "ambiguity": round(float(perceived_state.ambiguity), 4),
        "visible_guidance": round(float(perceived_state.visible_guidance), 4),
        "crowd_cue": round(float(perceived_state.crowd_cue), 4),
        "kin_separation": round(float(perceived_state.kin_separation), 4),
        "nearby_need": round(float(perceived_state.nearby_need), 4),
        "perceived_access": round(float(perceived_state.perceived_access), 4),
        "stress": round(float(perceived_state.stress), 4),
    }

    w_crew = float(hc.get("follow_ac_g", 1.3)) * profile.AC * perceived_state.visible_guidance
    w_crowd = float(hc.get("follow_cc_c", 1.2)) * profile.CC * perceived_state.crowd_cue
    follow_sources = []
    if w_crew > 0.0:
        follow_sources.append("crew")
    if w_crowd > 0.0:
        follow_sources.append("crowd")

    feasible_actions = [a for a in ALL_ACTIONS if feasible_mask.get(a, False)]
    if "FOLLOW" in feasible_actions and not follow_sources:
        feasible_actions.remove("FOLLOW")

    criteria = {a: ACTION_DESCRIPTIONS[a] for a in feasible_actions}
    state_payload = {
        "template_version": template_version,
        "extensions_enabled": extensions_enabled,
        "traits": traits_payload,
        "cues": cues_payload,
        "follow_sources_available": follow_sources,
    }
    key_material = json.dumps(
        {
            "template_version": template_version,
            "instructions_sha256": INSTRUCTIONS_SHA256,
            "model_requested": model_requested,
            "state": state_payload,
            "criteria": criteria,
        },
        sort_keys=True,
    )
    request_fingerprint = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:24]

    return {
        "request_fingerprint": request_fingerprint,
        "template_version": template_version,
        "instructions_sha256": INSTRUCTIONS_SHA256,
        "model_requested": model_requested,
        "state": state_payload,
        "criteria": criteria,
        "feasible_actions": feasible_actions,
        "follow_weights": {"crew": max(0.0, w_crew), "crowd": max(0.0, w_crowd)},
    }


class JevSystem1Policy:
    """DecisionPolicy backed by TypeSafe System One (explicit live, injected-mock, or ordered replay)."""

    def __init__(
        self,
        mode: str = "mock",
        model_requested: str = "jev-latest",
        template_version: str = TEMPLATE_VERSION,
        condition: str = "pilot",
        max_attempts: int = 20,
        max_retries: int = 1,
        timeout: float = 15.0,
        api_key: str | None = None,
        env_path: str | Path = ".env",
        transport: httpx2.BaseTransport | None = None,
        replay_events: list[dict[str, Any]] | None = None,
        stats: JevPilotStats | None = None,
        allow_live: bool = False,
    ) -> None:
        if mode not in {"live", "mock", "replay"}:
            raise ValueError(f"mode must be 'live', 'mock', or 'replay', got {mode!r}")
        if mode == "live" and not allow_live:
            raise ValueError("Live API calls require explicit allow_live=True.")
        if mode == "mock" and transport is None:
            raise ValueError("mode='mock' requires an explicit fake transport; refusing to open a real HTTPTransport.")

        self.mode = mode
        self.model_requested = model_requested
        self.template_version = template_version
        self.condition = condition
        self.max_retries = max_retries
        self.timeout = timeout
        self.stats = stats if stats is not None else JevPilotStats(max_attempts=max_attempts)
        self.replay_events: list[dict[str, Any]] = list(replay_events or [])
        self._replay_cursor: int = 0
        self.recorded_events: list[dict[str, Any]] = []
        self.traces: list[dict[str, Any]] = []

        self._api_key: str | None = None
        self._client: TypeSafeClient | None = None

        if mode in {"live", "mock"}:
            if mode == "live":
                self._api_key = api_key if api_key is not None else load_typesafe_api_key(env_path)
                inner_transport = transport if transport is not None else httpx2.HTTPTransport()
            else:
                self._api_key = api_key or "mock-key-unused"
                assert transport is not None
                inner_transport = transport

            counting_transport = _BudgetCountingTransport(inner_transport, self.stats)
            retry_policy = RetryPolicy(
                max_retries=self.max_retries,
                backoff_initial=0.25 if mode == "live" else 0.0,
                backoff_max=2.0 if mode == "live" else 0.0,
                backoff_jitter=0.0,
                timeout=self.timeout * (self.max_retries + 1),
            )
            self._client = TypeSafeClient(
                api_key=self._api_key,
                model=self.model_requested,
                retry=retry_policy,
                timeout=self.timeout,
                transport=counting_transport,
            )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def assert_replay_consumed(self) -> None:
        """Fail clearly if any non-WAIT replay events were left unused."""
        remaining = [
            e for e in self.replay_events[self._replay_cursor :]
            if e.get("decision_source") != "forced_local_wait"
        ]
        if remaining:
            raise ValueError(f"Unused replay records remaining: {len(remaining)} unconsumed event(s).")

    def _next_replay_event(self, req: dict[str, Any]) -> dict[str, Any]:
        while self._replay_cursor < len(self.replay_events):
            ev = self.replay_events[self._replay_cursor]
            if ev.get("decision_source") == "forced_local_wait":
                self._replay_cursor += 1
                continue
            self._replay_cursor += 1

            # Support both new ordered replay events (request_fingerprint) and legacy traces.json
            if "request_fingerprint" in ev:
                if ev["request_fingerprint"] != req["request_fingerprint"]:
                    raise ValueError(
                        f"Replay request_fingerprint mismatch at occurrence {self._replay_cursor - 1}: "
                        f"expected {ev['request_fingerprint']!r}, got {req['request_fingerprint']!r}"
                    )
            else:
                ev_req = ev.get("request", {})
                if ev_req.get("state") != req["state"] or ev_req.get("criteria_keys") != req["feasible_actions"]:
                    raise ValueError(
                        f"Replay state/criteria mismatch at legacy trace index {self._replay_cursor - 1}."
                    )
            return ev

        raise ValueError(
            f"Replay exhausted at occurrence {self._replay_cursor}: no record for fingerprint={req['request_fingerprint']!r}"
        )

    def decide(
        self,
        profile: TraitProfile,
        perceived_state: Any,
        feasible_mask: dict[str, bool],
        rng: np.random.Generator,
        config: dict[str, Any],
    ) -> DecisionResult:
        for act, flag in feasible_mask.items():
            if not isinstance(flag, bool):
                raise ValueError(f"feasible_mask[{act!r}] must be a boolean, got {flag!r}")
        if not feasible_mask.get("WAIT", False):
            raise ValueError("WAIT must remain feasible in feasible_mask.")

        req = build_sanitized_jev_request(
            profile=profile,
            perceived_state=perceived_state,
            feasible_mask=feasible_mask,
            config=config,
            model_requested=self.model_requested,
            template_version=self.template_version,
        )
        feasible_actions: list[str] = req["feasible_actions"]

        if feasible_actions == ["WAIT"]:
            self.stats.forced_wait_calls += 1
            probs = {a: (1.0 if a == "WAIT" else 0.0) for a in ALL_ACTIONS}
            logits = {a: (0.0 if a == "WAIT" else -np.inf) for a in ALL_ACTIONS}
            self.traces.append(
                {
                    "occurrence_index": len(self.traces),
                    "request_fingerprint": req["request_fingerprint"],
                    "condition": self.condition,
                    "decision_source": "forced_local_wait",
                    "request": {"state": req["state"], "criteria_keys": feasible_actions},
                    "response": None,
                    "selected_action": "WAIT",
                }
            )
            return DecisionResult(
                action="WAIT",
                follow_source=None,
                logits=logits,
                probabilities=probs,
                active_terms={
                    "chosen_action_terms": {},
                    "intents": {"impose_cost_intent": False, "rule_disregard_intent": False, "confront_intent": False},
                    "diagnostics": {
                        "decision_source": "forced_local_wait",
                        "derived_log_probabilities": False,
                        "template_version": self.template_version,
                    },
                },
            )

        if self.mode == "replay":
            ev = self._next_replay_event(req)
            resp_data = ev["response"]
            if not isinstance(resp_data, dict):
                raise ValueError("Replay event missing response payload.")
            if resp_data.get("model_resolved"):
                self.stats.models_resolved.add(str(resp_data["model_resolved"]))
            self.stats.replayed_calls += 1
            decision_source = "replay"
        else:
            assert self._client is not None
            attempts_before = self.stats.outbound_attempts
            t0 = time.perf_counter()
            try:
                response = self._client.system_one(
                    state=req["state"],
                    questions={"action": Choice(instructions=CHOICE_INSTRUCTIONS, criteria=req["criteria"])},
                    model=self.model_requested,
                )
            except (TypeSafeError, BudgetExhaustedError, Exception) as exc:
                attempts_used = self.stats.outbound_attempts - attempts_before
                if attempts_used > 1:
                    self.stats.retry_count += attempts_used - 1
                self.stats.failures.append(
                    {
                        "request_fingerprint": req["request_fingerprint"],
                        "attempts": attempts_used,
                        "error_type": type(exc).__name__,
                        "error": sanitize_text(str(exc), self._api_key),
                    }
                )
                raise

            latency_ms = (time.perf_counter() - t0) * 1000.0
            attempts_used = self.stats.outbound_attempts - attempts_before
            if attempts_used > 1:
                self.stats.retry_count += attempts_used - 1

            if self.mode == "live":
                self.stats.live_calls += 1
                decision_source = "live"
            else:
                self.stats.mocked_calls += 1
                decision_source = "mock"

            self.stats.latencies_ms.append(latency_ms)
            self.stats.models_resolved.add(str(response.model))
            in_tok = int(response.usage.input_tokens or 0)
            out_tok = int(response.usage.output_tokens or 0)
            self.stats.total_input_tokens += in_tok
            self.stats.total_output_tokens += out_tok

            ans = response.answers.get("action")
            if not isinstance(ans, ChoiceAnswer):
                err_msg = f"Expected ChoiceAnswer for 'action', got {type(ans).__name__}"
                self.stats.failures.append(
                    {"request_fingerprint": req["request_fingerprint"], "attempts": attempts_used, "error_type": "ValueError", "error": err_msg}
                )
                raise ValueError(err_msg)

            resp_data = {
                "model_resolved": str(response.model),
                "choice": str(ans.choice),
                "confidence": float(ans.confidence),
                "probabilities": {str(k): float(v) for k, v in ans.probabilities.items()},
                "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
                "latency_ms": round(latency_ms, 2),
            }

        # Validate returned distribution over feasible actions (record invalid responses as failures)
        try:
            raw_probs: dict[str, float] = resp_data.get("probabilities", {})
            if not isinstance(raw_probs, dict) or not raw_probs:
                raise ValueError("Jev response returned empty probability support.")

            unexpected = set(raw_probs.keys()) - set(feasible_actions)
            if unexpected:
                raise ValueError(f"Jev response returned unexpected/infeasible action(s): {sorted(unexpected)}")
            missing = set(feasible_actions) - set(raw_probs.keys())
            if missing:
                raise ValueError(f"Jev response missing feasible action(s): {sorted(missing)}")

            feasible_probs = []
            for act in feasible_actions:
                pv = raw_probs[act]
                if isinstance(pv, bool) or not isinstance(pv, (int, float)) or not np.isfinite(pv) or pv < 0.0:
                    raise ValueError(f"Jev response has invalid probability for {act!r}: {pv!r}")
                feasible_probs.append(float(pv))

            total_p = sum(feasible_probs)
            if not np.isfinite(total_p) or total_p <= 0.0:
                raise ValueError("Jev response probabilities have zero total mass over legal support.")
        except ValueError as exc:
            if self.mode != "replay":
                self.stats.failures.append(
                    {
                        "request_fingerprint": req["request_fingerprint"],
                        "attempts": 1,
                        "error_type": "InvalidResponseError",
                        "error": sanitize_text(str(exc), self._api_key),
                    }
                )
            raise

        norm_feasible = [p / total_p for p in feasible_probs]
        full_probs = {a: 0.0 for a in ALL_ACTIONS}
        full_logits = {a: -np.inf for a in ALL_ACTIONS}
        for act, p in zip(feasible_actions, norm_feasible):
            full_probs[act] = float(p)
            full_logits[act] = float(math.log(max(p, 1e-12)))

        chosen_action = str(rng.choice(feasible_actions, p=np.asarray(norm_feasible, dtype=float)))

        follow_source: str | None = None
        if chosen_action == "FOLLOW":
            w_crew = float(req["follow_weights"]["crew"])
            w_crowd = float(req["follow_weights"]["crowd"])
            if w_crew + w_crowd <= 0.0:
                raise ValueError("FOLLOW selected when no positive local follow source is available.")
            p_crew = w_crew / (w_crew + w_crowd)
            follow_source = "crew" if rng.random() < p_crew else "crowd"

        pol_cfg = config.get("policy", {})
        extensions_enabled = bool(pol_cfg.get("extensions_enabled", False))
        selected_intents = {
            "impose_cost_intent": bool(
                chosen_action == "BOARD"
                and extensions_enabled
                and profile.cost_imposition > 0.0
                and perceived_state.threat > 0.0
            ),
            "rule_disregard_intent": bool(
                chosen_action == "BOARD"
                and extensions_enabled
                and profile.rule_disregard > 0.0
                and (1.0 - perceived_state.visible_guidance) > 0.0
            ),
            "confront_intent": bool(chosen_action == "CONFRONT" and extensions_enabled),
        }

        occ_idx = len(self.recorded_events)
        ordered_record = {
            "occurrence_index": occ_idx,
            "request_fingerprint": req["request_fingerprint"],
            "template_version": self.template_version,
            "instructions_sha256": req["instructions_sha256"],
            "model_requested": self.model_requested,
            "condition": self.condition,
            "decision_source": decision_source,
            "request": {
                "state": req["state"],
                "criteria": req["criteria"],
                "criteria_keys": feasible_actions,
            },
            "response": resp_data,
            "selected_action": chosen_action,
            "follow_source": follow_source,
        }
        self.recorded_events.append(ordered_record)
        self.traces.append(ordered_record)

        return DecisionResult(
            action=chosen_action,
            follow_source=follow_source,
            logits=full_logits,
            probabilities=full_probs,
            active_terms={
                "chosen_action_terms": {"jev_top_choice": resp_data.get("choice"), "jev_confidence": resp_data.get("confidence")},
                "intents": selected_intents,
                "diagnostics": {
                    "decision_source": decision_source,
                    "derived_log_probabilities": True,
                    "template_version": self.template_version,
                    "model_requested": self.model_requested,
                    "model_resolved": resp_data.get("model_resolved"),
                    "request_fingerprint": req["request_fingerprint"],
                    "occurrence_index": occ_idx,
                },
            },
        )
