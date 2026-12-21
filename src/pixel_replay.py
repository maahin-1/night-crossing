"""Frame export for the local, omniscient evacuation spectator."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

import httpx2
import numpy as np

from src.jev import JevSystem1Policy
from src.simulator import SimulationEngine, validate_decision_result


def make_spectator_mock_transport() -> httpx2.MockTransport:
    """Deterministic offline TypeSafe mock transport for the /pixel spectator."""
    action_weights = {
        "BOARD": 0.62,
        "MOVE": 0.52,
        "FOLLOW": 0.24,
        "REUNITE": 0.16,
        "HELP": 0.14,
        "CONFRONT": 0.08,
        "WAIT": 0.06,
    }

    def _handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content.decode("utf-8"))
        q_opts = (payload.get("questions") or {}).get("action", {}).get("criteria") or {}
        criteria = list(q_opts.keys()) or payload.get("criteria_keys") or ["WAIT"]
        raw = {k: action_weights.get(k, 0.1) for k in criteria}
        total = sum(raw.values()) or 1.0
        probs = {k: round(v / total, 6) for k, v in raw.items()}
        # Normalize rounding residual onto the top-weight feasible action
        top_key = max(probs, key=lambda k: probs[k])
        probs[top_key] = round(probs[top_key] + (1.0 - sum(probs.values())), 6)
        return httpx2.Response(
            200,
            json={
                "model": "jev-mock-system1-v1",
                "usage": {"input_tokens": 120, "output_tokens": 16},
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": top_key,
                        "confidence": float(probs.get(top_key, 0.0)),
                        "probabilities": probs,
                    }
                },
            },
        )

    return httpx2.MockTransport(_handler)


def _frame(
    engine: SimulationEngine,
    names: dict[str, str],
    events: dict[str, dict[str, Any]],
    forced_wait: set[str],
    agent_sources: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    agents = []
    sources = agent_sources or {}
    for agent in engine.agents:
        event = events.get(agent.id, {})
        src_info = sources.get(agent.id, {})
        is_forced = agent.id in forced_wait
        default_source = "forced_local_wait" if is_forced else ("local_policy" if event else None)
        agents.append(
            {
                "id": agent.id,
                "name": names.get(agent.id, agent.id).removesuffix(" (You)").removesuffix(" (Kin)"),
                "archetype": agent.profile.archetype,
                "node": agent.node,
                "status": agent.status,
                "stress": round(float(agent.stress), 4),
                "cumulative_hazard": round(float(agent.cumulative_hazard), 4),
                "cooldown": agent.action_cooldown,
                "terminal_reason": agent.terminal_reason,
                "boarded_pool_id": agent.boarded_pool_id,
                "action": event.get("intent"),
                "resolution": event.get("resolution"),
                "probabilities": event.get("probabilities"),
                "follow_source": event.get("follow_source"),
                "forced_wait": is_forced,
                "decision_source": src_info.get("decision_source", default_source),
                "model_id": src_info.get("model_id"),
                "model_requested": src_info.get("model_requested"),
                "fallback_reason": src_info.get("fallback_reason"),
            }
        )
    counts = Counter(agent["status"] for agent in agents)
    return {
        "tick": engine.current_tick,
        "finished": engine.finished,
        "agents": agents,
        "counts": {status: counts[status] for status in ("active", "safe", "not_safe")},
        "pools": [
            {
                "id": pool.id,
                "node": pool.node,
                "capacity": pool.capacity,
                "remaining": pool.remaining,
                "open": pool.is_open(engine.current_tick),
            }
            for pool in engine.world.rescue_pools.values()
        ],
    }


def build_pixel_replay(
    engine: SimulationEngine,
    names: dict[str, str],
    *,
    policy_mode: str = "local",
    jev_target_id: str = "g_01",
    jev_cap: int = 6,
    jev_transport: httpx2.BaseTransport | None = None,
) -> dict[str, Any]:
    """Run a fresh spectator engine (local or offline Jev mock for one NPC) and export frames."""
    if policy_mode not in {"local", "jev_mock"}:
        raise ValueError(f"Unsupported pixel policy_mode: {policy_mode!r}")

    frames = [_frame(engine, names, {}, set())]
    jev_policy: JevSystem1Policy | None = None
    jev_rng = np.random.default_rng(int(engine.scenario_cfg["seed"]) + 50000)
    eligible_ticks = 0
    jev_decisions = 0
    fallback_decisions = 0
    forced_wait_ticks = 0
    resolved_model: str | None = None

    if policy_mode == "jev_mock":
        jev_policy = JevSystem1Policy(
            mode="mock",
            model_requested="jev-latest",
            condition="pixel_spectator_offline",
            max_attempts=jev_cap,
            max_retries=0,
            transport=jev_transport if jev_transport is not None else make_spectator_mock_transport(),
            allow_live=False,
        )

    try:
        while not engine.finished:
            _, _, states, masks = engine.observe_current_tick()
            forced_wait = {agent_id for agent_id, mask in masks.items() if sum(mask.values()) == 1}
            overrides = None
            agent_sources: dict[str, dict[str, Any]] = {}

            if jev_policy is not None and jev_target_id in states:
                target_agent = engine.agent_by_id[jev_target_id]
                target_mask = masks[jev_target_id]
                if sum(target_mask.values()) == 1:
                    forced_wait_ticks += 1
                    agent_sources[jev_target_id] = {
                        "decision_source": "forced_local_wait",
                        "model_id": None,
                        "fallback_reason": None,
                    }
                else:
                    eligible_ticks += 1
                    if eligible_ticks <= jev_cap:
                        try:
                            res = jev_policy.decide(
                                profile=target_agent.profile,
                                perceived_state=states[jev_target_id],
                                feasible_mask=target_mask,
                                rng=jev_rng,
                                config=engine.policy_cfg,
                            )
                            validate_decision_result(res, target_mask)
                            diag = res.active_terms.get("diagnostics") or {}
                            model_id = str(diag.get("model_resolved") or jev_policy.model_requested)
                            resolved_model = model_id
                            jev_decisions += 1
                            # Note: when an override is accepted for jev_target_id, step_tick skips
                            # self.pol.decide for this agent (consuming 0 draws from engine.streams["decision"]),
                            # which shifts subsequent shared-stream draws for later passengers (g_02..g_07).
                            overrides = {jev_target_id: res}
                            agent_sources[jev_target_id] = {
                                "decision_source": "jev_mock",
                                "model_id": model_id,
                                "model_requested": jev_policy.model_requested,
                                "fallback_reason": None,
                            }
                        except Exception as exc:
                            # Leave jev_target_id out of overrides so step_tick samples her in canonical order.
                            fallback_decisions += 1
                            agent_sources[jev_target_id] = {
                                "decision_source": "local_fallback",
                                "model_id": None,
                                "model_requested": jev_policy.model_requested,
                                "fallback_reason": type(exc).__name__,
                            }
                    else:
                        # Cap reached: leave jev_target_id out of overrides for canonical local sampling.
                        fallback_decisions += 1
                        agent_sources[jev_target_id] = {
                            "decision_source": "local_fallback",
                            "model_id": None,
                            "model_requested": jev_policy.model_requested,
                            "fallback_reason": "cap_reached",
                        }

            trace_start = len(engine.trace_events)
            engine.step_tick(override_intents=overrides)
            events = {event["agent_id"]: event for event in engine.trace_events[trace_start:]}
            frames.append(_frame(engine, names, events, forced_wait, agent_sources=agent_sources))
    finally:
        if jev_policy is not None:
            jev_policy.close()

    jev_pilot = None
    if policy_mode == "jev_mock":
        jev_pilot = {
            "target_agent_id": jev_target_id,
            "target_name": names.get(jev_target_id, jev_target_id).removesuffix(" (You)").removesuffix(" (Kin)"),
            "cap": jev_cap,
            "eligible_ticks": eligible_ticks,
            "jev_decisions": jev_decisions,
            "fallback_decisions": fallback_decisions,
            "forced_wait_ticks": forced_wait_ticks,
            "model_id": resolved_model,
            "model_requested": jev_policy.model_requested if jev_policy is not None else None,
        }

    return {
        "schema_version": "1",
        "seed": engine.scenario_cfg["seed"],
        "scenario_id": engine.world.scenario_id,
        "policy": policy_mode,
        "jev_pilot": jev_pilot,
        "horizon_ticks": engine.horizon,
        "frames": frames,
        "outcome": {
            "counts": frames[-1]["counts"],
            "group_outcomes": engine.summary()["group_outcomes"],
        },
    }
