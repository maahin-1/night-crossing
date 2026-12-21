"""On-demand sessions for the Night Crossing live spectator."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from typing import Any

from src.pixel_replay import _frame
from src.policy import PerceivedState
from src.simulator import SimulationEngine


DEFAULT_ROSTER = (
    "balanced_responder",
    "family_protector",
    "cooperative_leader",
    "authority_follower",
    "crowd_follower",
    "hesitant_responder",
    "self_preserver",
    "balanced_responder",
)


class LiveRunError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class LiveSetup:
    seed: int
    seats: int
    deadline_ticks: int
    profiles: tuple[str, ...]
    scenario: str = "baseline_abstract"

    @classmethod
    def parse(cls, body: dict[str, Any], valid_profiles: set[str]) -> LiveSetup:
        def number(key: str, default: int, minimum: int, maximum: int) -> int:
            value = body.get(key, default)
            if type(value) is not int or not minimum <= value <= maximum:
                raise LiveRunError(
                    HTTPStatus.BAD_REQUEST,
                    f"{key} must be an integer from {minimum} through {maximum}.",
                )
            return value

        count = number("passengers", 8, 2, 16)
        profiles = body.get("profiles", [DEFAULT_ROSTER[i % len(DEFAULT_ROSTER)] for i in range(count)])
        if (
            not isinstance(profiles, list)
            or len(profiles) != count
            or any(not isinstance(profile, str) or profile not in valid_profiles for profile in profiles)
        ):
            raise LiveRunError(HTTPStatus.BAD_REQUEST, f"Assign one supported personality type to each of the {count} passengers.")
        scenario = body.get("scenario", "baseline_abstract")
        if scenario not in ("baseline_abstract", "delayed_boarding", "baseline_no_confrontation"):
            raise LiveRunError(HTTPStatus.BAD_REQUEST, "Unknown live evacuation scenario.")
        return cls(
            seed=number("seed", 42, 0, 2**53 - 1),
            seats=number("seats", min(4, count - 1), 1, count - 1),
            deadline_ticks=number("deadline_ticks", 35, 15 if scenario == "delayed_boarding" else 6, 100),
            profiles=tuple(profiles),
            scenario=scenario,
        )


@dataclass
class _LiveRun:
    engine: SimulationEngine
    names: dict[str, str]
    lock: Any = field(default_factory=threading.Lock, repr=False)
    latest: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        _, _, states, _ = self.engine.observe_current_tick()
        self.set_frame({}, set(), states)

    def set_frame(
        self,
        events: dict[str, dict[str, Any]],
        forced_wait: set[str],
        states: dict[str, PerceivedState],
    ) -> None:
        self.latest = _frame(self.engine, self.names, events, forced_wait)
        self.latest["deadline_pressure"] = self.engine.deadline_pressure
        for agent in self.latest["agents"]:
            state = states.get(agent["id"])
            agent["cues"] = asdict(state) if state is not None else None

    def advance(self) -> None:
        _, _, states, masks = self.engine.observe_current_tick()
        forced_wait = {agent_id for agent_id, mask in masks.items() if sum(mask.values()) == 1}
        trace_start = len(self.engine.trace_events)
        self.engine.step_tick()
        events = {event["agent_id"]: event for event in self.engine.trace_events[trace_start:]}
        self.set_frame(events, forced_wait, states)

    def payload(self, session_id: str) -> dict[str, Any]:
        return {
            "session_id": session_id,
            "deadline_ticks": self.engine.horizon,
            "scenario_id": self.engine.world.scenario_id,
            "frame": self.latest,
            "outcome": (
                {
                    "counts": self.latest["counts"],
                    "group_outcomes": self.engine.summary()["group_outcomes"],
                }
                if self.engine.finished
                else None
            ),
        }


class PixelLiveRuns:
    def __init__(self, max_sessions: int = 64) -> None:
        self._runs: OrderedDict[str, _LiveRun] = OrderedDict()
        self._lock = threading.Lock()
        self._max_sessions = max_sessions

    def start(self, engine: SimulationEngine, names: dict[str, str]) -> dict[str, Any]:
        session_id = uuid.uuid4().hex
        run = _LiveRun(engine, names)
        initial = run.payload(session_id)
        with self._lock:
            self._runs[session_id] = run
            if len(self._runs) > self._max_sessions:
                self._runs.popitem(last=False)
        return initial

    def step(self, session_id: Any, tick: Any) -> dict[str, Any]:
        if not isinstance(session_id, str) or not session_id or type(tick) is not int or tick < 0:
            raise LiveRunError(HTTPStatus.BAD_REQUEST, "A session ID and a non-negative integer tick are required.")
        with self._lock:
            run = self._runs.get(session_id)
            if run is None:
                raise LiveRunError(HTTPStatus.NOT_FOUND, "This live session has expired. Start a new evacuation.")
            self._runs.move_to_end(session_id)

        with run.lock:
            expected = run.engine.current_tick
            # Retry the most recent request without advancing the simulation again.
            if tick == expected - 1:
                return run.payload(session_id)
            if tick != expected:
                raise LiveRunError(HTTPStatus.CONFLICT, f"Expected tick {expected}.")
            if run.engine.finished:
                raise LiveRunError(HTTPStatus.CONFLICT, "This evacuation has finished.")
            run.advance()
            return run.payload(session_id)
