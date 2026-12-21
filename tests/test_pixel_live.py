"""Exercise the live spectator tick API and setup constraints."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from src.game_server import GameApp, make_http_handler
from src.pixel_live import DEFAULT_ROSTER, LiveRunError, LiveSetup


def test_deadline_changes_decision_cues_and_stress() -> None:
    app = GameApp()
    setup = LiveSetup(42, 4, 10, DEFAULT_ROSTER)
    pressured = app._new_engine(DEFAULT_ROSTER[0], "baseline_abstract", 42, live_setup=setup)
    control = app._new_engine(DEFAULT_ROSTER[0], "baseline_abstract", 42, live_setup=setup)
    control.deadline_pressure_enabled = False
    pressured.current_tick = control.current_tick = 8

    _, _, pressured_cues, _ = pressured.observe_current_tick()
    _, _, control_cues, _ = control.observe_current_tick()
    assert pressured_cues["g_00"].threat > control_cues["g_00"].threat
    assert pressured_cues["g_00"].ambiguity > control_cues["g_00"].ambiguity
    pressured.step_tick()
    control.step_tick()
    assert pressured.agent_by_id["g_00"].stress > control.agent_by_id["g_00"].stress


def test_extra_passenger_draws_do_not_shift_other_decisions() -> None:
    app = GameApp()
    setup = LiveSetup(42, 4, 35, DEFAULT_ROSTER)
    control = app._new_engine(DEFAULT_ROSTER[0], "baseline_abstract", 42, live_setup=setup)
    extra_draws = app._new_engine(DEFAULT_ROSTER[0], "baseline_abstract", 42, live_setup=setup)
    local_policy = extra_draws.pol

    class NoisyRowan:
        def decide(self, *, profile, perceived_state, feasible_mask, rng, config):
            decision = local_policy.decide(profile, perceived_state, feasible_mask, rng, config)
            if profile.profile_id == "live_g_00":
                rng.random(20)
            return decision

    extra_draws.pol = NoisyRowan()
    control.step_tick()
    extra_draws.step_tick()
    assert extra_draws.trace_events == control.trace_events


def test_live_setup_uses_a_custom_roster_and_sinks_on_configured_tick() -> None:
    app = GameApp()
    profiles = ["ruthless_self_preserver", "opportunistic_rule_breaker", "threat_reactive_aggressor"]
    profiles.extend(DEFAULT_ROSTER[3:])
    initial = app.start_pixel_live({"seed": 42, "seats": 3, "deadline_ticks": 6, "profiles": profiles})
    session_id = initial["session_id"]
    assert initial["deadline_ticks"] == 6
    assert initial["outcome"] is None
    assert initial["frame"]["tick"] == 0
    assert initial["frame"]["pools"][0]["capacity"] == 3
    assert [agent["archetype"] for agent in initial["frame"]["agents"]] == profiles
    assert all(agent["action"] is None and agent["cues"] for agent in initial["frame"]["agents"])

    for tick in range(6):
        frame = app.pixel_live_runs.step(session_id, tick)
        assert frame["frame"]["tick"] == tick + 1
        if tick < 5:
            assert frame["outcome"] is None
    assert frame["frame"]["finished"]
    assert frame["frame"]["deadline_pressure"] > initial["frame"]["deadline_pressure"]
    assert 0 <= frame["outcome"]["counts"]["safe"] <= 3
    assert frame["outcome"]["counts"]["active"] == 0
    assert any(agent["terminal_reason"] == "horizon" for agent in frame["frame"]["agents"])
    with pytest.raises(LiveRunError, match="finished"):
        app.pixel_live_runs.step(session_id, 6)


@pytest.mark.parametrize(
    "body",
    [{"seats": 8}, {"seats": 0}, {"deadline_ticks": 5}, {"seed": True}, {"profiles": ["neutral"] * 8}],
)
def test_invalid_live_setup_is_rejected(body: dict) -> None:
    with pytest.raises(LiveRunError) as exc:
        GameApp().start_pixel_live(body)
    assert exc.value.status == 400


@pytest.mark.parametrize("passengers,seats", [(2, 1), (12, 5), (16, 15)])
def test_live_population_and_seat_capacity(passengers: int, seats: int) -> None:
    app = GameApp()
    body = {"passengers": passengers, "seats": seats, "deadline_ticks": 20}
    live = app.start_pixel_live(body)
    assert len(live["frame"]["agents"]) == passengers
    assert live["frame"]["pools"][0]["capacity"] == seats
    while not live["frame"]["finished"]:
        live = app.pixel_live_runs.step(live["session_id"], live["frame"]["tick"])
    assert live["outcome"]["counts"]["safe"] <= seats
    assert sum(live["outcome"]["counts"].values()) == passengers
    with pytest.raises(LiveRunError, match="seats"):
        app.start_pixel_live({**body, "seats": passengers})


def test_live_delayed_boarding_opens_at_tick_fourteen() -> None:
    app = GameApp()
    live = app.start_pixel_live({"scenario": "delayed_boarding", "deadline_ticks": 18})
    assert live["scenario_id"] == "delayed_boarding"
    for tick in range(14):
        assert not live["frame"]["pools"][0]["open"]
        live = app.pixel_live_runs.step(live["session_id"], tick)
    assert live["frame"]["pools"][0]["open"]
    with pytest.raises(LiveRunError, match="deadline_ticks"):
        app.start_pixel_live({"scenario": "delayed_boarding", "deadline_ticks": 14})


def test_duplicate_live_step_is_idempotent_over_http() -> None:
    app = GameApp()
    with ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(app)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_address[1]}/api/pixel/live"

        def post(route: str, body: dict) -> dict:
            req = Request(
                origin + route,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=5) as response:
                return json.load(response)

        try:
            start = post("/start", {"seed": 0, "seats": 7, "deadline_ticks": 12})
            sid = start["session_id"]
            assert start["frame"]["tick"] == 0
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(post, "/step", {"session_id": sid, "tick": 0})
                retry = pool.submit(post, "/step", {"session_id": sid, "tick": 0})
                assert first.result() == retry.result()
                assert first.result()["frame"]["tick"] == 1
            second = post("/step", {"session_id": sid, "tick": 1})
            assert second["frame"]["tick"] == 2
            with pytest.raises(HTTPError) as exc:
                post("/step", {"session_id": sid, "tick": 0})
            assert exc.value.code == 409
        finally:
            server.shutdown()
            thread.join()
