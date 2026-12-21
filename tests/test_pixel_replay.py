"""Verify the read-only spectator API matches the shared simulator."""

from __future__ import annotations

import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from src.game_server import GameApp, make_http_handler


def test_pixel_frames_match_engine_and_do_not_create_game_sessions() -> None:
    app = GameApp()
    payload = app.pixel_replay("baseline_abstract", 42)
    assert payload == app.pixel_replay("baseline_abstract", 42)
    assert payload["policy"] == "local"
    frames = payload["frames"]
    assert [frame["tick"] for frame in frames] == list(range(len(frames)))
    assert frames[0]["counts"] == {"active": 8, "safe": 0, "not_safe": 0}
    assert all(agent["action"] is None for agent in frames[0]["agents"])

    game = app._new_engine("balanced_responder", "baseline_abstract", 42)
    while not game.finished:
        game.step_tick()
    expected = game.summary()["outcomes"]

    assert frames[-1]["finished"]
    assert frames[-1]["counts"]["active"] == 0
    assert [agent["status"] for agent in frames[-1]["agents"]] == [row["status"] for row in expected]
    assert payload["outcome"]["counts"]["safe"] == sum(row["safe"] for row in expected)
    for frame in frames[1:]:
        for agent in frame["agents"]:
            if agent["forced_wait"]:
                assert agent["action"] == "WAIT"
                assert agent["probabilities"]["WAIT"] == 1.0


def test_limited_lifeboats_and_delayed_boarding() -> None:
    app = GameApp()
    limited = app.pixel_replay("limited_lifeboats", 42)
    assert limited["scenario_id"] == "limited_lifeboats"
    assert limited["frames"][0]["pools"][0]["capacity"] == 2
    assert limited["outcome"]["counts"]["safe"] == 2

    delayed = app.pixel_replay("delayed_boarding", 42)
    assert delayed["scenario_id"] == "delayed_boarding"
    assert delayed["frames"][0]["pools"][0]["capacity"] == 4
    assert all(not frame["pools"][0]["open"] for frame in delayed["frames"][:14])
    assert delayed["frames"][14]["pools"][0]["open"] is True
    assert delayed["outcome"]["counts"]["safe"] != 0

    baseline = app.pixel_replay("baseline_abstract", 42)
    assert baseline["frames"][0]["pools"][0]["capacity"] == 4
    assert baseline["outcome"]["counts"]["safe"] == 4
    assert baseline["frames"][5]["pools"][0]["open"] is True
    assert delayed["frames"] != baseline["frames"]


def test_pixel_jev_mock_caps_elena_and_falls_back_cleanly() -> None:
    import httpx2

    app = GameApp()
    local_run = app.pixel_replay("baseline_abstract", 42, policy_mode="local")
    jev_run = app.pixel_replay("baseline_abstract", 42, policy_mode="jev_mock")
    assert jev_run["policy"] == "jev_mock"
    pilot = jev_run["jev_pilot"]
    assert pilot["target_agent_id"] == "g_01"
    assert pilot["cap"] == 6
    assert 1 <= pilot["jev_decisions"] <= 6
    assert pilot["jev_decisions"] + pilot["fallback_decisions"] == pilot["eligible_ticks"]
    assert pilot["model_requested"] == "jev-latest"
    assert pilot["model_id"] == "jev-mock-system1-v1"

    elena_frames = [
        next(a for a in frame["agents"] if a["id"] == "g_01")
        for frame in jev_run["frames"][1:]
        if next(a for a in frame["agents"] if a["id"] == "g_01")["decision_source"] is not None
    ]
    jev_elena = [a for a in elena_frames if a["decision_source"] == "jev_mock"]
    assert jev_elena
    assert all(a["model_id"] == "jev-mock-system1-v1" for a in jev_elena)
    assert all(a["model_requested"] == "jev-latest" for a in jev_elena)
    for frame in jev_run["frames"][1:]:
        for agent in frame["agents"]:
            if agent["id"] != "g_01" and agent["decision_source"] is not None:
                assert agent["decision_source"] in {"local_policy", "forced_local_wait"}

    # Intentionally distinct requested vs resolved model ID
    distinct_transport = httpx2.MockTransport(
        lambda req: httpx2.Response(
            200,
            json={
                "model": "jev-resolved-distinct-2026",
                "usage": {"input_tokens": 100, "output_tokens": 12},
                "answers": {
                    "action": {
                        "type": "choice",
                        "choice": "WAIT",
                        "confidence": 1.0,
                        "probabilities": {
                            k: (1.0 if k == "WAIT" else 0.0)
                            for k in ((json.loads(req.content.decode()).get("questions") or {}).get("action", {}).get("criteria") or {"WAIT": ""})
                        },
                    }
                },
            },
        )
    )
    distinct_run = app.pixel_replay("baseline_abstract", 42, policy_mode="jev_mock", jev_transport=distinct_transport)
    assert distinct_run["jev_pilot"]["model_requested"] == "jev-latest"
    assert distinct_run["jev_pilot"]["model_id"] == "jev-resolved-distinct-2026"

    # Failing transport falls back in canonical local decision order: trajectory matches all-local run
    failing_transport = httpx2.MockTransport(lambda req: httpx2.Response(500, json={"error": "boom"}))
    fb_run = app.pixel_replay("baseline_abstract", 42, policy_mode="jev_mock", jev_transport=failing_transport)
    assert fb_run["jev_pilot"]["jev_decisions"] == 0
    assert fb_run["jev_pilot"]["fallback_decisions"] == fb_run["jev_pilot"]["eligible_ticks"]
    assert fb_run["frames"][-1]["finished"] is True
    assert len(fb_run["frames"]) == len(local_run["frames"])
    for f_local, f_fb in zip(local_run["frames"], fb_run["frames"]):
        for a_loc, a_fb in zip(f_local["agents"], f_fb["agents"]):
            assert (a_fb["action"], a_fb["follow_source"], a_fb["node"], a_fb["status"]) == (
                a_loc["action"], a_loc["follow_source"], a_loc["node"], a_loc["status"]
            )

    # Invalid/unmasked Jev response is rejected before step_tick and takes the same canonical fallback
    unmasked_transport = httpx2.MockTransport(
        lambda req: httpx2.Response(
            200,
            json={
                "model": "jev-bad-action",
                "answers": {"action": {"type": "choice", "choice": "BOARD", "confidence": 1.0, "probabilities": {"BOARD": 1.0}}},
            },
        )
    )
    bad_run = app.pixel_replay("baseline_abstract", 42, policy_mode="jev_mock", jev_transport=unmasked_transport)
    assert bad_run["jev_pilot"]["jev_decisions"] == 0
    for f_local, f_bad in zip(local_run["frames"], bad_run["frames"]):
        for a_loc, a_bad in zip(f_local["agents"], f_bad["agents"]):
            assert (a_bad["action"], a_bad["follow_source"], a_bad["node"], a_bad["status"]) == (
                a_loc["action"], a_loc["follow_source"], a_loc["node"], a_loc["status"]
            )


def test_pixel_replay_http_validates_inputs() -> None:
    app = GameApp()
    with ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(app)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_address[1]}"
        base = origin + "/api/pixel/replay"
        try:
            with urlopen(origin + "/pixel", timeout=5) as response:
                assert response.headers.get_content_type() == "text/html"
                assert b"/assets/pixel-scene.js" in response.read()
            with urlopen(origin + "/assets/pixel-scene.js", timeout=5) as response:
                assert response.headers.get_content_type() == "text/javascript"
                assert response.read()
            with urlopen(base + "?seed=0&scenario=baseline_no_confrontation", timeout=5) as response:
                payload = json.load(response)
            assert payload["seed"] == 0
            assert payload["scenario_id"] == "baseline_no_confrontation"
            assert payload["frames"][-1]["finished"]
            with urlopen(base + "?seed=42&scenario=baseline_abstract&policy=jev_mock", timeout=5) as response:
                jev_payload = json.load(response)
            assert jev_payload["policy"] == "jev_mock"
            assert jev_payload["jev_pilot"]["jev_decisions"] <= 6
            for query in ("?seed=-1", "?seed=1.5", "?seed=9007199254740992", "?scenario=missing", "?policy=live"):
                with pytest.raises(HTTPError) as exc:
                    urlopen(base + query, timeout=5)
                assert exc.value.code == 400
        finally:
            server.shutdown()
            thread.join()
