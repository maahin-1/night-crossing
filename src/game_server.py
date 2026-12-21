"""Loopback-only Night Crossing server."""
from __future__ import annotations

import argparse
import copy
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np

from src.pixel_live import LiveRunError, LiveSetup, PixelLiveRuns
from src.pixel_replay import build_pixel_replay
from src.simulator import SimulationEngine
from src.traits import load_policy_config, sample_profile
from src.world import AgentSpec, load_scenario_config

SCENARIO_PATHS = {
    "baseline_abstract": "configs/scenario_baseline.yaml",
    "baseline_no_confrontation": "configs/scenario_no_confrontation.yaml",
}

FICTIONAL_NAMES = {
    "g_00": "Rowan Vance (You)",
    "g_01": "Elena Vance (Kin)",
    "g_02": "Maren Solis",
    "g_03": "Julian Thorne",
    "g_04": "Tessa Brooks",
    "g_05": "Darius Pike",
    "g_06": "Sora Lin",
    "g_07": "Nolan Reed",
}

class GameAPIError(Exception):
    """Structured HTTP error for invalid or duplicate game requests."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class GameApp:
    """In-memory session manager and JSON API for the Package 6 browser game."""

    def __init__(self, policy_path: str | Path = "configs/policy.yaml") -> None:
        self.policy_path = Path(policy_path)
        self.base_policy_cfg = load_policy_config(self.policy_path)
        self.pixel_live_runs = PixelLiveRuns()

    def _new_engine(
        self,
        profile_name: str,
        scenario_id: str,
        seed: int,
        *,
        limited_lifeboats: bool = False,
        delayed_boarding: bool = False,
        live_setup: LiveSetup | None = None,
    ) -> SimulationEngine:
        if scenario_id not in SCENARIO_PATHS:
            raise GameAPIError(HTTPStatus.BAD_REQUEST, f"Unknown scenario_id: {scenario_id!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise GameAPIError(HTTPStatus.BAD_REQUEST, f"seed must be a non-negative integer, got {seed!r}")

        valid_profiles = set(self.base_policy_cfg["profiles"]["archetypes"].keys()) | {"neutral"}
        if profile_name not in valid_profiles:
            raise GameAPIError(HTTPStatus.BAD_REQUEST, f"Unknown profile_name: {profile_name!r}")

        scen_cfg = load_scenario_config(SCENARIO_PATHS[scenario_id])
        scen_cfg["seed"] = seed
        if limited_lifeboats:
            scen_cfg["scenario_id"] = "limited_lifeboats"
            for pool in scen_cfg["rescue_pools"]:
                pool["capacity_fraction"] = 0.25
        if delayed_boarding:
            scen_cfg["scenario_id"] = "delayed_boarding"
            for pool in scen_cfg["rescue_pools"]:
                pool["open_tick"] = 14
        if live_setup is not None:
            scen_cfg["scenario_id"] = live_setup.scenario
            scen_cfg["horizon_ticks"] = live_setup.deadline_ticks
            pool = scen_cfg["rescue_pools"][0]
            pool["capacity"] = live_setup.seats
            if live_setup.scenario == "delayed_boarding":
                pool["open_tick"] = 14
            pool["close_tick"] = live_setup.deadline_ticks - 1
        pol_cfg = copy.deepcopy(self.base_policy_cfg)
        is_ext = self.base_policy_cfg["profiles"]["archetypes"].get(profile_name, {}).get("group") == "extended"
        pol_cfg["policy"]["extensions_enabled"] = bool(live_setup is not None or is_ext or scenario_id == "baseline_abstract")

        specs = [
            AgentSpec("g_00", "cabin_a", mobility=1.0, kin_links=("g_01",), partition_id="game", known_kin_nodes=(("g_01", "cabin_b"),)),
            AgentSpec("g_01", "cabin_b", mobility=0.85, kin_links=("g_00",), partition_id="game", known_kin_nodes=(("g_00", "cabin_a"),)),
            AgentSpec("g_02", "cabin_a", mobility=1.0, partition_id="game"),
            AgentSpec("g_03", "cabin_b", mobility=0.75, partition_id="game"),
            AgentSpec("g_04", "transit_1", mobility=1.0, partition_id="game"),
            AgentSpec("g_05", "transit_1", mobility=0.85, partition_id="game"),
            AgentSpec("g_06", "assembly_1", mobility=1.0, partition_id="game"),
            AgentSpec("g_07", "cabin_a", mobility=0.75, partition_id="game"),
        ]
        if live_setup is not None:
            starts = ("cabin_a", "cabin_b", "transit_1", "assembly_1")
            count = len(live_setup.profiles)
            specs = specs[:count] + [
                AgentSpec(f"g_{i:02}", starts[(i - 8) % len(starts)], partition_id="game")
                for i in range(8, count)
            ]

        # Sample NPCs deterministically from seed; sample player from chosen profile
        npc_rng = np.random.default_rng(seed)
        profiles = {}
        for index, sp in enumerate(specs):
            if live_setup is not None:
                profiles[sp.agent_id] = sample_profile(
                    np.random.default_rng(np.random.SeedSequence([seed, 173, index])),
                    pol_cfg,
                    mixture=live_setup.profiles[index],
                    profile_id=f"live_{sp.agent_id}",
                    include_extensions=True,
                )
            elif sp.agent_id == "g_00":
                profiles[sp.agent_id] = sample_profile(
                    np.random.default_rng(seed + 10000),
                    pol_cfg,
                    mixture=profile_name,
                    profile_id=f"player_{profile_name}",
                    include_extensions=pol_cfg["policy"]["extensions_enabled"],
                )
            else:
                profiles[sp.agent_id] = sample_profile(
                    npc_rng,
                    pol_cfg,
                    mixture="uniform_handoff",
                    profile_id=f"npc_{sp.agent_id}",
                    include_extensions=False,
                )

        return SimulationEngine(
            replicate_idx=0,
            agent_specs=specs,
            scenario_cfg=scen_cfg,
            policy_cfg=pol_cfg,
            profiles_override=profiles,
            record_trace=True,
            independent_decisions=live_setup is not None,
            deadline_pressure=live_setup is not None,
        )

    def start_pixel_live(self, body: dict[str, Any]) -> dict[str, Any]:
        setup = LiveSetup.parse(body, set(self.base_policy_cfg["profiles"]["archetypes"]))
        engine = self._new_engine(
            setup.profiles[0],
            "baseline_no_confrontation" if setup.scenario == "baseline_no_confrontation" else "baseline_abstract",
            setup.seed,
            live_setup=setup,
        )
        names = {agent.id: FICTIONAL_NAMES.get(agent.id, f"Passenger {i + 1}") for i, agent in enumerate(engine.agents)}
        return self.pixel_live_runs.start(engine, names)

    def pixel_replay(
        self,
        scenario_id: str,
        seed: int,
        policy_mode: str = "local",
        jev_transport: Any = None,
    ) -> dict[str, Any]:
        if policy_mode not in {"local", "jev_mock"}:
            raise GameAPIError(HTTPStatus.BAD_REQUEST, f"Unknown policy_mode: {policy_mode!r}")
        limited_lifeboats = scenario_id == "limited_lifeboats"
        delayed_boarding = scenario_id == "delayed_boarding"
        base_scenario = "baseline_abstract" if (limited_lifeboats or delayed_boarding) else scenario_id
        engine = self._new_engine(
            "balanced_responder",
            base_scenario,
            seed,
            limited_lifeboats=limited_lifeboats,
            delayed_boarding=delayed_boarding,
        )
        return build_pixel_replay(
            engine,
            FICTIONAL_NAMES,
            policy_mode=policy_mode,
            jev_transport=jev_transport,
        )


def make_http_handler(app: GameApp):
    base = Path(__file__).resolve().parent
    page = (base / "pixel_scene.html", "text/html; charset=utf-8")
    assets = {
        "/": page,
        "/pixel": page,
        "/assets/pixel-scene.js": (base / "pixel_scene.js", "text/javascript; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def send_content(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, payload: dict[str, Any]) -> None:
            self.send_content(status, json.dumps(payload).encode(), "application/json; charset=utf-8")

        def allowed_host(self) -> bool:
            port = self.server.server_address[1]
            if self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return True
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local server address."})
            return False

        def read_body(self) -> dict[str, Any]:
            if self.headers.get_content_type() != "application/json":
                raise GameAPIError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send an application/json request.")
            length = self.headers.get("Content-Length", "")
            if not length.isascii() or not length.isdecimal() or len(length) > 4:
                raise GameAPIError(HTTPStatus.BAD_REQUEST, "Invalid content length.")
            if int(length) > 4096:
                raise GameAPIError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request exceeds 4096 bytes.")
            try:
                data = json.loads(self.rfile.read(int(length)))
            except (ValueError, RecursionError) as exc:
                raise GameAPIError(HTTPStatus.BAD_REQUEST, "Invalid JSON body.") from exc
            if not isinstance(data, dict):
                raise GameAPIError(HTTPStatus.BAD_REQUEST, "JSON body must be an object.")
            return data

        def do_GET(self) -> None:
            if not self.allowed_host():
                return
            try:
                parsed = urlparse(self.path)
                if parsed.path in assets:
                    file, mime = assets[parsed.path]
                    self.send_content(HTTPStatus.OK, file.read_bytes(), mime)
                    return
                if parsed.path == "/api/pixel/replay":
                    query = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=8)
                    seed = query.get("seed", ["42"])[0]
                    if not seed.isascii() or not seed.isdecimal() or len(seed) > 16 or int(seed) > 2**53 - 1:
                        raise GameAPIError(HTTPStatus.BAD_REQUEST, "Invalid seed.")
                    replay = app.pixel_replay(query.get("scenario", ["baseline_abstract"])[0], int(seed),
                                              policy_mode=query.get("policy", ["local"])[0])
                    self.send_json(HTTPStatus.OK, replay)
                    return
                self.send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            except GameAPIError as exc:
                self.send_json(exc.status, {"error": exc.message})
            except ValueError:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid query."})

        def do_POST(self) -> None:
            if not self.allowed_host():
                return
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers["Host"]:
                self.send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local app origin."})
                return
            try:
                if self.path == "/api/pixel/live/start":
                    self.send_json(HTTPStatus.OK, app.start_pixel_live(self.read_body()))
                elif self.path == "/api/pixel/live/step":
                    body = self.read_body()
                    self.send_json(HTTPStatus.OK, app.pixel_live_runs.step(body.get("session_id"), body.get("tick")))
                else:
                    self.send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
            except GameAPIError as exc:
                self.send_json(exc.status, {"error": exc.message})
            except LiveRunError as exc:
                self.send_json(exc.status, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_http_handler(GameApp())) as server:
        print(f"Night Crossing: http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
