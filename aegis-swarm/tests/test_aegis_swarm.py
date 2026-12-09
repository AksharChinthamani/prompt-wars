"""Comprehensive test suite for Aegis Swarm (Natural Team Roles, Zero-CartoDB Map, Copilot, SITREP, Persistence)."""

from __future__ import annotations

import asyncio
import os
import tempfile
import unittest

from fastapi.testclient import TestClient
from shapely.geometry import LineString, Polygon

from backend.config import Settings
from backend.database import Database
from backend.main import create_app
from backend.models import Coordinate, DisasterAlertRequest
from backend.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    SlidingWindowRateLimiter,
    retry_async,
)
from backend.services.routing_service import RoutingService
from backend.services.weather_service import WeatherService
from backend.simulator import MissionManager


class TestAegisSwarm(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.settings = Settings(
            db_path=self._tmp.name,
            use_mock_apis=True,
            simulation_tick_seconds=0.05,
            weather_cache_ttl_seconds=60,
            rate_limit_rpm=500,
        )
        self.db = Database(self._tmp.name, default_region="hyderabad")
        self.manager = MissionManager(db=self.db, settings=self.settings)
        self.app = create_app(manager=self.manager)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        asyncio.run(self.manager.shutdown())
        for suffix in ("", "-wal", "-shm"):
            path = self._tmp.name + suffix
            if os.path.exists(path):
                os.remove(path)

    def test_seed_database_and_region_switching(self) -> None:
        self.assertEqual(len(self.db.list_warehouses()), 3)
        self.assertEqual(len(self.db.list_vehicles()), 5)
        reg_resp = self.client.post("/api/regions/san_francisco/activate")
        self.assertEqual(reg_resp.status_code, 200)
        self.assertEqual(reg_resp.json()["active_region"], "san_francisco")

    def test_weather_ttl_cache(self) -> None:
        ws = WeatherService(self.settings)
        loc = Coordinate(lat=17.3850, lon=78.4867)
        first = asyncio.run(ws.assess_disaster_weather(loc, "flood", "Musi Basin"))
        second = asyncio.run(ws.assess_disaster_weather(loc, "flood", "Musi Basin"))
        self.assertFalse(first.cached)
        self.assertTrue(second.cached)

    def test_routing_avoids_danger_polygon(self) -> None:
        ws = WeatherService(self.settings)
        rs = RoutingService(self.settings)
        start = Coordinate(lat=17.4399, lon=78.4983)
        end = Coordinate(lat=17.3850, lon=78.4867)
        weather = asyncio.run(ws.assess_disaster_weather(end, "flood", "Musi Basin"))
        route = asyncio.run(rs.compute_safe_route(start, end, [weather.danger_polygon]))
        poly = Polygon([(c.lon, c.lat) for c in weather.danger_polygon])
        line = LineString([(c.lon, c.lat) for c in route.waypoints])
        self.assertFalse(line.crosses(poly))

    def test_full_mission_natural_roles_hitl_roadblock_copilot_and_sitrep(self) -> None:
        alert = DisasterAlertRequest(
            title="Flash Flood — Musi River Basin",
            zone_name="Musi River Basin — Sector 4",
            target_location=Coordinate(lat=17.3850, lon=78.4867),
        )
        resp = self.client.post("/api/missions/trigger", json=alert.model_dump(mode="json"))
        self.assertEqual(resp.status_code, 200)
        mission = resp.json()
        mission_id = mission["mission_id"]
        self.assertEqual(mission["phase"], "awaiting_human_approval")

        roles = {m["agent"] for m in mission["transcript"]}
        self.assertEqual(
            roles,
            {"Mission Lead", "Weather Desk", "Supply Ops", "Route Planner", "Fleet Dispatch"},
        )

        approve_resp = self.client.post(
            f"/api/missions/{mission_id}/approve",
            json={"approved": True, "operator_note": "Cleared to roll."},
        )
        self.assertEqual(approve_resp.status_code, 200)

        step_resp = self.client.post(f"/api/missions/{mission_id}/step")
        self.assertEqual(step_resp.status_code, 200)
        self.assertGreater(step_resp.json()["dispatch"]["progress_pct"], 0.0)

        mid_wp = step_resp.json()["route"]["waypoints"][len(step_resp.json()["route"]["waypoints"]) // 2]
        rb_resp = self.client.post(
            f"/api/missions/{mission_id}/roadblock",
            json={"name": "Bridge Closure", "location": mid_wp, "radius_km": 0.45},
        )
        self.assertEqual(rb_resp.status_code, 200)
        self.assertEqual(rb_resp.json()["replan_count"], 1)

        ask_resp = self.client.post(
            f"/api/missions/{mission_id}/ask",
            json={"question": "Why did we launch the drone?"},
        )
        self.assertEqual(ask_resp.status_code, 200)

        sitrep_resp = self.client.get(f"/api/missions/{mission_id}/sitrep")
        self.assertEqual(sitrep_resp.status_code, 200)
        self.assertIn("SITUATION", sitrep_resp.json()["report_markdown"].upper())

    def test_mission_persists_across_restart(self) -> None:
        resp = self.client.post(
            "/api/missions/trigger",
            json=DisasterAlertRequest(title="Persistence Check").model_dump(mode="json"),
        )
        mission_id = resp.json()["mission_id"]
        restarted = MissionManager(db=Database(self._tmp.name), settings=self.settings)
        self.assertIn(mission_id, restarted.missions)
        asyncio.run(restarted.shutdown())

    def test_circuit_breaker_and_rate_limiter(self) -> None:
        breaker = CircuitBreaker("test_api", failure_threshold=2, recovery_timeout_seconds=60)

        async def _fail():
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            asyncio.run(retry_async(_fail, retries=1, base_delay=0.01, breaker=breaker))
        self.assertTrue(breaker.is_open)
        with self.assertRaises(CircuitBreakerOpenError):
            asyncio.run(retry_async(_fail, retries=0, breaker=breaker))

        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
        self.assertTrue(limiter.allow("ip")[0])
        self.assertTrue(limiter.allow("ip")[0])
        self.assertFalse(limiter.allow("ip")[0])

    def test_web_ui_no_cartodb_no_judge_auto_demo_and_sse(self) -> None:
        self.assertEqual(self.client.get("/favicon.ico").status_code, 204)
        ui = self.client.get("/")
        self.assertEqual(ui.status_code, 200)
        self.assertNotIn("cartocdn", ui.text.lower())
        self.assertNotIn("judge auto-demo", ui.text.lower())
        self.assertIn("Operations Team Chat", ui.text)
        self.assertIn("normalizeForSpeech", ui.text)

        for asset in ("truck_unit.jpg", "drone_unit.jpg", "warehouse_hub.jpg"):
            self.assertEqual(self.client.get(f"/assets/{asset}").status_code, 200)

        resp = self.client.post(
            "/api/missions/trigger",
            json=DisasterAlertRequest().model_dump(mode="json"),
        )
        mission_id = resp.json()["mission_id"]
        with self.client.stream("GET", f"/api/stream/{mission_id}") as stream:
            self.assertEqual(stream.status_code, 200)
            self.assertTrue(next(stream.iter_lines()).startswith("data: "))


if __name__ == "__main__":
    unittest.main()
