"""Mission manager with natural ops dialogue, Groq assistant, SITREP generator, and Vercel-safe stepping."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone

from backend.agents.graph import AegisSwarmGraph
from backend.agents.state import SwarmState
from backend.broker import EventBroker
from backend.config import Settings, get_settings
from backend.database import Database
from backend.models import (
    AgentRole,
    Coordinate,
    DisasterAlertRequest,
    HumanApprovalRequest,
    MissionPhase,
    MissionSnapshot,
    OperatorQueryResponse,
    RoadblockEvent,
    RoadblockRequest,
    SitrepResponse,
    TranscriptMessage,
)
from backend.services.llm_service import LLMService
from backend.services.routing_service import RoutingService
from backend.services.weather_service import WeatherService, build_circle_polygon


class MissionManager:
    """Coordinates persistent multi-mission state, dual truck+drone GPS simulation, assistant Q&A, and SSE."""

    def __init__(
        self,
        db: Database | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or Database(self.settings.db_path)
        self.broker = EventBroker(redis_url=self.settings.redis_url)
        self.weather_service = WeatherService(self.settings)
        self.routing_service = RoutingService(self.settings)
        self.llm_service = LLMService(self.settings)
        self.swarm = AegisSwarmGraph(
            db=self.db,
            weather_service=self.weather_service,
            routing_service=self.routing_service,
            llm_service=self.llm_service,
        )
        self.missions: dict[str, MissionSnapshot] = self.db.load_missions()
        self._sim_tasks: dict[str, asyncio.Task[None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, mission_id: str) -> asyncio.Lock:
        if mission_id not in self._locks:
            self._locks[mission_id] = asyncio.Lock()
        return self._locks[mission_id]

    async def _persist_and_broadcast(self, snapshot: MissionSnapshot) -> None:
        snapshot.llm_provider = self.llm_service.active_provider
        snapshot.last_llm_latency_ms = self.llm_service.last_latency_ms
        snapshot.updated_at = datetime.now(timezone.utc).isoformat()
        self.db.save_mission(snapshot)
        await self.broker.publish(snapshot.mission_id, snapshot.to_sse_payload())

    def subscribe(self, mission_id: str) -> asyncio.Queue[dict[str, object]]:
        return self.broker.subscribe(mission_id)

    def unsubscribe(
        self, mission_id: str, queue: asyncio.Queue[dict[str, object]]
    ) -> None:
        self.broker.unsubscribe(mission_id, queue)

    async def trigger_disaster(self, alert: DisasterAlertRequest) -> MissionSnapshot:
        mission_id = f"msn-{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        initial_state: SwarmState = {
            "mission_id": mission_id,
            "alert": alert,
            "phase": MissionPhase.ALERT_RECEIVED,
            "is_replan": False,
            "replan_origin": None,
            "replan_count": 0,
            "weather": None,
            "inventory": None,
            "route": None,
            "previous_routes": [],
            "dispatch": None,
            "roadblocks": [],
            "transcript": [],
        }
        final_state = await self.swarm.run(initial_state)
        compute_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        snapshot = MissionSnapshot(
            mission_id=mission_id,
            alert=alert,
            phase=final_state["phase"],
            weather=final_state.get("weather"),
            inventory=final_state.get("inventory"),
            route=final_state.get("route"),
            previous_routes=final_state.get("previous_routes", []),
            dispatch=final_state.get("dispatch"),
            roadblocks=final_state.get("roadblocks", []),
            transcript=final_state.get("transcript", []),
            replan_count=int(final_state.get("replan_count", 0)),
            swarm_compute_ms=compute_ms,
        )
        self.missions[mission_id] = snapshot
        await self._persist_and_broadcast(snapshot)
        return snapshot

    async def approve_dispatch(
        self, mission_id: str, decision: HumanApprovalRequest
    ) -> MissionSnapshot:
        snapshot = self.missions.get(mission_id)
        if snapshot is None:
            raise KeyError(f"Mission '{mission_id}' not found.")

        async with self._get_lock(mission_id):
            if snapshot.dispatch is None:
                raise ValueError("No staged dispatch found for mission.")

            if not decision.approved:
                snapshot.phase = MissionPhase.ABORTED
                snapshot.dispatch.approved_by_human = False
                snapshot.dispatch.status = "aborted"
                self.db.update_vehicle_state(
                    snapshot.dispatch.vehicle_id,
                    status="available",
                    assigned_mission_id="",
                )
                snapshot.transcript.append(
                    TranscriptMessage(
                        agent=AgentRole.HUMAN,
                        message=f"Holding dispatch for now: {decision.operator_note}",
                        severity="critical",
                    )
                )
                await self._persist_and_broadcast(snapshot)
                return snapshot

            snapshot.dispatch.approved_by_human = True
            snapshot.dispatch.status = "en_route"
            snapshot.phase = MissionPhase.DISPATCHED
            if snapshot.dispatch.drone_support_vehicle_id and snapshot.inventory:
                snapshot.dispatch.drone_position = snapshot.inventory.warehouse_location
                snapshot.dispatch.drone_progress_pct = 5.0
            self.db.update_vehicle_state(
                snapshot.dispatch.vehicle_id,
                status="en_route",
                assigned_mission_id=mission_id,
            )
            snapshot.transcript.append(
                TranscriptMessage(
                    agent=AgentRole.HUMAN,
                    message=decision.operator_note or "Approved — you're cleared to depart.",
                    severity="success",
                )
            )
            snapshot.transcript.append(
                TranscriptMessage(
                    agent=AgentRole.DISPATCHER,
                    message=f"{snapshot.dispatch.vehicle_name} just rolled out of the depot. Tracking live location now.",
                    severity="info",
                )
            )
            await self._persist_and_broadcast(snapshot)
            if not self.settings.is_serverless:
                self._start_vehicle_simulator(mission_id)
            return snapshot

    async def step_mission(self, mission_id: str) -> MissionSnapshot:
        snapshot = self.missions.get(mission_id)
        if snapshot is None:
            raise KeyError(f"Mission '{mission_id}' not found.")
        if snapshot.dispatch is None or snapshot.route is None:
            return snapshot

        async with self._get_lock(mission_id):
            if snapshot.phase != MissionPhase.DISPATCHED:
                return snapshot
            waypoints = snapshot.route.waypoints
            next_idx = snapshot.dispatch.current_waypoint_index + 1

            if snapshot.dispatch.drone_support_vehicle_id and snapshot.inventory:
                start_d = snapshot.inventory.warehouse_location
                end_d = snapshot.alert.target_location
                new_d_pct = min(100.0, snapshot.dispatch.drone_progress_pct + 18.0)
                t = new_d_pct / 100.0
                snapshot.dispatch.drone_progress_pct = round(new_d_pct, 1)
                snapshot.dispatch.drone_position = Coordinate(
                    lat=round(start_d.lat + (end_d.lat - start_d.lat) * t, 6),
                    lon=round(start_d.lon + (end_d.lon - start_d.lon) * t, 6),
                )

            if next_idx >= len(waypoints):
                snapshot.phase = MissionPhase.COMPLETED
                snapshot.dispatch.status = "arrived"
                snapshot.dispatch.progress_pct = 100.0
                snapshot.dispatch.speed_kmh = 0.0
                self.db.update_vehicle_state(
                    snapshot.dispatch.vehicle_id,
                    status="available",
                    lat=waypoints[-1].lat,
                    lon=waypoints[-1].lon,
                    assigned_mission_id="",
                )
                snapshot.transcript.append(
                    TranscriptMessage(
                        agent=AgentRole.COMMANDER,
                        message=(
                            f"Good news everyone — {snapshot.dispatch.vehicle_name} has arrived safely at "
                            f"{snapshot.alert.zone_name}. Offloading relief supplies now."
                        ),
                        severity="success",
                    )
                )
                await self._persist_and_broadcast(snapshot)
                return snapshot

            new_pos: Coordinate = waypoints[next_idx]
            snapshot.dispatch.current_waypoint_index = next_idx
            snapshot.dispatch.current_position = new_pos
            snapshot.dispatch.progress_pct = round(
                (next_idx / max(1, len(waypoints) - 1)) * 100.0, 1
            )
            snapshot.dispatch.fuel_pct = round(max(12.0, snapshot.dispatch.fuel_pct - 0.8), 1)
            self.db.update_vehicle_state(
                snapshot.dispatch.vehicle_id,
                lat=new_pos.lat,
                lon=new_pos.lon,
            )
            await self._persist_and_broadcast(snapshot)
            return snapshot

    async def simulate_roadblock(
        self, mission_id: str, request: RoadblockRequest
    ) -> MissionSnapshot:
        snapshot = self.missions.get(mission_id)
        if snapshot is None:
            raise KeyError(f"Mission '{mission_id}' not found.")
        if snapshot.route is None or snapshot.dispatch is None:
            raise ValueError("Mission has no active route/dispatch to block.")

        async with self._get_lock(mission_id):
            t0 = time.perf_counter()
            waypoints = snapshot.route.waypoints
            cur_idx = min(snapshot.dispatch.current_waypoint_index, len(waypoints) - 1)
            if request.location is not None:
                block_loc = request.location
            else:
                ahead_idx = min(
                    cur_idx + max(2, (len(waypoints) - cur_idx) // 3),
                    len(waypoints) - 2,
                )
                block_loc = waypoints[max(1, ahead_idx)]

            rb_polygon = build_circle_polygon(block_loc, request.radius_km)
            rb_event = RoadblockEvent(
                name=request.name,
                location=block_loc,
                radius_km=request.radius_km,
                polygon=rb_polygon,
            )
            snapshot.roadblocks.append(rb_event)
            snapshot.dispatch.status = "blocked"
            snapshot.phase = MissionPhase.REPLANNING
            self.db.update_vehicle_state(snapshot.dispatch.vehicle_id, status="blocked")

            snapshot.transcript.append(
                TranscriptMessage(
                    agent=AgentRole.DISPATCHER,
                    message=(
                        f"Heads up Mission Lead — {snapshot.dispatch.vehicle_name} just ran into a "
                        f"{rb_event.name.lower()} up ahead. Holding the truck and waiting on a fresh route."
                    ),
                    severity="critical",
                )
            )
            await self._persist_and_broadcast(snapshot)

            replan_state: SwarmState = {
                "mission_id": snapshot.mission_id,
                "alert": snapshot.alert,
                "phase": MissionPhase.REPLANNING,
                "is_replan": True,
                "replan_origin": snapshot.dispatch.current_position,
                "replan_count": snapshot.replan_count,
                "weather": snapshot.weather,
                "inventory": snapshot.inventory,
                "route": snapshot.route,
                "previous_routes": list(snapshot.previous_routes),
                "dispatch": snapshot.dispatch,
                "roadblocks": list(snapshot.roadblocks),
                "transcript": list(snapshot.transcript),
            }
            updated_state = await self.swarm.run(replan_state)

            snapshot.phase = updated_state["phase"]
            snapshot.inventory = updated_state.get("inventory")
            snapshot.route = updated_state.get("route")
            snapshot.previous_routes = updated_state.get("previous_routes", [])
            snapshot.dispatch = updated_state.get("dispatch")
            snapshot.transcript = updated_state.get("transcript", [])
            snapshot.replan_count = int(
                updated_state.get("replan_count", snapshot.replan_count)
            )
            snapshot.swarm_compute_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if (
                snapshot.dispatch
                and snapshot.dispatch.drone_support_vehicle_id
                and snapshot.dispatch.drone_position is None
                and snapshot.inventory
            ):
                snapshot.dispatch.drone_position = snapshot.inventory.warehouse_location
                snapshot.dispatch.drone_progress_pct = 12.0

            await self._persist_and_broadcast(snapshot)
            if not self.settings.is_serverless:
                if mission_id not in self._sim_tasks or self._sim_tasks[mission_id].done():
                    self._start_vehicle_simulator(mission_id)
            return snapshot

    def _build_mission_context(self, snap: MissionSnapshot) -> str:
        parts = [
            f"Incident {snap.mission_id}: {snap.alert.title} in {snap.alert.zone_name} (status={snap.phase.value}, reroutes={snap.replan_count})."
        ]
        if snap.weather:
            parts.append(
                f"Weather: {snap.weather.condition}, wind {snap.weather.wind_speed_kmh} km/h, rain {snap.weather.precipitation_mm_h} mm/h, hazard radius {snap.weather.hazard_radius_km} km."
            )
        if snap.inventory:
            parts.append(
                f"Depot: {snap.inventory.warehouse_name} ({snap.inventory.distance_to_disaster_km} km away), supplies={snap.inventory.allocated_supplies}, drone_airdrop={snap.inventory.drone_recommended_for_perishables}."
            )
        if snap.route:
            parts.append(
                f"Active Route: {snap.route.distance_km} km, estimated arrival {snap.route.eta_minutes} minutes, avoiding {snap.route.avoids_polygons_count} hazard zone(s)."
            )
        if snap.dispatch:
            parts.append(
                f"Vehicle: {snap.dispatch.vehicle_name}, status={snap.dispatch.status}, progress={snap.dispatch.progress_pct}%, fuel={snap.dispatch.fuel_pct}%, drone={snap.dispatch.drone_support_vehicle_id}."
            )
        if snap.roadblocks:
            parts.append(f"Road closures: {', '.join(r.name for r in snap.roadblocks)}.")
        return " ".join(parts)

    async def ask_copilot(
        self, mission_id: str, question: str
    ) -> OperatorQueryResponse:
        snap = self.missions.get(mission_id)
        if snap is None:
            raise KeyError(f"Mission '{mission_id}' not found.")
        ctx = self._build_mission_context(snap)
        answer, provider, latency = await self.llm_service.answer_operator_question(
            ctx, question
        )
        snap.transcript.append(
            TranscriptMessage(agent=AgentRole.HUMAN, message=question, severity="info")
        )
        snap.transcript.append(
            TranscriptMessage(
                agent=AgentRole.COMMANDER,
                message=answer,
                severity="success",
                latency_ms=latency,
            )
        )
        await self._persist_and_broadcast(snap)
        return OperatorQueryResponse(answer=answer, provider=provider, latency_ms=latency)

    async def generate_sitrep(self, mission_id: str) -> SitrepResponse:
        snap = self.missions.get(mission_id)
        if snap is None:
            raise KeyError(f"Mission '{mission_id}' not found.")
        ctx = self._build_mission_context(snap)
        report, provider, latency = await self.llm_service.generate_sitrep(ctx)
        return SitrepResponse(
            mission_id=mission_id,
            generated_at=datetime.now(timezone.utc).isoformat(),
            provider=provider,
            latency_ms=latency,
            report_markdown=report,
        )

    def _start_vehicle_simulator(self, mission_id: str) -> None:
        existing = self._sim_tasks.get(mission_id)
        if existing is not None and not existing.done():
            return
        self._sim_tasks[mission_id] = asyncio.create_task(
            self._vehicle_movement_loop(mission_id)
        )

    async def _vehicle_movement_loop(self, mission_id: str) -> None:
        try:
            while True:
                await asyncio.sleep(self.settings.simulation_tick_seconds)
                snap = self.missions.get(mission_id)
                if snap is None or snap.phase in {MissionPhase.COMPLETED, MissionPhase.ABORTED}:
                    return
                if snap.phase == MissionPhase.DISPATCHED:
                    await self.step_mission(mission_id)
        except asyncio.CancelledError:
            return

    def get_metrics(self) -> dict[str, object]:
        return {
            "active_missions": len(self.missions),
            "active_region": self.db.active_region,
            "running_simulators": sum(1 for t in self._sim_tasks.values() if not t.done()),
            "sse_subscribers": self.broker.subscriber_count(),
            "broker_backend": self.broker.backend_name,
            "llm_provider": self.llm_service.active_provider,
            "last_llm_latency_ms": self.llm_service.last_latency_ms,
            "weather_cache_entries": self.weather_service.cache.size(),
            "circuit_breakers": {
                "openweather": self.weather_service.breaker.status(),
                "routing_api": self.routing_service.breaker.status(),
                "groq_llm": self.llm_service.breaker.status(),
            },
        }

    async def shutdown(self) -> None:
        for task in list(self._sim_tasks.values()):
            task.cancel()
        self._sim_tasks.clear()
        await self.broker.close()
