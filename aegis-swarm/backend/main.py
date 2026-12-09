"""FastAPI backend for Aegis Swarm v4: Zero-404 Favicon, Groq AI, Real-Road OSRM, Multi-City, SSE & Vercel Ready."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.config import BASE_DIR, get_settings
from backend.database import REGION_SEEDS
from backend.models import (
    DisasterAlertRequest,
    HumanApprovalRequest,
    MissionSnapshot,
    OperatorQueryRequest,
    OperatorQueryResponse,
    RoadblockRequest,
    SitrepResponse,
    VehicleRecord,
    WarehouseRecord,
)
from backend.resilience import SlidingWindowRateLimiter
from backend.simulator import MissionManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("aegis.api")

WEB_DIR = Path(BASE_DIR) / "frontend" / "web"
WEB_UI_PATH = WEB_DIR / "index.html"
ASSETS_DIR = WEB_DIR / "assets"


def create_app(manager: MissionManager | None = None) -> FastAPI:
    """Application factory so tests, localhost, Docker, Render, and Vercel share identical wiring."""
    mission_manager = manager or MissionManager(settings=get_settings())
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=mission_manager.settings.rate_limit_rpm,
        window_seconds=60.0,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Aegis Swarm v4 starting (llm=%s, broker=%s, serverless=%s)",
            mission_manager.llm_service.active_provider,
            mission_manager.broker.backend_name,
            mission_manager.settings.is_serverless,
        )
        yield
        await mission_manager.shutdown()

    app = FastAPI(
        title="Aegis Swarm API",
        description="Autonomous Multi-Agent Disaster Logistics Swarm (LangGraph + Groq + FastAPI + SSE)",
        version="4.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if ASSETS_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
    app.state.manager = mission_manager

    @app.middleware("http")
    async def observability_and_rate_limit(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        client_ip = request.client.host if request.client else "local"
        if request.url.path.startswith("/api/") and not request.url.path.startswith("/api/stream/"):
            allowed, remaining = rate_limiter.allow(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                    headers={"X-Request-ID": req_id, "X-RateLimit-Remaining": "0"},
                )
        else:
            remaining = rate_limiter.max_requests

        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/", response_class=HTMLResponse)
    async def serve_command_center() -> HTMLResponse:
        if WEB_UI_PATH.exists():
            return HTMLResponse(WEB_UI_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Aegis Swarm API</h1><p>Visit <a href='/docs'>/docs</a></p>")

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "app": mission_manager.settings.app_name,
            "version": "4.0.0",
            "mock_mode": mission_manager.settings.use_mock_apis,
            "serverless": mission_manager.settings.is_serverless,
            "active_region": mission_manager.db.active_region,
            "llm_provider": mission_manager.llm_service.active_provider,
            "last_llm_latency_ms": mission_manager.llm_service.last_latency_ms,
            "active_missions": len(mission_manager.missions),
            "weather_cache_entries": mission_manager.weather_service.cache.size(),
            "broker": mission_manager.broker.backend_name,
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, object]:
        return mission_manager.get_metrics()

    @app.get("/api/regions")
    async def list_regions() -> dict[str, object]:
        return {
            "active_region": mission_manager.db.active_region,
            "regions": REGION_SEEDS,
        }

    @app.post("/api/regions/{region_key}/activate")
    async def activate_region(region_key: str) -> dict[str, object]:
        if region_key not in REGION_SEEDS:
            raise HTTPException(status_code=404, detail=f"Unknown region '{region_key}'")
        await mission_manager.shutdown()
        mission_manager.missions.clear()
        mission_manager.weather_service.cache.clear()
        mission_manager.db.reset_seed_data(region=region_key)
        return {"status": "ok", "active_region": region_key, "spec": REGION_SEEDS[region_key]}

    @app.get("/api/inventory", response_model=list[WarehouseRecord])
    async def get_inventory() -> list[WarehouseRecord]:
        return mission_manager.db.list_warehouses()

    @app.get("/api/fleet", response_model=list[VehicleRecord])
    async def get_fleet() -> list[VehicleRecord]:
        return mission_manager.db.list_vehicles()

    @app.post("/api/reset")
    async def reset_demo() -> dict[str, str]:
        await mission_manager.shutdown()
        mission_manager.missions.clear()
        mission_manager.weather_service.cache.clear()
        mission_manager.db.reset_seed_data()
        return {"status": "reset_complete", "active_region": mission_manager.db.active_region}

    @app.get("/api/missions", response_model=list[MissionSnapshot])
    async def list_missions() -> list[MissionSnapshot]:
        return list(mission_manager.missions.values())

    @app.post("/api/missions/trigger", response_model=MissionSnapshot)
    async def trigger_disaster(alert: DisasterAlertRequest) -> MissionSnapshot:
        return await mission_manager.trigger_disaster(alert)

    @app.get("/api/missions/{mission_id}", response_model=MissionSnapshot)
    async def get_mission(mission_id: str) -> MissionSnapshot:
        snap = mission_manager.missions.get(mission_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Mission not found")
        return snap

    @app.post("/api/missions/{mission_id}/approve", response_model=MissionSnapshot)
    async def approve_mission(
        mission_id: str, decision: HumanApprovalRequest
    ) -> MissionSnapshot:
        try:
            return await mission_manager.approve_dispatch(mission_id, decision)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/missions/{mission_id}/step", response_model=MissionSnapshot)
    async def step_mission(mission_id: str) -> MissionSnapshot:
        try:
            return await mission_manager.step_mission(mission_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/missions/{mission_id}/roadblock", response_model=MissionSnapshot)
    async def trigger_roadblock(
        mission_id: str, request: RoadblockRequest
    ) -> MissionSnapshot:
        try:
            return await mission_manager.simulate_roadblock(mission_id, request)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/missions/{mission_id}/ask", response_model=OperatorQueryResponse)
    async def ask_copilot(
        mission_id: str, body: OperatorQueryRequest
    ) -> OperatorQueryResponse:
        try:
            return await mission_manager.ask_copilot(mission_id, body.question)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/missions/{mission_id}/sitrep", response_model=SitrepResponse)
    async def get_sitrep(mission_id: str) -> SitrepResponse:
        try:
            return await mission_manager.generate_sitrep(mission_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/stream/{mission_id}")
    async def stream_mission(mission_id: str) -> StreamingResponse:
        snap = mission_manager.missions.get(mission_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Mission not found")

        queue = mission_manager.subscribe(mission_id)

        async def event_generator() -> AsyncIterator[str]:
            try:
                yield f"data: {json.dumps(snap.to_sse_payload())}\n\n"
                while True:
                    try:
                        payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(payload)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                mission_manager.unsubscribe(mission_id, queue)

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
