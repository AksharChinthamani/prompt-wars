"""Strict Pydantic v2 models for Aegis Swarm."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class Coordinate(BaseModel):
    """Geographic coordinate (WGS84)."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)

    def as_lat_lon(self) -> tuple[float, float]:
        return (self.lat, self.lon)

    def as_lon_lat(self) -> tuple[float, float]:
        return (self.lon, self.lat)


class DisasterSeverity(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class MissionPhase(str, Enum):
    ALERT_RECEIVED = "alert_received"
    ASSESSING = "assessing"
    ROUTING = "routing"
    AWAITING_HUMAN_APPROVAL = "awaiting_human_approval"
    DISPATCHED = "dispatched"
    REPLANNING = "replanning"
    COMPLETED = "completed"
    ABORTED = "aborted"


class AgentRole(str, Enum):
    COMMANDER = "Mission Lead"
    METEOROLOGY = "Weather Desk"
    INVENTORY = "Supply Ops"
    ROUTING = "Route Planner"
    DISPATCHER = "Fleet Dispatch"
    HUMAN = "Operations Director"


class TranscriptMessage(BaseModel):
    """Single message in the live operations team chat."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%H:%M:%S")
    )
    agent: AgentRole
    message: str
    severity: str = "info"
    latency_ms: float | None = None


class DisasterAlertRequest(BaseModel):
    """Incoming emergency trigger payload."""

    title: str = Field(default="Flash Flood in Sector 4")
    disaster_type: str = Field(default="flood")
    zone_name: str = Field(default="Sector 4")
    region: str = Field(default="hyderabad")
    target_location: Coordinate = Field(
        default_factory=lambda: Coordinate(lat=17.3850, lon=78.4867)
    )
    required_supplies: dict[str, int] = Field(
        default_factory=lambda: {
            "water_bottles": 500,
            "medical_kits": 80,
            "food_rations": 200,
            "blankets": 100,
        }
    )


class WeatherAssessment(BaseModel):
    """Output of Weather Desk."""

    condition: str
    severity: DisasterSeverity
    wind_speed_kmh: float
    precipitation_mm_h: float
    hazard_radius_km: float
    danger_polygon: list[Coordinate]
    safe_zone_polygon: list[Coordinate]
    cached: bool = False
    summary: str


class WarehouseRecord(BaseModel):
    """Warehouse record from SQLite."""

    id: str
    name: str
    lat: float
    lon: float
    inventory: dict[str, int]


class InventoryAllocation(BaseModel):
    """Output of Supply Ops."""

    warehouse_id: str
    warehouse_name: str
    warehouse_location: Coordinate
    allocated_supplies: dict[str, int]
    distance_to_disaster_km: float
    drone_recommended_for_perishables: bool = False
    notes: str


class RoutePlan(BaseModel):
    """Output of Route Planner."""

    route_id: str
    waypoints: list[Coordinate]
    distance_km: float
    eta_minutes: float
    avoids_polygons_count: int
    provider: str
    detour_added_minutes: float = 0.0
    summary: str


class VehicleRecord(BaseModel):
    """Vehicle record from SQLite."""

    id: str
    name: str
    vehicle_type: str
    capacity_units: int
    status: str
    lat: float
    lon: float
    assigned_mission_id: str | None = None


class DispatchPlan(BaseModel):
    """Output of Fleet Dispatch."""

    vehicle_id: str
    vehicle_name: str
    vehicle_type: str
    drone_support_vehicle_id: str | None = None
    drone_position: Coordinate | None = None
    drone_progress_pct: float = 0.0
    requires_human_approval: bool = True
    approved_by_human: bool = False
    current_position: Coordinate
    current_waypoint_index: int = 0
    progress_pct: float = 0.0
    speed_kmh: float = 42.0
    fuel_pct: float = 94.0
    status: str = "awaiting_approval"


class RoadblockEvent(BaseModel):
    """Roadblock / bridge closure obstacle."""

    name: str = Field(default="Bridge Closure on Main Arterial")
    location: Coordinate
    radius_km: float = Field(default=0.45, gt=0.05, le=5.0)
    polygon: list[Coordinate] = Field(default_factory=list)


class HumanApprovalRequest(BaseModel):
    """Operations Director decision at the approval gate."""

    approved: bool = True
    operator_note: str = Field(default="Cleared for immediate departure.")


class RoadblockRequest(BaseModel):
    """Payload for roadblock / bridge closure."""

    name: str = Field(default="Bridge Closure on Main Arterial")
    location: Coordinate | None = None
    radius_km: float = Field(default=0.45, gt=0.05, le=3.0)


class OperatorQueryRequest(BaseModel):
    """Question sent to the Mission Lead AI Assistant."""

    question: str = Field(..., min_length=2, max_length=500)


class OperatorQueryResponse(BaseModel):
    """Response from the Mission Lead AI Assistant."""

    answer: str
    provider: str
    latency_ms: float


class SitrepResponse(BaseModel):
    """Executive Situation Report."""

    mission_id: str
    generated_at: str
    provider: str
    latency_ms: float
    report_markdown: str


class MissionSnapshot(BaseModel):
    """Complete live mission state streamed to frontend via REST & SSE."""

    mission_id: str
    alert: DisasterAlertRequest
    phase: MissionPhase
    weather: WeatherAssessment | None = None
    inventory: InventoryAllocation | None = None
    route: RoutePlan | None = None
    previous_routes: list[RoutePlan] = Field(default_factory=list)
    dispatch: DispatchPlan | None = None
    roadblocks: list[RoadblockEvent] = Field(default_factory=list)
    transcript: list[TranscriptMessage] = Field(default_factory=list)
    replan_count: int = 0
    swarm_compute_ms: float = 0.0
    llm_provider: str = "fallback"
    last_llm_latency_ms: float | None = None
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_sse_payload(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
