"""Shared typed state for the Aegis Swarm LangGraph state machine."""

from __future__ import annotations

from typing import TypedDict

from backend.models import (
    Coordinate,
    DisasterAlertRequest,
    DispatchPlan,
    InventoryAllocation,
    MissionPhase,
    RoadblockEvent,
    RoutePlan,
    TranscriptMessage,
    WeatherAssessment,
)


class SwarmState(TypedDict, total=False):
    """Typed state passed across all 5 agents in the LangGraph workflow."""

    mission_id: str
    alert: DisasterAlertRequest
    phase: MissionPhase
    is_replan: bool
    replan_origin: Coordinate | None
    replan_count: int
    weather: WeatherAssessment | None
    inventory: InventoryAllocation | None
    route: RoutePlan | None
    previous_routes: list[RoutePlan]
    dispatch: DispatchPlan | None
    roadblocks: list[RoadblockEvent]
    transcript: list[TranscriptMessage]
