"""Route Planner (Logistics & Corridor Navigation)."""

from __future__ import annotations

from backend.agents.state import SwarmState
from backend.models import AgentRole, MissionPhase, TranscriptMessage
from backend.services.llm_service import LLMService
from backend.services.routing_service import RoutingService


class RoutingAgent:
    """Computes shortest safe route avoiding weather hazards and road closures."""

    def __init__(self, routing_service: RoutingService, llm: LLMService) -> None:
        self.routing_service = routing_service
        self.llm = llm

    async def plan_route(self, state: SwarmState) -> SwarmState:
        alert = state["alert"]
        weather = state["weather"]
        inventory = state["inventory"]
        if weather is None or inventory is None:
            raise ValueError("Weather and Inventory assessments are required before routing.")

        is_replan = bool(state.get("is_replan", False))
        start = (
            state["replan_origin"]
            if is_replan and state.get("replan_origin") is not None
            else inventory.warehouse_location
        )
        avoid_polygons = [weather.danger_polygon]
        for rb in state.get("roadblocks", []):
            if rb.polygon:
                avoid_polygons.append(rb.polygon)

        prev_route = state.get("route")
        previous_routes = list(state.get("previous_routes", []))
        baseline_eta = prev_route.eta_minutes if (is_replan and prev_route) else None

        new_route = await self.routing_service.compute_safe_route(
            start=start,
            end=alert.target_location,
            avoid_polygons=avoid_polygons,
            baseline_eta_minutes=baseline_eta,
        )

        if is_replan and prev_route is not None:
            previous_routes.append(prev_route)

        if is_replan:
            latest_rb = state.get("roadblocks", [])[-1]
            fallback = (
                f"With the {latest_rb.name.lower()} blocking our path, I've plotted a clean bypass around it — "
                f"new distance is {new_route.distance_km:.1f} km with an estimated arrival in {new_route.eta_minutes:.0f} minutes."
            )
        else:
            fallback = (
                f"The direct road into {alert.zone_name} runs straight through the hazard, so I've routed around the perimeter. "
                f"It's {new_route.distance_km:.1f} km total and roughly {new_route.eta_minutes:.0f} minutes by truck."
            )

        msg = await self.llm.generate_agent_line(
            agent_name=AgentRole.ROUTING.value,
            system_role="Share the safe bypass route distance and travel time clearly and naturally with the team.",
            context_prompt=new_route.summary,
            fallback_text=fallback,
        )
        transcript = list(state.get("transcript", []))
        transcript.append(
            TranscriptMessage(
                agent=AgentRole.ROUTING,
                message=msg,
                severity="info" if not is_replan else "warning",
            )
        )

        return {
            **state,
            "phase": MissionPhase.ROUTING,
            "route": new_route,
            "previous_routes": previous_routes,
            "transcript": transcript,
        }
