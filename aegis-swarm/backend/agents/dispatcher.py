"""Fleet Dispatch (Vehicle Assignment & Live Transit)."""

from __future__ import annotations

from backend.agents.state import SwarmState
from backend.database import Database
from backend.models import (
    AgentRole,
    DispatchPlan,
    MissionPhase,
    TranscriptMessage,
)
from backend.services.llm_service import LLMService


class DispatcherAgent:
    """Stages vehicles, waits for Operations Director approval, and pushes live reroutes."""

    def __init__(self, db: Database, llm: LLMService) -> None:
        self.db = db
        self.llm = llm

    async def prepare_dispatch(self, state: SwarmState) -> SwarmState:
        inventory = state["inventory"]
        route = state["route"]
        if inventory is None or route is None:
            raise ValueError("Inventory and Route must exist before dispatch.")

        transcript = list(state.get("transcript", []))
        is_replan = bool(state.get("is_replan", False))

        if is_replan and state.get("dispatch") is not None:
            existing = state["dispatch"]
            drone_id = existing.drone_support_vehicle_id
            if inventory.drone_recommended_for_perishables and drone_id is None:
                drone = self.db.get_available_vehicle(vehicle_type="drone")
                if drone is not None:
                    drone_id = drone.id
                    self.db.update_vehicle_state(
                        drone.id,
                        status="en_route",
                        assigned_mission_id=state["mission_id"],
                    )

            updated_dispatch = existing.model_copy(
                update={
                    "drone_support_vehicle_id": drone_id,
                    "current_position": route.waypoints[0],
                    "current_waypoint_index": 0,
                    "status": "en_route",
                }
            )
            self.db.update_vehicle_state(
                existing.vehicle_id,
                status="en_route",
                lat=route.waypoints[0].lat,
                lon=route.waypoints[0].lon,
                assigned_mission_id=state["mission_id"],
            )
            drone_note = (
                " Cargo Drone 5 is also airborne with the medical kits."
                if drone_id
                else ""
            )
            fallback = (
                f"Got the updated bypass sent straight to {existing.vehicle_name}'s cab — "
                f"the driver is back on the move now.{drone_note}"
            )
            msg = await self.llm.generate_agent_line(
                agent_name=AgentRole.DISPATCHER.value,
                system_role="Confirm naturally that the driver received the new route and is moving again.",
                context_prompt=fallback,
                fallback_text=fallback,
            )
            transcript.append(
                TranscriptMessage(
                    agent=AgentRole.DISPATCHER,
                    message=msg,
                    severity="success",
                )
            )
            return {
                **state,
                "phase": MissionPhase.DISPATCHED,
                "dispatch": updated_dispatch,
                "is_replan": False,
                "replan_count": int(state.get("replan_count", 0)) + 1,
                "transcript": transcript,
            }

        total_units = sum(inventory.allocated_supplies.values())
        vehicle = self.db.get_available_vehicle(
            min_capacity=total_units, vehicle_type="truck"
        ) or self.db.get_available_vehicle(min_capacity=0)
        if vehicle is None:
            raise RuntimeError("No available vehicles in fleet.")

        drone_id: str | None = None
        if inventory.drone_recommended_for_perishables:
            drone = self.db.get_available_vehicle(vehicle_type="drone")
            if drone is not None:
                drone_id = drone.id

        start_pos = route.waypoints[0]
        dispatch = DispatchPlan(
            vehicle_id=vehicle.id,
            vehicle_name=vehicle.name,
            vehicle_type=vehicle.vehicle_type,
            drone_support_vehicle_id=drone_id,
            requires_human_approval=True,
            approved_by_human=False,
            current_position=start_pos,
            current_waypoint_index=0,
            progress_pct=0.0,
            status="awaiting_approval",
        )
        self.db.update_vehicle_state(
            vehicle.id,
            status="staged",
            lat=start_pos.lat,
            lon=start_pos.lon,
            assigned_mission_id=state["mission_id"],
        )

        fallback = (
            f"{vehicle.name} is loaded and staged at {inventory.warehouse_name} with the safe route queued up "
            f"({route.eta_minutes:.0f} minutes to arrival). Ready to roll as soon as you give the go-ahead."
        )
        msg = await self.llm.generate_agent_line(
            agent_name=AgentRole.DISPATCHER.value,
            system_role="Let the Operations Director know the truck is staged and ready, waiting for their approval to depart.",
            context_prompt=fallback,
            fallback_text=fallback,
        )
        transcript.append(
            TranscriptMessage(
                agent=AgentRole.DISPATCHER,
                message=msg,
                severity="warning",
            )
        )
        return {
            **state,
            "phase": MissionPhase.AWAITING_HUMAN_APPROVAL,
            "dispatch": dispatch,
            "transcript": transcript,
        }
