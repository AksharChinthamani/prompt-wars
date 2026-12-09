"""Supply Ops (Inventory)."""

from __future__ import annotations

from backend.agents.state import SwarmState
from backend.database import Database
from backend.models import (
    AgentRole,
    Coordinate,
    InventoryAllocation,
    TranscriptMessage,
)
from backend.services.llm_service import LLMService
from backend.services.routing_service import haversine_km


class InventoryAgent:
    """Finds the closest stocked relief depot and coordinates aerial medical support."""

    def __init__(self, db: Database, llm: LLMService) -> None:
        self.db = db
        self.llm = llm

    async def allocate(
        self, state: SwarmState
    ) -> tuple[InventoryAllocation, TranscriptMessage]:
        alert = state["alert"]
        warehouses = self.db.list_warehouses()

        scored: list[tuple[bool, float, object]] = []
        for wh in warehouses:
            has_all = all(
                wh.inventory.get(item, 0) >= qty
                for item, qty in alert.required_supplies.items()
            )
            dist_km = haversine_km(
                Coordinate(lat=wh.lat, lon=wh.lon), alert.target_location
            )
            scored.append((not has_all, dist_km, wh))

        scored.sort(key=lambda x: (x[0], x[1]))
        missing_flag, dist_km, chosen = scored[0]

        allocated = {
            item: min(qty, chosen.inventory.get(item, 0))
            for item, qty in alert.required_supplies.items()
        }
        self.db.reserve_supplies(chosen.id, allocated)

        allocation = InventoryAllocation(
            warehouse_id=chosen.id,
            warehouse_name=chosen.name,
            warehouse_location=Coordinate(lat=chosen.lat, lon=chosen.lon),
            allocated_supplies=allocated,
            distance_to_disaster_km=round(dist_km, 2),
            drone_recommended_for_perishables=False,
            notes=(
                "Full stock verified and reserved."
                if not missing_flag
                else "Partial stock reserved from closest available depot."
            ),
        )
        supplies_str = ", ".join(
            f"{qty} {name.replace('_', ' ')}"
            for name, qty in allocated.items()
            if qty > 0
        )
        fallback = (
            f"{chosen.name} is our closest stocked hub at {dist_km:.1f} km out. "
            f"I've set aside {supplies_str} and the loading crew is standing by."
        )
        msg = await self.llm.generate_agent_line(
            agent_name=AgentRole.INVENTORY.value,
            system_role="Confirm the nearest stocked warehouse and supplies reserved in a natural team update.",
            context_prompt=fallback,
            fallback_text=fallback,
        )
        return allocation, TranscriptMessage(
            agent=AgentRole.INVENTORY,
            message=msg,
            severity="success",
        )

    async def evaluate_detour_for_perishables(
        self, state: SwarmState
    ) -> tuple[InventoryAllocation, TranscriptMessage | None]:
        """Recommend aerial drone drop for urgent medical kits if a detour adds delay."""
        allocation = state["inventory"]
        route = state["route"]
        if allocation is None or route is None:
            raise ValueError("Inventory and route must exist before detour evaluation.")

        if (
            route.detour_added_minutes >= 2.0
            and allocation.allocated_supplies.get("medical_kits", 0) > 0
            and not allocation.drone_recommended_for_perishables
        ):
            updated = allocation.model_copy(
                update={
                    "drone_recommended_for_perishables": True,
                    "notes": (
                        f"{allocation.notes} Detour adds about {route.detour_added_minutes:.0f} minutes; "
                        "medical kits split to cargo drone."
                    ),
                }
            )
            fallback = (
                f"That bypass adds about {route.detour_added_minutes:.0f} minutes to the drive. "
                "Let's not hold up the medical kits — I'm moving them onto Cargo Drone 5 for a direct flight over the hazard."
            )
            msg = await self.llm.generate_agent_line(
                agent_name=AgentRole.INVENTORY.value,
                system_role="Suggest sending urgent medical kits by cargo drone because the detour adds travel time.",
                context_prompt=fallback,
                fallback_text=fallback,
            )
            return updated, TranscriptMessage(
                agent=AgentRole.INVENTORY,
                message=msg,
                severity="warning",
            )
        return allocation, None
