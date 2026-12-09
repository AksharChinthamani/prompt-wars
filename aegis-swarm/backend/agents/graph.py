"""LangGraph StateGraph orchestrating all 5 Aegis Swarm agents.

Uses asyncio.gather() to run Meteorology Agent and Inventory Agent concurrently
so external API calls and DB lookups never block each other.

Uses real `langgraph.graph.StateGraph` when installed, and includes a 100%
interface-compatible async fallback runner so the suite also executes cleanly
in lightweight environments without LangGraph installed.
"""

from __future__ import annotations

import asyncio
from typing import Any

from backend.agents.commander import CommanderAgent
from backend.agents.dispatcher import DispatcherAgent
from backend.agents.inventory import InventoryAgent
from backend.agents.meteorology import MeteorologyAgent
from backend.agents.routing import RoutingAgent
from backend.agents.state import SwarmState
from backend.database import Database
from backend.services.llm_service import LLMService
from backend.services.routing_service import RoutingService
from backend.services.weather_service import WeatherService

try:
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    START = "__start__"
    END = "__end__"
    StateGraph = None  # type: ignore[assignment]


class AegisSwarmGraph:
    """Compiled multi-agent swarm supporting initial mission planning and live re-planning."""

    def __init__(
        self,
        db: Database,
        weather_service: WeatherService,
        routing_service: RoutingService,
        llm_service: LLMService,
    ) -> None:
        self.commander = CommanderAgent(llm_service)
        self.meteorology = MeteorologyAgent(weather_service, llm_service)
        self.inventory = InventoryAgent(db, llm_service)
        self.routing = RoutingAgent(routing_service, llm_service)
        self.dispatcher = DispatcherAgent(db, llm_service)
        self._compiled_graph = self._build_graph() if LANGGRAPH_AVAILABLE else None

    async def _node_commander(self, state: SwarmState) -> SwarmState:
        return await self.commander.orchestrate(state)

    async def _node_parallel_assess(self, state: SwarmState) -> SwarmState:
        """Run Meteorology Agent and Inventory Agent concurrently via asyncio.gather()."""
        if state.get("is_replan", False):
            # During mid-transit roadblock replanning, weather & inventory are already locked
            return state

        (weather_res, weather_msg), (inv_res, inv_msg) = await asyncio.gather(
            self.meteorology.assess(state),
            self.inventory.allocate(state),
        )
        transcript = list(state.get("transcript", []))
        transcript.extend([weather_msg, inv_msg])
        return {
            **state,
            "weather": weather_res,
            "inventory": inv_res,
            "transcript": transcript,
        }

    async def _node_routing(self, state: SwarmState) -> SwarmState:
        return await self.routing.plan_route(state)

    async def _node_inventory_detour_check(self, state: SwarmState) -> SwarmState:
        updated_inv, detour_msg = await self.inventory.evaluate_detour_for_perishables(
            state
        )
        transcript = list(state.get("transcript", []))
        if detour_msg is not None:
            transcript.append(detour_msg)
        return {
            **state,
            "inventory": updated_inv,
            "transcript": transcript,
        }

    async def _node_dispatcher(self, state: SwarmState) -> SwarmState:
        return await self.dispatcher.prepare_dispatch(state)

    def _route_after_commander(self, state: SwarmState) -> str:
        return "routing" if state.get("is_replan", False) else "parallel_assess"

    def _build_graph(self) -> Any:
        builder = StateGraph(SwarmState)
        builder.add_node("commander", self._node_commander)
        builder.add_node("parallel_assess", self._node_parallel_assess)
        builder.add_node("routing", self._node_routing)
        builder.add_node("inventory_detour_check", self._node_inventory_detour_check)
        builder.add_node("dispatcher", self._node_dispatcher)

        builder.add_edge(START, "commander")
        builder.add_conditional_edges(
            "commander",
            self._route_after_commander,
            {
                "parallel_assess": "parallel_assess",
                "routing": "routing",
            },
        )
        builder.add_edge("parallel_assess", "routing")
        builder.add_edge("routing", "inventory_detour_check")
        builder.add_edge("inventory_detour_check", "dispatcher")
        builder.add_edge("dispatcher", END)
        return builder.compile()

    async def run(self, initial_state: SwarmState) -> SwarmState:
        """Execute the LangGraph workflow (or identical fallback pipeline)."""
        if self._compiled_graph is not None:
            result = await self._compiled_graph.ainvoke(initial_state)
            return dict(result)  # type: ignore[return-value]

        # Identical deterministic execution order when langgraph isn't installed
        state = await self._node_commander(initial_state)
        if self._route_after_commander(state) == "parallel_assess":
            state = await self._node_parallel_assess(state)
        state = await self._node_routing(state)
        state = await self._node_inventory_detour_check(state)
        state = await self._node_dispatcher(state)
        return state
