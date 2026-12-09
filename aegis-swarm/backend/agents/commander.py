"""Mission Lead (Orchestrator)."""

from __future__ import annotations

from backend.agents.state import SwarmState
from backend.models import AgentRole, MissionPhase, TranscriptMessage
from backend.services.llm_service import LLMService


class CommanderAgent:
    """Coordinates the relief team, assigns tasks, and manages live re-planning."""

    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    async def orchestrate(self, state: SwarmState) -> SwarmState:
        alert = state["alert"]
        transcript = list(state.get("transcript", []))
        is_replan = bool(state.get("is_replan", False))

        if is_replan:
            latest_block = state.get("roadblocks", [])[-1]
            fallback = (
                f"Copy that, Fleet — we have a confirmed {latest_block.name.lower()}. "
                "Route Planner, get us a clean bypass immediately, and Supply Ops check if we should air-drop the medical kits."
            )
            msg = await self.llm.generate_agent_line(
                agent_name=AgentRole.COMMANDER.value,
                system_role="Acknowledge the roadblock calmly and ask Route Planner and Supply Ops to adjust the plan right away.",
                context_prompt=f"Roadblock reported: {latest_block.name} during response to {alert.zone_name}.",
                fallback_text=fallback,
            )
            transcript.append(
                TranscriptMessage(
                    agent=AgentRole.COMMANDER,
                    message=msg,
                    severity="critical",
                )
            )
            return {
                **state,
                "phase": MissionPhase.REPLANNING,
                "transcript": transcript,
            }

        supplies_str = ", ".join(
            f"{qty} {name.replace('_', ' ')}"
            for name, qty in alert.required_supplies.items()
            if qty > 0
        )
        fallback = (
            f"Heads up team, we just received an emergency alert for {alert.zone_name}. "
            f"Weather Desk, map the hazard zone for us, and Supply Ops, line up {supplies_str} from our nearest depot."
        )
        msg = await self.llm.generate_agent_line(
            agent_name=AgentRole.COMMANDER.value,
            system_role="Brief the team calmly on the new emergency and ask Weather Desk and Supply Ops to begin immediately.",
            context_prompt=f"Incident: {alert.title} in {alert.zone_name}. Supplies needed: {supplies_str}.",
            fallback_text=fallback,
        )
        transcript.append(
            TranscriptMessage(
                agent=AgentRole.COMMANDER,
                message=msg,
                severity="warning",
            )
        )
        return {
            **state,
            "phase": MissionPhase.ASSESSING,
            "transcript": transcript,
        }
