"""Weather Desk (Meteorology)."""

from __future__ import annotations

from backend.agents.state import SwarmState
from backend.models import AgentRole, TranscriptMessage, WeatherAssessment
from backend.services.llm_service import LLMService
from backend.services.weather_service import WeatherService


class MeteorologyAgent:
    """Checks weather conditions and maps the hazard and safe staging zones."""

    def __init__(self, weather_service: WeatherService, llm: LLMService) -> None:
        self.weather_service = weather_service
        self.llm = llm

    async def assess(self, state: SwarmState) -> tuple[WeatherAssessment, TranscriptMessage]:
        alert = state["alert"]
        assessment = await self.weather_service.assess_disaster_weather(
            center=alert.target_location,
            disaster_type=alert.disaster_type,
            zone_name=alert.zone_name,
        )
        fallback = (
            f"Looking at conditions over {alert.zone_name} — we're seeing {assessment.condition.lower()} "
            f"with winds around {assessment.wind_speed_kmh:.0f} km/h. I've marked a {assessment.hazard_radius_km:.2f} km "
            "no-go zone and shared the safe outer perimeter with Route Planner."
        )
        msg = await self.llm.generate_agent_line(
            agent_name=AgentRole.METEOROLOGY.value,
            system_role="Give a clear, natural weather update and let Route Planner know the hazard area to avoid.",
            context_prompt=assessment.summary,
            fallback_text=fallback,
        )
        return assessment, TranscriptMessage(
            agent=AgentRole.METEOROLOGY,
            message=msg,
            severity="warning" if assessment.severity.value != "critical" else "critical",
        )
