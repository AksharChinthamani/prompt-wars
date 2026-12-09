"""Async Meteorology service wrapping OpenWeather API with TTL cache, retries, and circuit breaker."""

from __future__ import annotations

import logging
import math
import httpx

from backend.cache import TTLCache
from backend.config import Settings, get_settings
from backend.models import Coordinate, DisasterSeverity, WeatherAssessment
from backend.resilience import CircuitBreaker, retry_async

logger = logging.getLogger("aegis.weather")


def build_circle_polygon(
    center: Coordinate, radius_km: float, num_points: int = 16
) -> list[Coordinate]:
    """Generate a closed geographic polygon approximating a circle around center."""
    lat_deg_per_km = 1.0 / 111.32
    lon_deg_per_km = 1.0 / (111.32 * max(math.cos(math.radians(center.lat)), 0.1))
    coords: list[Coordinate] = []
    for i in range(num_points):
        angle = 2.0 * math.pi * i / num_points
        d_lat = radius_km * math.sin(angle) * lat_deg_per_km
        d_lon = radius_km * math.cos(angle) * lon_deg_per_km
        coords.append(
            Coordinate(
                lat=round(center.lat + d_lat, 6),
                lon=round(center.lon + d_lon, 6),
            )
        )
    coords.append(coords[0])
    return coords


class WeatherService:
    """Queries OpenWeather API asynchronously with TTL caching, circuit breaker, and fallback."""

    OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.cache: TTLCache[WeatherAssessment] = TTLCache(
            ttl_seconds=self.settings.weather_cache_ttl_seconds
        )
        self.breaker = CircuitBreaker(
            name="openweather",
            failure_threshold=self.settings.circuit_breaker_threshold,
            recovery_timeout_seconds=self.settings.circuit_breaker_recovery_seconds,
        )

    async def assess_disaster_weather(
        self,
        center: Coordinate,
        disaster_type: str = "flood",
        zone_name: str = "Sector 4",
    ) -> WeatherAssessment:
        """Fetch weather and compute danger + safe-zone polygons (cached)."""
        cache_key = f"{round(center.lat, 3)}:{round(center.lon, 3)}:{disaster_type.lower()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached.model_copy(update={"cached": True})

        assessment: WeatherAssessment | None = None
        if not self.settings.use_mock_apis and self.settings.openweather_api_key:
            assessment = await self._fetch_openweather(center, disaster_type, zone_name)

        if assessment is None:
            assessment = self._simulate_weather(center, disaster_type, zone_name)

        self.cache.set(cache_key, assessment)
        return assessment

    async def _fetch_openweather(
        self, center: Coordinate, disaster_type: str, zone_name: str
    ) -> WeatherAssessment | None:
        params = {
            "lat": center.lat,
            "lon": center.lon,
            "appid": self.settings.openweather_api_key,
            "units": "metric",
        }

        async def _call() -> dict:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(self.OPENWEATHER_URL, params=params)
                resp.raise_for_status()
                return resp.json()

        try:
            data = await retry_async(_call, retries=2, breaker=self.breaker)
        except Exception as exc:
            logger.warning("OpenWeather failed (%s); falling back to local model.", exc)
            return None

        wind_kmh = round(float(data.get("wind", {}).get("speed", 10.0)) * 3.6, 1)
        rain_1h = float(data.get("rain", {}).get("1h", 0.0))
        desc = (
            data.get("weather", [{}])[0].get("description", "severe weather").title()
        )
        severity = (
            DisasterSeverity.CRITICAL
            if rain_1h >= 25 or wind_kmh >= 65
            else DisasterSeverity.HIGH
            if rain_1h >= 10 or wind_kmh >= 40
            else DisasterSeverity.MODERATE
        )
        radius_km = 1.1 if severity == DisasterSeverity.CRITICAL else 0.85
        hazard_center = Coordinate(
            lat=round(center.lat - 0.006, 6),
            lon=round(center.lon - 0.015, 6),
        )
        return WeatherAssessment(
            condition=f"{desc} ({disaster_type.title()})",
            severity=severity,
            wind_speed_kmh=wind_kmh,
            precipitation_mm_h=round(rain_1h, 1),
            hazard_radius_km=radius_km,
            danger_polygon=build_circle_polygon(hazard_center, radius_km),
            safe_zone_polygon=build_circle_polygon(hazard_center, radius_km * 1.45),
            cached=False,
            summary=(
                f"Live OpenWeather telemetry for {zone_name}: {desc}, "
                f"wind {wind_kmh} km/h, rain {rain_1h:.1f} mm/h. "
                f"Danger radius {radius_km:.2f} km marked impassable."
            ),
        )

    def _simulate_weather(
        self, center: Coordinate, disaster_type: str, zone_name: str
    ) -> WeatherAssessment:
        dtype = disaster_type.lower()
        presets = {
            "flood": ("Severe Flash Flooding", DisasterSeverity.HIGH, 48.5, 42.0, 0.95),
            "wildfire": ("Active Wildfire Front", DisasterSeverity.CRITICAL, 64.0, 0.0, 1.15),
            "earthquake": ("Aftershock & Debris Zone", DisasterSeverity.HIGH, 22.0, 3.0, 0.85),
            "cyclone": ("Cyclonic Storm Surge", DisasterSeverity.CRITICAL, 92.0, 68.0, 1.25),
        }
        condition, severity, wind, rain, radius_km = presets.get(
            dtype, ("Severe Weather Hazard", DisasterSeverity.HIGH, 45.0, 30.0, 0.90)
        )
        hazard_center = Coordinate(
            lat=round(center.lat - 0.0065, 6),
            lon=round(center.lon - 0.0165, 6),
        )
        return WeatherAssessment(
            condition=condition,
            severity=severity,
            wind_speed_kmh=wind,
            precipitation_mm_h=rain,
            hazard_radius_km=radius_km,
            danger_polygon=build_circle_polygon(hazard_center, radius_km),
            safe_zone_polygon=build_circle_polygon(hazard_center, radius_km * 1.45),
            cached=False,
            summary=(
                f"Alert: {condition} in {zone_name}. Wind {wind} km/h, rainfall {rain} mm/h. "
                f"Defined {radius_km:.2f} km exclusion polygon and outer safe staging perimeter."
            ),
        )
