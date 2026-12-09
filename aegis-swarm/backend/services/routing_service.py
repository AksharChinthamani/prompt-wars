"""Async Routing service supporting OpenRouteService, free OSRM street-snapping, and Shapely polygon avoidance."""

from __future__ import annotations

import heapq
import logging
import math
import uuid
import httpx
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from backend.config import Settings, get_settings
from backend.models import Coordinate, RoutePlan
from backend.resilience import CircuitBreaker, retry_async

logger = logging.getLogger("aegis.routing")


def haversine_km(a: Coordinate, b: Coordinate) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    lat1, lon1 = math.radians(a.lat), math.radians(a.lon)
    lat2, lon2 = math.radians(b.lat), math.radians(b.lon)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    h = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2.0 * r * math.asin(min(1.0, math.sqrt(h)))


def _polyline_distance_km(points: list[Coordinate]) -> float:
    return sum(haversine_km(points[i], points[i + 1]) for i in range(len(points) - 1))


def _densify_path(points: list[Coordinate], target_segments: int = 18) -> list[Coordinate]:
    """Interpolate a polyline into evenly spaced waypoints for smooth GPS simulation."""
    if len(points) < 2:
        return points
    total = _polyline_distance_km(points)
    if total <= 0:
        return points
    step_km = total / max(target_segments, 1)
    dense: list[Coordinate] = [points[0]]
    for i in range(len(points) - 1):
        p1, p2 = points[i], points[i + 1]
        seg_km = haversine_km(p1, p2)
        sub_steps = max(1, int(round(seg_km / max(step_km, 0.04))))
        for s in range(1, sub_steps + 1):
            t = s / sub_steps
            dense.append(
                Coordinate(
                    lat=round(p1.lat + (p2.lat - p1.lat) * t, 6),
                    lon=round(p1.lon + (p2.lon - p1.lon) * t, 6),
                )
            )
    return dense


class RoutingService:
    """Calculates shortest safe routes avoiding hazard and roadblock polygons.

    Strategy order:
    1. OpenRouteService API (native avoid_polygons) if key is configured.
    2. Shapely Visibility-Graph polygon avoidance + OSRM real-street snapping (free, no key!).
    3. Pure Shapely Visibility-Graph router (100% offline guarantee).
    """

    ORS_URL = "https://api.openrouteservice.org/v2/directions/driving-hgv/geojson"
    OSRM_URL = "https://router.project-osrm.org/route/v1/driving"
    AVG_EMERGENCY_SPEED_KMH = 38.0

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.breaker = CircuitBreaker(
            name="routing_api",
            failure_threshold=self.settings.circuit_breaker_threshold,
            recovery_timeout_seconds=self.settings.circuit_breaker_recovery_seconds,
        )

    async def compute_safe_route(
        self,
        start: Coordinate,
        end: Coordinate,
        avoid_polygons: list[list[Coordinate]],
        baseline_eta_minutes: float | None = None,
    ) -> RoutePlan:
        """Compute shortest route from start to end avoiding all given polygons."""
        if (
            not self.settings.use_mock_apis
            and self.settings.openrouteservice_api_key
        ):
            ors_route = await self._fetch_ors_route(
                start, end, avoid_polygons, baseline_eta_minutes
            )
            if ors_route is not None:
                return ors_route

        # Compute guaranteed polygon-free control waypoints using Shapely
        raw_control_path, raw_polys = self._compute_shapely_control_path(
            start, end, avoid_polygons
        )

        # Snap control waypoints to real city streets via free OSRM when online
        if not self.settings.use_mock_apis and self.settings.enable_osrm_roads:
            osrm_route = await self._snap_with_osrm(
                raw_control_path, raw_polys, baseline_eta_minutes
            )
            if osrm_route is not None:
                return osrm_route

        return self._build_local_route_plan(
            raw_control_path, raw_polys, start, end, baseline_eta_minutes
        )

    async def _snap_with_osrm(
        self,
        control_points: list[Coordinate],
        raw_polys: list[Polygon],
        baseline_eta_minutes: float | None,
    ) -> RoutePlan | None:
        """Snap Shapely polygon-avoiding control waypoints to real city streets via OSRM."""
        coords_str = ";".join(f"{c.lon},{c.lat}" for c in control_points)
        url = f"{self.OSRM_URL}/{coords_str}"
        params = {"overview": "full", "geometries": "geojson"}

        async def _call() -> dict:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url, params=params)
                resp.raise_for_status()
                return resp.json()

        try:
            data = await retry_async(_call, retries=1, base_delay=0.15, breaker=self.breaker)
            if data.get("code") != "Ok" or not data.get("routes"):
                return None
            rt = data["routes"][0]
            coords = rt["geometry"]["coordinates"]
            street_pts = [Coordinate(lat=round(c[1], 6), lon=round(c[0], 6)) for c in coords]

            # Safety check: ensure OSRM road snap did not cut through any danger polygon
            if raw_polys:
                merged = unary_union([p.buffer(0.0001) for p in raw_polys])
                line = LineString([(c.lon, c.lat) for c in street_pts])
                if line.crosses(merged):
                    return None

            # Downsample/densify to ~22 smooth GPS ticks
            if len(street_pts) > 26:
                step = max(1, len(street_pts) // 22)
                waypoints = street_pts[::step]
                if waypoints[-1] != street_pts[-1]:
                    waypoints.append(street_pts[-1])
            else:
                waypoints = _densify_path(street_pts, target_segments=18)

            dist_km = round(float(rt["distance"]) / 1000.0, 2)
            eta_min = round(float(rt["duration"]) / 60.0, 1)
            direct_km = haversine_km(control_points[0], control_points[-1]) * 1.22
            direct_eta = (direct_km / self.AVG_EMERGENCY_SPEED_KMH) * 60.0
            ref_eta = baseline_eta_minutes if baseline_eta_minutes is not None else direct_eta
            detour_added = round(max(0.0, eta_min - ref_eta), 1)

            return RoutePlan(
                route_id=f"rt-{uuid.uuid4().hex[:8]}",
                waypoints=waypoints,
                distance_km=dist_km,
                eta_minutes=eta_min,
                avoids_polygons_count=len(raw_polys),
                provider="osrm_shapely_hybrid",
                detour_added_minutes=detour_added,
                summary=(
                    f"Real-street safe route calculated: {dist_km:.2f} km, ETA {eta_min:.1f} min "
                    f"(+{detour_added:.1f} min detour avoiding {len(raw_polys)} hazard zone(s))."
                ),
            )
        except Exception as exc:
            logger.debug("OSRM street snap unavailable (%s); using Shapely route.", exc)
            return None

    async def _fetch_ors_route(
        self,
        start: Coordinate,
        end: Coordinate,
        avoid_polygons: list[list[Coordinate]],
        baseline_eta_minutes: float | None,
    ) -> RoutePlan | None:
        body: dict[str, object] = {
            "coordinates": [[start.lon, start.lat], [end.lon, end.lat]],
        }
        if avoid_polygons:
            multi_poly = [
                [[[c.lon, c.lat] for c in poly]]
                for poly in avoid_polygons
                if len(poly) >= 4
            ]
            if multi_poly:
                body["options"] = {
                    "avoid_polygons": {
                        "type": "MultiPolygon",
                        "coordinates": multi_poly,
                    }
                }
        headers = {
            "Authorization": self.settings.openrouteservice_api_key or "",
            "Content-Type": "application/json",
        }

        async def _call() -> dict:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(self.ORS_URL, json=body, headers=headers)
                resp.raise_for_status()
                return resp.json()

        try:
            data = await retry_async(_call, retries=1, breaker=self.breaker)
            feature = data["features"][0]
            coords_raw = feature["geometry"]["coordinates"]
            summary = feature["properties"]["summary"]
            waypoints = _densify_path(
                [Coordinate(lat=round(c[1], 6), lon=round(c[0], 6)) for c in coords_raw],
                target_segments=18,
            )
            dist_km = round(float(summary["distance"]) / 1000.0, 2)
            eta_min = round(float(summary["duration"]) / 60.0, 1)
            detour_added = (
                round(max(0.0, eta_min - baseline_eta_minutes), 1)
                if baseline_eta_minutes is not None
                else 0.0
            )
            return RoutePlan(
                route_id=f"rt-{uuid.uuid4().hex[:8]}",
                waypoints=waypoints,
                distance_km=dist_km,
                eta_minutes=eta_min,
                avoids_polygons_count=len(avoid_polygons),
                provider="openrouteservice",
                detour_added_minutes=detour_added,
                summary=(
                    f"ORS safe route calculated: {dist_km:.2f} km, ETA {eta_min:.1f} min "
                    f"(avoiding {len(avoid_polygons)} hazard zone(s))."
                ),
            )
        except Exception as exc:
            logger.warning("OpenRouteService failed (%s); falling back.", exc)
            return None

    def _compute_shapely_control_path(
        self,
        start: Coordinate,
        end: Coordinate,
        avoid_polygons: list[list[Coordinate]],
    ) -> tuple[list[Coordinate], list[Polygon]]:
        raw_polys: list[Polygon] = []
        for ring in avoid_polygons:
            if len(ring) >= 4:
                poly = Polygon([(c.lon, c.lat) for c in ring])
                if poly.is_valid and not poly.is_empty:
                    raw_polys.append(poly)

        nav_buffer = 0.0018
        check_polys = [p.buffer(0.0005) for p in raw_polys]
        merged_obstacle = unary_union(check_polys) if check_polys else None

        start_pt = (start.lon, start.lat)
        end_pt = (end.lon, end.lat)

        if (
            merged_obstacle is None
            or not LineString([start_pt, end_pt]).crosses(merged_obstacle)
            and not merged_obstacle.contains(LineString([start_pt, end_pt]))
        ):
            return [start, end], raw_polys

        nodes: list[tuple[float, float]] = [start_pt, end_pt]
        for poly in raw_polys:
            hull = poly.buffer(nav_buffer).simplify(0.0012, preserve_topology=True)
            ext_coords = list(hull.exterior.coords)[:-1]
            for vx, vy in ext_coords:
                if not merged_obstacle.contains(Point(vx, vy)):
                    nodes.append((vx, vy))

        n = len(nodes)
        adj: dict[int, list[tuple[float, int]]] = {i: [] for i in range(n)}
        for i in range(n):
            for j in range(i + 1, n):
                seg = LineString([nodes[i], nodes[j]])
                if not seg.crosses(merged_obstacle) and not merged_obstacle.contains(seg):
                    dist = haversine_km(
                        Coordinate(lat=nodes[i][1], lon=nodes[i][0]),
                        Coordinate(lat=nodes[j][1], lon=nodes[j][0]),
                    )
                    adj[i].append((dist, j))
                    adj[j].append((dist, i))

        pq: list[tuple[float, int]] = [(0.0, 0)]
        best: dict[int, float] = {0: 0.0}
        parent: dict[int, int] = {}
        while pq:
            d, u = heapq.heappop(pq)
            if u == 1:
                break
            if d > best.get(u, float("inf")):
                continue
            for w, v in adj[u]:
                nd = d + w
                if nd < best.get(v, float("inf")):
                    best[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if 1 in parent:
            idx_path = [1]
            cur = 1
            while cur != 0:
                cur = parent[cur]
                idx_path.append(cur)
            idx_path.reverse()
            raw_path = [
                Coordinate(lat=round(nodes[i][1], 6), lon=round(nodes[i][0], 6))
                for i in idx_path
            ]
        else:
            _, _, _, maxy = merged_obstacle.bounds
            mid_north = Coordinate(
                lat=round(maxy + 0.005, 6),
                lon=round((start.lon + end.lon) / 2, 6),
            )
            raw_path = [start, mid_north, end]

        return raw_path, raw_polys

    def _build_local_route_plan(
        self,
        raw_path: list[Coordinate],
        raw_polys: list[Polygon],
        start: Coordinate,
        end: Coordinate,
        baseline_eta_minutes: float | None,
    ) -> RoutePlan:
        waypoints = _densify_path(raw_path, target_segments=18)
        dist_km = round(_polyline_distance_km(waypoints), 2)
        road_dist_km = round(dist_km * 1.22, 2)
        eta_min = round((road_dist_km / self.AVG_EMERGENCY_SPEED_KMH) * 60.0, 1)

        direct_km = haversine_km(start, end) * 1.22
        direct_eta = (direct_km / self.AVG_EMERGENCY_SPEED_KMH) * 60.0
        ref_eta = baseline_eta_minutes if baseline_eta_minutes is not None else direct_eta
        detour_added = round(max(0.0, eta_min - ref_eta), 1)

        return RoutePlan(
            route_id=f"rt-{uuid.uuid4().hex[:8]}",
            waypoints=waypoints,
            distance_km=road_dist_km,
            eta_minutes=eta_min,
            avoids_polygons_count=len(raw_polys),
            provider="shapely_local_router",
            detour_added_minutes=detour_added,
            summary=(
                f"Safe bypass route calculated: {road_dist_km:.2f} km, ETA {eta_min:.1f} min "
                f"(+{detour_added:.1f} min detour avoiding {len(raw_polys)} hazard polygon(s))."
            ),
        )
