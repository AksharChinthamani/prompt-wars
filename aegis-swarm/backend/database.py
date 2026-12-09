"""SQLite WAL-mode database repository with Multi-City Presets and Mission Persistence."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Iterator

from backend.models import MissionSnapshot, VehicleRecord, WarehouseRecord

SUPPLY_TYPES = ("water_bottles", "medical_kits", "food_rations", "blankets")

REGION_SEEDS: dict[str, dict[str, object]] = {
    "hyderabad": {
        "label": "Hyderabad Metro (Telangana)",
        "center": [17.4126, 78.4392],
        "default_target": {"lat": 17.3850, "lon": 78.4867, "zone": "Musi River Basin — Sector 4"},
        "warehouses": [
            ("wh-hitec", "HITEC City Emergency Hub", 17.4435, 78.3772),
            ("wh-secbad", "Secunderabad Central Depot", 17.4399, 78.4983),
            ("wh-shamshabad", "Shamshabad Air-Cargo Relief Hub", 17.3457, 78.4520),
        ],
    },
    "san_francisco": {
        "label": "San Francisco Bay Area",
        "center": [37.7810, -122.4120],
        "default_target": {"lat": 37.7895, "lon": -122.3920, "zone": "Sector 4 (SoMa Flood Basin)"},
        "warehouses": [
            ("wh-north", "North Bay Logistics Hub", 37.8044, -122.4370),
            ("wh-central", "Central Depot — Civic Center", 37.7749, -122.4310),
            ("wh-south", "South Port Emergency Warehouse", 37.7485, -122.4080),
        ],
    },
    "miami": {
        "label": "Miami Coastal Corridor",
        "center": [25.7743, -80.1937],
        "default_target": {"lat": 25.7825, "lon": -80.1340, "zone": "Miami Beach Surge Zone"},
        "warehouses": [
            ("wh-doral", "Doral Regional Relief Hub", 25.8195, -80.3553),
            ("wh-midtown", "Midtown Emergency Depot", 25.8090, -80.1930),
            ("wh-kendall", "South Dade Supply Base", 25.6793, -80.3173),
        ],
    },
    "tokyo": {
        "label": "Tokyo Bay Metro",
        "center": [35.6762, 139.7503],
        "default_target": {"lat": 35.6495, "lon": 139.7914, "zone": "Koto Waterfront Sector"},
        "warehouses": [
            ("wh-shinjuku", "Shinjuku West Command Depot", 35.6895, 139.6917),
            ("wh-ueno", "Ueno North Logistics Hub", 35.7141, 139.7774),
            ("wh-shinagawa", "Shinagawa Port Warehouse", 35.6284, 139.7387),
        ],
    },
}


class Database:
    """Thread-safe SQLite WAL repository for warehouses, inventory, fleet, and missions."""

    def __init__(self, db_path: str, default_region: str = "hyderabad") -> None:
        self.db_path = db_path
        self.active_region = default_region if default_region in REGION_SEEDS else "hyderabad"
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create schema and seed initial data if tables are empty."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS warehouses (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inventory (
                    warehouse_id TEXT NOT NULL,
                    supply_type TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    PRIMARY KEY (warehouse_id, supply_type),
                    FOREIGN KEY (warehouse_id) REFERENCES warehouses(id)
                );

                CREATE TABLE IF NOT EXISTS vehicles (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    capacity_units INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    assigned_mission_id TEXT
                );

                CREATE TABLE IF NOT EXISTS missions (
                    mission_id TEXT PRIMARY KEY,
                    phase TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM warehouses").fetchone()[0]
            if count == 0:
                self._seed(conn, self.active_region)

    def _seed(self, conn: sqlite3.Connection, region: str) -> None:
        spec = REGION_SEEDS.get(region, REGION_SEEDS["hyderabad"])
        wh_list = spec["warehouses"]  # type: ignore[assignment]
        conn.executemany(
            "INSERT OR REPLACE INTO warehouses (id, name, lat, lon) VALUES (?, ?, ?, ?)",
            wh_list,
        )
        stock_profiles = [
            (1200, 150, 600, 400),
            (950, 220, 500, 350),
            (400, 85, 300, 500),
        ]
        inv_rows = []
        for idx, wh in enumerate(wh_list):
            wh_id = wh[0]
            w_qty, m_qty, f_qty, b_qty = stock_profiles[idx % len(stock_profiles)]
            inv_rows.extend(
                [
                    (wh_id, "water_bottles", w_qty),
                    (wh_id, "medical_kits", m_qty),
                    (wh_id, "food_rations", f_qty),
                    (wh_id, "blankets", b_qty),
                ]
            )
        conn.executemany(
            "INSERT OR REPLACE INTO inventory (warehouse_id, supply_type, quantity) VALUES (?, ?, ?)",
            inv_rows,
        )
        wh0, wh1, wh2 = wh_list[0], wh_list[1], wh_list[2]
        vehicles = [
            ("veh-01", "Aegis Heavy Truck #1", "truck", 1500, "available", wh1[2], wh1[3]),
            ("veh-02", "Aegis Heavy Truck #2", "truck", 1500, "available", wh0[2], wh0[3]),
            ("veh-03", "Rapid Relief Van #3", "van", 800, "available", wh2[2], wh2[3]),
            ("veh-04", "All-Terrain Unimog #4", "truck", 1200, "available", wh1[2], wh1[3]),
            ("veh-05", "Med-Lift Cargo Drone #5", "drone", 120, "available", wh1[2], wh1[3]),
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO vehicles
                (id, name, vehicle_type, capacity_units, status, lat, lon, assigned_mission_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
            """,
            vehicles,
        )

    def reset_seed_data(self, region: str | None = None) -> None:
        if region and region in REGION_SEEDS:
            self.active_region = region
        with self._connect() as conn:
            conn.execute("DELETE FROM missions")
            conn.execute("DELETE FROM inventory")
            conn.execute("DELETE FROM vehicles")
            conn.execute("DELETE FROM warehouses")
            self._seed(conn, self.active_region)

    def save_mission(self, snapshot: MissionSnapshot) -> None:
        payload = json.dumps(snapshot.to_sse_payload())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO missions (mission_id, phase, updated_at, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(mission_id) DO UPDATE SET
                    phase = excluded.phase,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (snapshot.mission_id, snapshot.phase.value, snapshot.updated_at, payload),
            )

    def load_missions(self) -> dict[str, MissionSnapshot]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM missions ORDER BY updated_at DESC"
            ).fetchall()
        result: dict[str, MissionSnapshot] = {}
        for row in rows:
            snap = MissionSnapshot.model_validate_json(row["payload_json"])
            result[snap.mission_id] = snap
        return result

    def list_warehouses(self) -> list[WarehouseRecord]:
        with self._connect() as conn:
            wh_rows = conn.execute("SELECT * FROM warehouses ORDER BY id").fetchall()
            inv_rows = conn.execute("SELECT * FROM inventory").fetchall()
        inv_map: dict[str, dict[str, int]] = {}
        for row in inv_rows:
            inv_map.setdefault(row["warehouse_id"], {})[row["supply_type"]] = int(
                row["quantity"]
            )
        return [
            WarehouseRecord(
                id=row["id"],
                name=row["name"],
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                inventory=inv_map.get(row["id"], {}),
            )
            for row in wh_rows
        ]

    def reserve_supplies(self, warehouse_id: str, supplies: dict[str, int]) -> None:
        with self._connect() as conn:
            for supply_type, qty in supplies.items():
                conn.execute(
                    """
                    UPDATE inventory
                    SET quantity = MAX(0, quantity - ?)
                    WHERE warehouse_id = ? AND supply_type = ?
                    """,
                    (qty, warehouse_id, supply_type),
                )

    def list_vehicles(self) -> list[VehicleRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM vehicles ORDER BY id").fetchall()
        return [
            VehicleRecord(
                id=row["id"],
                name=row["name"],
                vehicle_type=row["vehicle_type"],
                capacity_units=int(row["capacity_units"]),
                status=row["status"],
                lat=float(row["lat"]),
                lon=float(row["lon"]),
                assigned_mission_id=row["assigned_mission_id"],
            )
            for row in rows
        ]

    def get_available_vehicle(
        self, min_capacity: int = 0, vehicle_type: str | None = None
    ) -> VehicleRecord | None:
        vehicles = self.list_vehicles()
        candidates = [
            v
            for v in vehicles
            if v.status == "available"
            and v.capacity_units >= min_capacity
            and (vehicle_type is None or v.vehicle_type == vehicle_type)
        ]
        if not candidates:
            candidates = [
                v
                for v in vehicles
                if v.status == "available"
                and (vehicle_type is None or v.vehicle_type == vehicle_type)
            ]
        return candidates[0] if candidates else None

    def update_vehicle_state(
        self,
        vehicle_id: str,
        *,
        status: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        assigned_mission_id: str | None = None,
    ) -> None:
        updates: list[str] = []
        params: list[object] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if lat is not None:
            updates.append("lat = ?")
            params.append(lat)
        if lon is not None:
            updates.append("lon = ?")
            params.append(lon)
        if assigned_mission_id is not None:
            updates.append("assigned_mission_id = ?")
            params.append(assigned_mission_id)
        if not updates:
            return
        params.append(vehicle_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE vehicles SET {', '.join(updates)} WHERE id = ?",
                params,
            )
