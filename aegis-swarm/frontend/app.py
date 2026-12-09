"""Aegis Swarm — Warning-Free Streamlit + Folium Dashboard (Optional Secondary UI)."""

from __future__ import annotations

import os
import time
import folium
import httpx
import streamlit as st
from streamlit_folium import st_folium

API_BASE = os.getenv("AEGIS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Aegis Swarm | Autonomous Disaster Logistics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .transcript-box {
        height: 520px; overflow-y: auto; padding: 12px; border-radius: 10px;
        background-color: #0e1117; border: 1px solid #2b313e;
    }
    .msg-card {
        padding: 10px 12px; margin-bottom: 10px; border-radius: 8px;
        border-left: 4px solid #3b82f6; background-color: #161b26;
        color: #e5e7eb; font-size: 0.90rem; line-height: 1.45;
    }
    .msg-critical { border-left-color: #ef4444; background-color: #241418; }
    .msg-warning { border-left-color: #f59e0b; background-color: #231d12; }
    .msg-success { border-left-color: #10b981; background-color: #11221c; }
    .msg-meta { font-size: 0.78rem; font-weight: 700; color: #93c5fd; margin-bottom: 4px; display: flex; justify-content: space-between; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str):
    with httpx.Client(timeout=8.0) as client:
        r = client.get(f"{API_BASE}{path}")
        r.raise_for_status()
        return r.json()


def api_post(path: str, payload: dict | None = None):
    with httpx.Client(timeout=15.0) as client:
        r = client.post(f"{API_BASE}{path}", json=payload or {})
        r.raise_for_status()
        return r.json()


if "mission_id" not in st.session_state:
    st.session_state.mission_id = None
if "auto_refresh" not in st.session_state:
    st.session_state.auto_refresh = True

st.title("🛡️ Aegis Swarm — Autonomous Multi-Agent Disaster Logistics")
st.caption("LangGraph 5-Agent Swarm · Groq AI · FastAPI + SSE · SQLite WAL")

with st.sidebar:
    st.header("🚨 Mission Control")
    preset = st.selectbox(
        "Disaster Scenario",
        ["Flash Flood in Musi Basin", "Wildfire in North Ridge", "Cyclone Surge", "Seismic Debris"],
    )
    dtype_map = {
        "Flash Flood in Musi Basin": "flood",
        "Wildfire in North Ridge": "wildfire",
        "Cyclone Surge": "cyclone",
        "Seismic Debris": "earthquake",
    }
    water = st.number_input("Water Bottles", min_value=50, max_value=1000, value=500, step=50)
    meds = st.number_input("Medical Kits", min_value=10, max_value=200, value=80, step=10)
    food = st.number_input("Food Rations", min_value=50, max_value=500, value=200, step=50)

    if st.button("🚨 Trigger Disaster", type="primary", width="stretch"):
        mission = api_post(
            "/api/missions/trigger",
            {
                "title": preset,
                "disaster_type": dtype_map[preset],
                "zone_name": "Sector 4",
                "target_location": {"lat": 17.3850, "lon": 78.4867},
                "required_supplies": {"water_bottles": int(water), "medical_kits": int(meds), "food_rations": int(food)},
            },
        )
        st.session_state.mission_id = mission["mission_id"]
        st.rerun()

    st.divider()
    st.session_state.auto_refresh = st.toggle("Auto-refresh GPS", value=st.session_state.auto_refresh)
    if st.button("🔄 Reset Demo", width="stretch"):
        api_post("/api/reset")
        st.session_state.mission_id = None
        st.rerun()

mission, warehouses, fleet = None, [], []
try:
    warehouses = api_get("/api/inventory")
    fleet = api_get("/api/fleet")
    if st.session_state.mission_id:
        mission = api_get(f"/api/missions/{st.session_state.mission_id}")
except Exception as exc:
    st.warning(f"Start FastAPI backend first (`python -m uvicorn backend.main:app --reload`). {exc}")

if mission:
    if mission["phase"] == "awaiting_human_approval":
        st.warning("⏸️ **HUMAN-IN-THE-LOOP GATE**: Approve staged dispatch below.")
        if st.button("✅ Human Approval — Dispatch Truck", type="primary", width="stretch"):
            api_post(f"/api/missions/{mission['mission_id']}/approve", {"approved": True})
            st.rerun()
    elif mission["phase"] == "dispatched":
        if st.button("💥 Simulate Bridge Collapse", type="primary", width="stretch"):
            api_post(f"/api/missions/{mission['mission_id']}/roadblock", {"name": "Bridge Collapse", "radius_km": 0.45})
            st.rerun()

col_map, col_chat = st.columns([1.65, 1.0])
with col_map:
    center = [warehouses[0]["lat"], warehouses[0]["lon"]] if warehouses else [17.4126, 78.4392]
    fmap = folium.Map(location=center, zoom_start=12, tiles="OpenStreetMap")
    for wh in warehouses:
        folium.Marker([wh["lat"], wh["lon"]], tooltip=wh["name"], icon=folium.Icon(color="blue", icon="home", prefix="fa")).add_to(fmap)
    if mission:
        t = mission["alert"]["target_location"]
        folium.Marker([t["lat"], t["lon"]], tooltip="Disaster Zone", icon=folium.Icon(color="red", icon="exclamation-triangle", prefix="fa")).add_to(fmap)
        if mission.get("weather"):
            folium.Polygon([[c["lat"], c["lon"]] for c in mission["weather"]["danger_polygon"]], color="#ef4444", fill=True, fill_opacity=0.32).add_to(fmap)
        if mission.get("route"):
            folium.PolyLine([[c["lat"], c["lon"]] for c in mission["route"]["waypoints"]], color="#0284c7", weight=5).add_to(fmap)
        if mission.get("dispatch"):
            p = mission["dispatch"]["current_position"]
            folium.Marker([p["lat"], p["lon"]], tooltip=mission["dispatch"]["vehicle_name"], icon=folium.Icon(color="green", icon="truck", prefix="fa")).add_to(fmap)
    st_folium(fmap, width=None, height=520, returned_objects=[])

with col_chat:
    st.subheader("💬 Live Agent Chat Transcript")
    if mission and mission.get("transcript"):
        cards = "".join(
            f'<div class="msg-card msg-{e.get("severity","info")}"><div class="msg-meta"><span>{e["agent"]}</span><span>{e["timestamp"]}</span></div><div>{e["message"]}</div></div>'
            for e in mission["transcript"]
        )
        st.markdown(f'<div class="transcript-box">{cards}</div>', unsafe_allow_html=True)

if mission and mission["phase"] in {"dispatched", "replanning"} and st.session_state.auto_refresh:
    time.sleep(2.5)
    st.rerun()
