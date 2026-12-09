# 🛡️ Aegis Swarm v3 — Autonomous Multi-Agent Disaster Logistics

Production-grade 5-agent disaster logistics command center powered by **LangGraph**, **Groq AI (`openai/gpt-oss-120b`)**, **FastAPI + SSE**, **OSRM Real-Street + Shapely Polygon-Avoidance Routing**, **SQLite WAL**, and a **Satellite Tactical Map UI**.

## Highlights

- **Real Satellite & Tactical Map**: Switch between Esri Satellite Hybrid, CartoDB Tactical Dark, and OpenStreetMap Streets. Click anywhere on the map to place a custom disaster pin.
- **Multi-City Presets**: Hyderabad Metro (Telangana), San Francisco Bay, Miami Coastal Corridor, and Tokyo Bay.
- **Ultra-Fast Groq AI Inference**: All 5 swarm agents, the interactive **Commander AI Copilot**, and the one-click **Executive SITREP Generator** run on Groq `openai/gpt-oss-120b` (with automatic fallback).
- **Photorealistic Live Asset Cards**: Heavy Relief Truck, Autonomous Med-Lift Cargo Drone (with live aerial flight path), and Regional Warehouse Hubs.
- **Deploy Anywhere**: Pre-configured for **Vercel** (`vercel.json` + `api/index.py` + `/tmp` SQLite + serverless GPS stepping), **Render** (`render.yaml`), and **Docker Compose** (`docker-compose.yml`).

## Run Locally (Windows PowerShell / macOS / Linux)

```powershell
cd aegis-swarm
pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **`http://127.0.0.1:8000/`**.

## Deploy to Vercel (2 Minutes)

1. Push the `aegis-swarm` folder to GitHub (`.gitignore` automatically excludes `.env`).
2. Import the repo at **vercel.com/new**.
3. Under **Environment Variables**, add:
   - `GROQ_API_KEY` = your Groq key
   - `GROQ_MODEL` = `openai/gpt-oss-120b`
   - `AEGIS_MOCK_MODE` = `false`
   - `ENABLE_OSRM_ROADS` = `true`
4. Click **Deploy** — Vercel automatically builds `api/index.py` via `vercel.json`.

## Deploy to Render (One-Click Blueprint)

Push to GitHub → **Render Dashboard → New → Blueprint** → select repo (`render.yaml` is detected automatically) → add `GROQ_API_KEY` → Deploy.

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```
