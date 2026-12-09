#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for Aegis Swarm (FastAPI + Streamlit)
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

echo "Starting Aegis Swarm FastAPI backend on http://127.0.0.1:8000 ..."
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload &
BACKEND_PID=$!

trap 'kill $BACKEND_PID 2>/dev/null || true' EXIT

sleep 2
echo "Starting Aegis Swarm Streamlit Command Center on http://127.0.0.1:8501 ..."
streamlit run frontend/app.py --server.port 8501
