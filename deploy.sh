#!/usr/bin/env bash
# deploy.sh - setup and start the AI video server

set -euo pipefail


# Create virtual environment
python3.10 -m venv .venv || python3.11 -m venv .venv || python3.12 -m venv .venv

# Activate venv
source .venv/bin/activate

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Start server (port 8000 or 8001 if busy)
if lsof -i TCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  uvicorn app.server:app --host 0.0.0.0 --port 8001 --reload
else
  uvicorn app.server:app --host 0.0.0.0 --port 8000 --reload
fi

