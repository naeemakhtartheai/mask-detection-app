#!/usr/bin/env bash
# One-command setup and launch for macOS / Linux: starts the API and the web app
set -e
cd "$(dirname "$0")"
[ -d backend/venv ] || python3 -m venv backend/venv
backend/venv/bin/pip install -r backend/requirements.txt
(cd backend && venv/bin/python app.py) &
API_PID=$!
trap "kill $API_PID" EXIT
cd frontend && npm install && npm start
