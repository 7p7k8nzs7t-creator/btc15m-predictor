#!/usr/bin/env bash
# Start the read-only Kalshi collector (kept awake with caffeinate) and the dashboard.
# Safe to re-run: anything already running is left alone.   Usage: ./start.sh [--open]
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python"
PORT="${BTC15M_PORT:-8501}"
[ -x "$PY" ] || { echo "No .venv found. Create it first: python3.12 -m venv .venv && .venv/bin/pip install -e '.[test]'"; exit 1; }
mkdir -p logs data

if pgrep -f "btc15m.collector --continuous" > /dev/null; then
  echo "collector: already running"
else
  nohup caffeinate -i "$PY" -u -m btc15m.collector --continuous >> logs/collector.log 2>&1 &
  echo "collector: started (pid $!), logging to logs/collector.log"
fi

if pgrep -f "streamlit run app.py" > /dev/null; then
  echo "dashboard: already running"
else
  nohup "$PY" -m streamlit run app.py --server.headless true --server.port "$PORT" >> logs/dashboard.log 2>&1 &
  echo "dashboard: started (pid $!), logging to logs/dashboard.log"
fi

echo "Open http://localhost:$PORT"
if [ "${1:-}" = "--open" ] && command -v open > /dev/null; then sleep 2; open "http://localhost:$PORT"; fi
