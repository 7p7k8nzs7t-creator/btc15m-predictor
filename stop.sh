#!/usr/bin/env bash
# Stop the collector and the dashboard started by start.sh. Collected data is kept.
cd "$(dirname "$0")"
for pattern in "streamlit run app.py" "btc15m.collector --continuous"; do
  if pgrep -f "$pattern" > /dev/null; then pkill -f "$pattern" && echo "stopped: $pattern"; else echo "not running: $pattern"; fi
done
