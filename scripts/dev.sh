#!/bin/sh
# Starts what a run needs and stays in the foreground: armd (the arm) and the app. Ctrl-C stops both.
# The wrist camera feed and the local decision model are started separately (see README); this says so if they are down.
#   VALET_PYTHON  a Python with valet's dependencies, when this checkout has no .venv
#   PORT          the app's port (default 8760)
cd "$(dirname "$0")/.." || exit 1
PY="${VALET_PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || { echo "no Python at $PY: set VALET_PYTHON to one with valet's dependencies (or run uv sync)"; exit 1; }
PORT="${PORT:-8760}"
mkdir -p runs/live
[ -f valet.toml ] || echo "warning: no valet.toml here: armd starts with defaults (no motion allowed, default port)"
pkill -f "valet.armd serve" 2>/dev/null; sleep 1
PYTHONPATH=src "$PY" -m valet.armd serve ${VALET_CONFIG:+--config "$VALET_CONFIG"} >> runs/armd.log 2>&1 &
ARMD=$!
trap 'kill $ARMD 2>/dev/null' EXIT INT TERM
sleep 5
curl -s -m 3 http://127.0.0.1:8750/state >/dev/null || { echo "armd did not start: see runs/armd.log"; exit 1; }
curl -s -m 3 -X POST -H 'content-type: application/json' -d '{"cams":["wrist"],"max_side":64}' http://127.0.0.1:8750/frames | grep -q '"wrist": {' || echo "warning: no wrist picture: start the camera feed (python -m valet.hardware.camfeed --name Innomaker --out runs/live/wrist.jpg)"
curl -s -m 3 http://127.0.0.1:8741/health >/dev/null || echo "warning: the local decision model is not answering on :8741"
echo "armd up. App: http://127.0.0.1:$PORT"
bun brain/cli.ts app --port "$PORT"
