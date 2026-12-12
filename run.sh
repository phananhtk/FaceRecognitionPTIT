#!/usr/bin/env bash
# Chạy demo native trên macOS: service nhận dạng (nền) + web admin. Ctrl+C dừng cả hai.
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Chưa cài đặt — chạy ./setup.sh trước"; exit 1; }
brew services start postgresql@16 >/dev/null 2>&1 || true
PORT="$(grep -E '^PORT=' .env 2>/dev/null | cut -d= -f2 || true)"; PORT="${PORT:-5001}"

.venv/bin/python recognizer.py &
REC=$!
trap 'kill $REC 2>/dev/null || true' EXIT INT TERM
( sleep 5; open "http://localhost:$PORT" ) &
.venv/bin/python app.py
