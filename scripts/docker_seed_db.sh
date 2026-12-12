#!/usr/bin/env bash
# Chép dữ liệu chấm công từ Postgres native (máy Mac) sang Postgres trong Docker Compose (ghi đè bản Docker).
set -euo pipefail
cd "$(dirname "$0")/.."
SRC="${1:-postgresql://face_id:face_id@localhost:5432/faceid}"
PG="$(brew --prefix postgresql@16 2>/dev/null)/bin"; [ -x "$PG/pg_dump" ] || PG="$(dirname "$(command -v pg_dump)")"
"$PG/pg_dump" -Fc --no-owner -d "$SRC" | docker compose exec -T postgres pg_restore -U face_id -d faceid --clean --if-exists --no-owner
echo "Đã chép dữ liệu sang Postgres của Docker Compose."
