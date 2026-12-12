#!/usr/bin/env bash
# Chuẩn bị Docker Compose lần đầu: build image, chép mô hình + ảnh train + bộ nhớ đệm vector vào volume,
# chép dữ liệu chấm công từ Postgres native (nếu có). Chạy lại an toàn (ghi đè bằng bản mới từ máy host).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f models/w600k_r50.onnx ] || bash scripts/fetch_models.sh
docker compose build
docker compose up -d postgres qdrant
docker compose create web recognizer
echo "==> Chép mô hình và ảnh train vào volume"
docker compose cp models/. recognizer:/app/models/
docker compose cp data/train recognizer:/app/data/
[ -f data/embeddings_arcface.npz ] && docker compose cp data/embeddings_arcface.npz recognizer:/app/data/
docker compose run --rm --no-deps -u root --entrypoint chown recognizer -R app /app/data /app/models
PGREADY="$(brew --prefix postgresql@16 2>/dev/null)/bin/pg_isready"; [ -x "$PGREADY" ] || PGREADY=pg_isready
if [ "${1:-}" != "--no-db" ] && "$PGREADY" -q -h localhost -p 5432 2>/dev/null; then
  echo "==> Chép dữ liệu chấm công từ Postgres native"
  docker compose up -d --wait web            # web tạo schema trước
  bash scripts/docker_seed_db.sh
fi
echo "Xong. Chạy: docker compose up -d   ->  http://localhost:8080"
