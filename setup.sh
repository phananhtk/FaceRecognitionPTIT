#!/usr/bin/env bash
# Cài đặt 1 lần trên macOS. Chạy lại nhiều lần vẫn an toàn (bước nào xong rồi sẽ bỏ qua).
set -euo pipefail
cd "$(dirname "$0")"

command -v brew >/dev/null || { echo "Cần Homebrew trước: https://brew.sh"; exit 1; }
for pkg in postgresql@16 python@3.11; do
  brew list --versions "$pkg" >/dev/null || brew install "$pkg"
done

echo "==> PostgreSQL"
brew services start postgresql@16 >/dev/null
PG="$(brew --prefix postgresql@16)/bin"
until "$PG/pg_isready" -q; do sleep 1; done
"$PG/psql" -d postgres -tAc "select 1 from pg_roles where rolname='face_id'" | grep -q 1 \
  || "$PG/psql" -d postgres -qc "create role face_id login password 'face_id'"
"$PG/psql" -d postgres -tAc "select 1 from pg_database where datname='faceid'" | grep -q 1 \
  || "$PG/createdb" -O face_id faceid
# Bảng, trigger, hàm chấm công được app tự tạo từ schema.sql mỗi lần khởi động.

if [ ! -f .env ]; then
  cp .env.example .env
  sed -i '' "s/^SECRET_KEY=.*/SECRET_KEY=$(openssl rand -hex 24)/" .env
  echo "==> Đã tạo .env — nhớ sửa ADMIN_PASSWORD"
fi

echo "==> Python venv + thư viện"
[ -x .venv/bin/python ] || "$(brew --prefix python@3.11)/bin/python3.11" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip      # "python -m pip": vẫn chạy khi thư mục bị chép/đổi chỗ
.venv/bin/python -m pip install -q -r requirements.txt

echo "==> Mô hình SCRFD + ArcFace"
bash scripts/fetch_models.sh

if [ -d data/train ] && [ ! -f data/embeddings_arcface.npz ]; then
  echo "==> Mã hoá ảnh trong data/train vào Qdrant (lần đầu ~10 phút cho 14.000 ảnh)"
  .venv/bin/python -c "import face; print(face.train(face.open_store()))"
fi

echo "Xong. Chạy demo: ./run.sh"
