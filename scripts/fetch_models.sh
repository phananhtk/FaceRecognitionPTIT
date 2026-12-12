#!/usr/bin/env bash
# Tải mô hình nhận dạng (SCRFD-10G + ArcFace R50, gói buffalo_l của InsightFace) vào models/ và kiểm tra SHA-256.
# Chạy lại an toàn: file đã có và đúng mã băm thì bỏ qua.
set -euo pipefail
cd "$(dirname "$0")/.."
URL="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
declare -a NAMES=(det_10g.onnx w600k_r50.onnx)
declare -a SUMS=(5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91
                 4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43)
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
ok() { [ -f "models/$1" ] && [ "$(sha "models/$1")" = "$2" ]; }

mkdir -p models
if ok "${NAMES[0]}" "${SUMS[0]}" && ok "${NAMES[1]}" "${SUMS[1]}"; then echo "Mô hình đã có (SHA-256 khớp)."; exit 0; fi
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
echo "==> Tải $URL (~280MB)"
curl -fL --retry 3 -o "$tmp/buffalo_l.zip" "$URL"
for i in 0 1; do
  unzip -o -j -q "$tmp/buffalo_l.zip" "${NAMES[$i]}" -d "$tmp"
  [ "$(sha "$tmp/${NAMES[$i]}")" = "${SUMS[$i]}" ] || { echo "Sai SHA-256: ${NAMES[$i]}"; exit 1; }
  mv "$tmp/${NAMES[$i]}" "models/${NAMES[$i]}"
done
echo "Xong: models/${NAMES[0]}, models/${NAMES[1]}"
