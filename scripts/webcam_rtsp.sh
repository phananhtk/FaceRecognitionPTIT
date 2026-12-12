#!/usr/bin/env bash
# Đẩy webcam MacBook lên máy chủ RTSP (mediamtx trong Docker Compose) tại rtsp://localhost:8554/cam.
# Docker trên macOS không đọc webcam trực tiếp được, nên ffmpeg trên máy host làm việc này.
#   ./scripts/webcam_rtsp.sh            (Ctrl+C để dừng)
#   CAMERA_URL=rtsp://mediamtx:8554/cam docker compose up -d recognizer
set -euo pipefail
command -v ffmpeg >/dev/null || { echo "Cần ffmpeg: brew install ffmpeg"; exit 1; }
DEVICE="${1:-0}"   # ffmpeg -f avfoundation -list_devices true -i ""  để xem số thứ tự camera
exec ffmpeg -hide_banner -loglevel warning -f avfoundation -framerate 30 -video_size 1280x720 -i "${DEVICE}:none" \
  -c:v libx264 -preset ultrafast -tune zerolatency -g 30 -pix_fmt yuv420p \
  -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam
