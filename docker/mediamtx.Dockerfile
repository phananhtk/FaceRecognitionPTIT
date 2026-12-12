# Máy chủ RTSP/WebRTC + camera giả lập (phát lặp media/demo.mp4). Cấu hình và video đóng vào image,
# không bind-mount (Colima mặc định chỉ chia sẻ thư mục home với Docker).
FROM bluenviron/mediamtx:latest-ffmpeg
COPY docker/mediamtx.yml /mediamtx.yml
COPY media/demo.mp4 /media/demo.mp4
