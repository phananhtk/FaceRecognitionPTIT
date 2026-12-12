"""Service nhận dạng khuôn mặt thời gian thực (microservice thứ 2, chạy riêng với web admin).

    .venv/bin/python recognizer.py   ->  http://127.0.0.1:8001

Đọc camera (webcam / RTSP qua OpenCV / file video), nhận diện bằng SCRFD + ArcFace, tra cứu Qdrant,
ghi chấm công vào Postgres. API cho web admin:

    GET  /stream               luồng MJPEG đã vẽ khung + tên (?overlay=0: hình sạch, chỉ lật gương)
    GET  /api/live             kết quả nhận diện mới nhất cho lớp vẽ trên trình duyệt (hộp mặt, 5 điểm mốc, trạng thái)
    GET  /api/status           trạng thái + độ trễ từng bước (JSON)
    GET  /metrics              số liệu dạng Prometheus
    GET  /health               kiểm tra sống (Docker healthcheck)
    POST /api/capture/<id>     chụp 1 ảnh khuôn mặt từ camera vào thư mục train của nhân viên
    POST /api/train            mã hoá ảnh mới + đồng bộ Qdrant (chạy nền)
    GET  /api/train/status
    POST /api/names/refresh    nạp lại danh sách nhân viên (sau khi thêm / xoá)
"""
import logging
import threading
import time

import cv2
from flask import Flask, Response, jsonify, request

import config
import db
import face
import faceengine
from people import person_dirs, photos

app = Flask(__name__)
camera: face.Camera
recognizer: face.Recognizer
_train_lock = threading.Lock()


@app.get("/health")
def health():
    return jsonify(ok=True)


@app.get("/stream")
def stream():
    overlay = request.args.get("overlay") != "0"

    def frames():
        while True:
            ok, jpg = cv2.imencode(".jpg", recognizer.render(camera.read(), overlay), [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            time.sleep(0.04)
    return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


def _status():
    m = recognizer.metrics
    return {
        "model": face.MODEL_NAME, "vector_db": "Qdrant server" if recognizer.store.server else "Qdrant nhúng",
        "collection": config.QDRANT_COLLECTION, "vectors": recognizer.store.count(),
        "people": len(recognizer.names()), "camera": str(camera.source), "camera_error": camera.error,
        "camera_fps": round(camera.fps, 1), "process_interval_s": config.PROCESS_INTERVAL,
        "threshold": config.DISTANCE_THRESHOLD, "match_ratio": config.MATCH_RATIO,
        "confirm_needed": config.CONFIRM_NEEDED, "frames": m.frames, "faces": m.faces, "checkins": m.checkins,
        "uptime_s": int(time.time() - m.started), "latency_ms": m.summary(), "last_checkin": recognizer.last_checkin,
    }


@app.get("/api/status")
def api_status():
    return jsonify(_status())


STALE_S = 3.0   # khung hình / kết quả cũ hơn mức này thì coi như mất tín hiệu


def live_payload():
    """Trạng thái camera + kết quả nhận diện mới nhất (toạ độ 0–1 theo khung hình hiển thị của /stream)."""
    live, age = recognizer.live, camera.age()
    out = {"faces": [], "frame": None, "roi": None, "camera_error": None, "mirror": config.CAMERA_MIRROR,
           "confirm_needed": config.CONFIRM_NEEDED, "checkins": recognizer.metrics.checkins,
           "last_checkin": recognizer.last_checkin}
    if live:
        out.update(frame=live["frame"], roi=live["roi"], luma=live.get("luma"),
                   brightened=live.get("brightened", False))
    if camera.error:
        out.update(state="starting" if age is None and camera.error.startswith("Đang mở") else "camera_error",
                   camera_error=camera.error)
    elif age is None or live is None:
        out["state"] = "starting"
    elif age > STALE_S:
        out["state"] = "camera_lost"
    elif time.time() - live["at"] > STALE_S:
        out["state"] = "busy"          # luồng nhận diện chậm (vd đang train): chưa có kết quả mới
    else:
        out.update(state=live["state"], faces=live["faces"])
    return out


@app.get("/api/live")
def api_live():
    return jsonify(live_payload())


@app.get("/metrics")
def metrics():
    s = _status()
    lines = [
        "# HELP faceid_frames_processed_total Số khung hình đã nhận diện.",
        "# TYPE faceid_frames_processed_total counter",
        f"faceid_frames_processed_total {s['frames']}",
        "# HELP faceid_checkins_total Số lượt chấm công đã ghi.", "# TYPE faceid_checkins_total counter",
        f"faceid_checkins_total {s['checkins']}",
        "# HELP faceid_vectors Số vector khuôn mặt trong Qdrant.", "# TYPE faceid_vectors gauge",
        f"faceid_vectors {s['vectors']}",
        "# HELP faceid_camera_up 1 nếu đang đọc được camera.", "# TYPE faceid_camera_up gauge",
        f"faceid_camera_up {0 if s['camera_error'] else 1}",
        f"faceid_camera_fps {s['camera_fps']}",
        "# HELP faceid_latency_ms Thời gian từng bước nhận diện (ms).", "# TYPE faceid_latency_ms summary",
    ]
    for stage, q in s["latency_ms"].items():
        lines += [f'faceid_latency_ms{{stage="{stage}",quantile="0.5"}} {q["p50"]}',
                  f'faceid_latency_ms{{stage="{stage}",quantile="0.95"}} {q["p95"]}']
    return Response("\n".join(lines) + "\n", mimetype="text/plain; version=0.0.4")


@app.post("/api/capture/<int:user_id>")
def api_capture(user_id):
    folder = person_dirs().get(user_id)
    if not folder:
        return jsonify(error="Không tìm thấy thư mục ảnh của nhân viên"), 404
    frame = camera.read()
    if frame is None:
        return jsonify(error="Camera chưa sẵn sàng"), 503
    crop = face.capture_face(recognizer.engine, frame)
    if crop is None:
        return jsonify(error="Cần đúng 1 khuôn mặt nhìn thẳng vào camera"), 422
    cv2.imwrite(str(folder / f"photo_{int(time.time() * 1000)}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return jsonify(photos=len(photos(folder)))


def _train_job():
    state = face.train_state
    try:
        stats = face.train(recognizer.store, progress=lambda msg: state.update(message=msg))
        recognizer.names(refresh=True)
        state.update(ok=True, message=f"Xong: {stats['people']} người, {stats['faces']} khuôn mặt (mã hoá mới "
                                      f"{stats['new']} ảnh; Qdrant +{stats['added']} / -{stats['removed']}).")
    except Exception as e:
        state.update(ok=False, message=f"Lỗi: {e}")
    finally:
        state["running"] = False
        _train_lock.release()


@app.post("/api/train")
def api_train():
    if not _train_lock.acquire(blocking=False):
        return jsonify(error="Đang train, vui lòng chờ"), 409
    face.train_state.update(running=True, ok=None, message="Bắt đầu train...")
    threading.Thread(target=_train_job, daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/train/status")
def api_train_status():
    return jsonify(face.train_state)


@app.post("/api/names/refresh")
def api_names_refresh():
    return jsonify(people=len(recognizer.names(refresh=True)))


def main():
    global camera, recognizer
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    db.init(apply_schema=False)
    store = face.open_store()
    store.ensure()
    if store.count() == 0:   # lần đầu (hoặc Qdrant mới trong Docker): nạp vector từ bộ nhớ đệm / mã hoá ảnh
        _train_lock.acquire()
        face.train_state.update(running=True, ok=None, message="Nạp vector khuôn mặt vào Qdrant...")
        stats = face.train(store)
        face.train_state.update(running=False, ok=True, message=f"Đã nạp {stats['faces']} vector.")
        _train_lock.release()
    camera = face.Camera(config.CAMERA_SOURCE)
    recognizer = face.Recognizer(camera, faceengine.FaceEngine(), store)
    print(f"Service nhận dạng: {store.count()} vector trong Qdrant ({config.QDRANT_COLLECTION}), "
          f"camera {config.CAMERA_SOURCE} — http://{config.RECOGNIZER_HOST}:{config.RECOGNIZER_PORT}", flush=True)
    logging.getLogger("werkzeug").addFilter(lambda r: "/api/live" not in r.getMessage())   # web hỏi ~5 lần/giây
    app.run(host=config.RECOGNIZER_HOST, port=config.RECOGNIZER_PORT, threaded=True)


if __name__ == "__main__":
    main()
