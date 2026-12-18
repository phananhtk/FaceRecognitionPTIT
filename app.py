"""FaceID chấm công — Web Admin (microservice 1): camera chấm công, bảng công, nhân viên và train.
Nhận dạng khuôn mặt chạy ở service riêng: recognizer.py (RECOGNIZER_URL).

    .venv/bin/python app.py   ->  http://localhost:5001

Trang:  /        camera chấm công (kiosk) — luồng video lấy từ service nhận dạng
        /report  bảng chấm công: xem, sửa giờ, ghi chú, xuất Excel
        /admin   nhân viên: thêm, chụp ảnh khuôn mặt, train; trạng thái + độ trễ service nhận dạng
"""
import base64
import logging
import hmac
import json
import shutil
import time
import traceback
import threading
import uuid
import urllib.error
import urllib.request
from datetime import date, datetime

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, redirect, render_template, request, send_file,
                   send_from_directory, session)
from werkzeug.exceptions import HTTPException

import config
from storage import db
import excel
from people import ascii_text, person_dirs, photos

app = Flask(__name__)
app.secret_key = config.SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"  # chặn trang lạ gửi request sửa dữ liệu kèm cookie admin (CSRF)


# ─── Gọi service nhận dạng ────────────────────────────────────────────────────

def recognizer(method, path, timeout=10):
    """(JSON, mã HTTP) từ service nhận dạng; 503 nếu service chưa chạy."""
    req = urllib.request.Request(config.RECOGNIZER_URL + path, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}"), r.status
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b"{}"), e.code
    except (OSError, ValueError):
        return {"error": "Service nhận dạng chưa chạy (recognizer.py)"}, 503


def relay(method, path):
    body, code = recognizer(method, path)
    return jsonify(body), code


# ─── Đăng nhập (1 tài khoản quản trị trong .env) ─────────────────────────────

def admin_required(view):
    def wrapper(*args, **kwargs):
        if session.get("admin"):
            return view(*args, **kwargs)
        if request.path.startswith("/api/"):
            return jsonify(error="Vui lòng đăng nhập"), 401
        return redirect(f"/login?next={request.path}")
    wrapper.__name__ = view.__name__
    return wrapper


@app.route("/login", methods=["GET", "POST"])
def login():
    next_url = request.values.get("next", "/report")
    if not next_url.startswith("/") or next_url.startswith("//"):
        next_url = "/report"
    error = None
    if request.method == "POST":
        same = lambda a, b: hmac.compare_digest(a.encode(), b.encode())  # noqa: E731
        if (same(request.form.get("username", ""), config.ADMIN_USER)
                and same(request.form.get("password", ""), config.ADMIN_PASSWORD)):
            session["admin"] = True
            return redirect(next_url)
        error = "Sai tên đăng nhập hoặc mật khẩu"
    return render_template("login.html", page="login", error=error, next=next_url)


@app.get("/logout")
def logout():
    session.clear()
    return redirect("/")


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        return e
    if isinstance(e, (ValueError, KeyError, TypeError)):
        return jsonify(error=f"Dữ liệu không hợp lệ: {e}"), 400
    traceback.print_exc()
    return jsonify(error=str(e)), 500


# ─── Trang ────────────────────────────────────────────────────────────────────

@app.get("/")
def kiosk_page():
    return render_template("kiosk.html", page="kiosk")


@app.get("/report")
@admin_required
def report_page():
    return render_template("report.html", page="report")


@app.get("/admin")
@admin_required
def admin_page():
    return render_template("admin.html", page="admin")


@app.get("/video_feed")
def video_feed():
    """Chuyển tiếp luồng MJPEG (hình camera đã vẽ khung + tên) từ service nhận dạng -> trình duyệt
    chỉ cần nói chuyện với 1 địa chỉ (web admin)."""
    path = "/stream?overlay=0" if request.args.get("overlay") == "0" else "/stream"   # 0: hình sạch cho kiosk
    try:
        upstream = urllib.request.urlopen(config.RECOGNIZER_URL + path, timeout=5)
    except OSError:
        return jsonify(error="Service nhận dạng chưa chạy"), 503

    def stream():
        with upstream:
            while chunk := upstream.read1(65536):
                yield chunk
    return Response(stream(), content_type=upstream.headers["Content-Type"])


@app.get("/api/live")
def api_live():
    """Kết quả nhận diện mới nhất (hộp mặt, điểm mốc, trạng thái) để trang camera vẽ lớp phủ."""
    body, code = recognizer("GET", "/api/live", timeout=2)
    resp = jsonify(body)
    resp.status_code, resp.headers["Cache-Control"] = code, "no-store"
    return resp


@app.get("/logs/<path:path>")
def log_image(path):
    # Khách (màn chấm công) chỉ xem được ảnh của các lượt đang hiện ở "Lượt chấm công gần đây"
    if not session.get("admin") and f"logs/{path}" not in {r["img_url"] for r in db.recent_logs()}:
        return jsonify(error="Vui lòng đăng nhập"), 401
    return send_from_directory(config.LOG_DIR, path)


# ─── API bảng chấm công ───────────────────────────────────────────────────────

def _range():
    """Khoảng ngày + nhân viên từ query string (?from=YYYY-MM-DD&to=...&userId=...)."""
    day_from = date.fromisoformat(request.args.get("from") or date.today().isoformat())
    day_to = date.fromisoformat(request.args.get("to") or day_from.isoformat())
    day_from, day_to = min(day_from, day_to), max(day_from, day_to)
    if (day_to - day_from).days > 92:
        raise ValueError("chỉ xem tối đa 3 tháng")
    user_id = request.args.get("userId")
    return day_from, day_to, int(user_id) if user_id else None


def _image_url(img_url):
    return f"/{img_url}" if img_url and (config.LOG_DIR.parent / img_url).is_file() else None


@app.get("/api/members")
@admin_required
def api_members():
    return jsonify(db.members())


@app.get("/api/categories")
@admin_required
def api_categories():
    return jsonify(db.categories())


@app.get("/api/report")
@admin_required
def api_report():
    reasons = {c["code"]: c["name"] for c in db.categories() if c["type"] == "REASON"}
    result = []
    for r in db.report(*_range()):
        for slot in db.SLOTS:
            r[slot] = r[slot].strftime("%H:%M:%S") if r[slot] else None
            r[f"{slot}_reason_name"] = reasons.get(r[f"{slot}_reason"])
        r["report_day"] = r["report_day"].isoformat() if r["report_day"] else None
        for key in ("nghi_phep", "nghi_khong_phep"):
            r[key] = float(r[key]) if r[key] is not None else None
        result.append(r)
    return jsonify(result)


@app.get("/api/export")
@admin_required
def api_export():
    day_from, day_to, user_id = _range()
    members = [m for m in db.members() if user_id in (None, m["id"])]
    title = (f"Danh sách chấm công ngày {day_from:%d/%m/%Y}" if day_from == day_to
             else f"Danh sách chấm công từ {day_from:%d/%m/%Y} đến {day_to:%d/%m/%Y}")
    data = excel.build(db.report(day_from, day_to, user_id), members, day_from, day_to, title)
    return send_file(__import__("io").BytesIO(data), as_attachment=True,
                     download_name=f"cham_cong_{day_from:%Y%m%d}_{day_to:%Y%m%d}.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.get("/api/images")
@admin_required
def api_images():
    """Ảnh chụp lúc chấm công quanh một mốc giờ (±15 phút)."""
    when = datetime.fromisoformat(request.args["at"])
    logs = db.images_near(int(request.args["userId"]), when)
    return jsonify([{"time": r["log_date"].strftime("%H:%M:%S"), "url": url}
                    for r in logs if (url := _image_url(r["img_url"]))])


@app.get("/api/recent")
def api_recent():
    items = [{"id": r["id"], "user_id": r["user_id"], "full_name": r["full_name"],
              "time": r["log_date"].strftime("%H:%M:%S"), "date": r["log_date"].date().isoformat(),
              "url": _image_url(r["img_url"])} for r in db.recent_logs()]
    return jsonify(items=items, **db.today_summary())


def _save_upload(user_id, when, data_url):
    """Lưu ảnh base64 (data URL) do người dùng tải lên vào thư mục logs, trả về img_url."""
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("ảnh không đọc được")
    img_url = f"logs/{when:%Y_%m_%d}/{user_id}/{int(when.timestamp())}.jpg"
    (config.LOG_DIR.parent / img_url).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(config.LOG_DIR.parent / img_url), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return img_url


@app.post("/api/time")
@admin_required
def api_add_time():
    body = request.get_json(force=True)
    user_id, slot = int(body["user_id"]), body["slot"]
    if slot not in db.SLOTS:
        raise ValueError("buổi không hợp lệ")
    day = date.fromisoformat(body["day"])
    when = datetime.fromisoformat(f"{day.isoformat()}T{body['time']}")
    name = db.member_names()[user_id]
    img_url = _save_upload(user_id, when, body["image"]) if body.get("image") else None
    db.set_time(user_id, day, slot, when, name, img_url)
    return jsonify(ok=True)


@app.post("/api/note")
@admin_required
def api_add_note():
    body = request.get_json(force=True)
    user_id = int(body["user_id"])
    reasons = {c["code"] for c in db.categories() if c["type"] == "REASON"}
    if body["time_code"] not in db.NOTE_SLOTS or body["reason"] not in reasons:
        raise ValueError("loại ghi chú / buổi không hợp lệ")
    db.set_note(user_id, date.fromisoformat(body["day"]), body["time_code"], body["reason"],
                str(body.get("note") or "")[:500], db.member_names()[user_id])
    return jsonify(ok=True)


@app.delete("/api/members/<int:user_id>")
@admin_required
def api_delete_member(user_id):
    """Xoá mềm nhân viên; ảnh train chuyển sang data/deleted (không xoá hẳn)."""
    db.delete_member(user_id)
    folder = person_dirs().get(user_id)
    if folder:
        config.TRASH_DIR.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), config.TRASH_DIR / f"{folder.name}_{int(time.time())}")
    recognizer("POST", "/api/names/refresh")   # ngừng nhận diện người này ngay (vector xoá ở lần train sau)
    return jsonify(ok=True)


# ─── API nhân viên + train ────────────────────────────────────────────────────

@app.get("/api/employees")
@admin_required
def api_employees():
    dirs = person_dirs()
    return jsonify([{**m, "photos": len(photos(dirs.get(m["id"])))} for m in db.members()])


@app.post("/api/employees")
@admin_required
def api_add_employee():
    body = request.get_json(force=True)
    user_id, name = int(str(body.get("id", "")).strip()), str(body.get("name", "")).strip()
    if user_id <= 0 or not name:
        raise ValueError("cần mã nhân viên (số dương) và họ tên")
    if not db.add_member(user_id, name):
        return jsonify(error=f"Mã nhân viên {user_id} đã tồn tại"), 409
    if user_id not in person_dirs():
        (config.TRAIN_DIR / f"{user_id}_{ascii_text(name)}").mkdir(parents=True, exist_ok=True)
    recognizer("POST", "/api/names/refresh")
    return jsonify(ok=True)


@app.post("/api/employees/<int:user_id>/capture")
@admin_required
def api_capture(user_id):
    if request.mimetype != "image/jpeg":
        return jsonify(error="Cần gửi ảnh JPEG từ camera máy đang truy cập"), 415
    if not request.content_length or request.content_length > 2 * 1024 * 1024:
        return jsonify(error="Ảnh quá lớn hoặc trống"), 413
    name = db.member_names().get(user_id)
    if not name:
        return jsonify(error="Nhân viên không còn hoạt động"), 404
    data = request.get_data(cache=False)
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Ảnh JPEG không hợp lệ")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or max(frame.shape[:2]) > 1600:
        raise ValueError("Không đọc được ảnh hoặc kích thước vượt quá 1600 pixel")
    with _capture_lock:
        crop = _client_face(frame)
        if crop is None:
            return jsonify(error="Chỉ để một khuôn mặt rõ trong khung hình"), 422
        folder = person_dirs().get(user_id)
        if folder is None:
            safe_name = "".join(c for c in ascii_text(name) if c.isalnum() or c == " ").strip()
            folder = config.TRAIN_DIR / f"{user_id}_{safe_name}"
            folder.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ValueError("Không thể lưu ảnh")
        target = folder / f"client_{uuid.uuid4().hex}.jpg"
        temp = target.with_suffix(".tmp")
        temp.write_bytes(encoded.tobytes())
        temp.replace(target)
        return jsonify(photos=len(photos(folder)))


_capture_lock = threading.Lock()
_capture_engine = None


def _client_face(frame):
    from types import SimpleNamespace

    import face
    import faceengine

    global _capture_engine
    if _capture_engine is None:
        _capture_engine = SimpleNamespace(detector=faceengine.Detector(threads=2))
    return face.capture_face(_capture_engine, frame)


@app.post("/api/train")
@admin_required
def api_train():
    return relay("POST", "/api/train")


@app.get("/api/train/status")
@admin_required
def api_train_status():
    return relay("GET", "/api/train/status")


@app.get("/api/system")
@admin_required
def api_system():
    """Trạng thái service nhận dạng: mô hình, số vector Qdrant, camera, độ trễ từng bước."""
    return relay("GET", "/api/status")


def main():
    config.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    db.init()
    if config.DB_BACKEND == "postgres":
        db.sync_members({uid: d.name.split("_", 1)[1] for uid, d in person_dirs().items()})
    print(f"Web admin: http://localhost:{config.PORT}  (service nhận dạng: {config.RECOGNIZER_URL})", flush=True)
    # trang camera hỏi /api/live ~5 lần/giây và /api/recent mỗi giây: không ghi log từng lượt
    quiet = ("/api/live", "/api/recent")
    logging.getLogger("werkzeug").addFilter(lambda r: not any(p in r.getMessage() for p in quiet))
    app.run(host=config.HOST, port=config.PORT, threaded=True)


if __name__ == "__main__":
    main()
