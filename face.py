"""Nhận diện khuôn mặt cho chấm công (lõi của service nhận dạng — recognizer.py).

* Mô hình: SCRFD-10G tìm mặt + 5 điểm mốc -> căn chỉnh -> ArcFace R50 ra vector 512 chiều (faceengine.py).
  Chọn sau khi so sánh 6 pipeline trên dữ liệu thật (benchmark/compare.py).
* train(): mã hoá ảnh mới trong data/train/<id>_<tên>/ (bộ nhớ đệm data/embeddings_arcface.npz theo
  đường dẫn + thời điểm sửa) rồi đồng bộ sang Qdrant (vectordb.py).
* Nhận diện: hỏi Qdrant các ảnh gần nhất theo từng người; điểm 1 người = trung bình TOP_K khoảng cách
  (1 - cosine) nhỏ nhất. Chỉ kết luận khi điểm <= DISTANCE_THRESHOLD VÀ <= MATCH_RATIO x điểm người
  thứ 2; giống 2 người gần như nhau thì báo "chưa chắc chắn" (thà không chấm còn hơn chấm nhầm).
* Camera đọc khung hình liên tục (webcam / RTSP / file); Recognizer cứ PROCESS_INTERVAL giây nhận diện
  vùng khung vàng; cùng một người được nhận ra CONFIRM_NEEDED lần trong vài khung gần nhất (không lẫn
  người khác) thì lưu ảnh + ghi face_log vào Postgres. Thời gian từng bước được đo cho /metrics.
"""
import math
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")  # camera IP: tránh vỡ hình H.264

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from storage import db  # noqa: E402
import faceengine  # noqa: E402
import vectordb  # noqa: E402
from people import ascii_text, person_dirs, photos  # noqa: E402

YELLOW, GREEN, ORANGE, RED = (0, 255, 255), (0, 200, 0), (0, 165, 255), (0, 0, 255)
UNSURE = -1   # nhãn tạm: khuôn mặt giống 2 nhân viên gần như nhau
TOP_K = 5     # điểm của 1 người = trung bình TOP_K khoảng cách nhỏ nhất -> 1 ảnh train lạc không quyết định được
MODEL_NAME = "SCRFD-10G + ArcFace R50 (WebFace600K)"


def open_store():
    return vectordb.FaceStore(config.QDRANT_URL, config.QDRANT_PATH, config.QDRANT_COLLECTION)


# ─── Train ────────────────────────────────────────────────────────────────────

_worker_engine = None


def _init_worker():
    global _worker_engine
    _worker_engine = faceengine.FaceEngine(det_size=320, threads=2)  # ảnh train là ảnh cắt sát mặt -> 320 là đủ


def _encode_file(path):
    """Vector ArcFace của khuôn mặt lớn nhất trong ảnh train, hoặc None nếu không thấy mặt."""
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]   # ảnh cắt sát mặt: thêm viền để detector thấy đủ cả khuôn mặt
        img = cv2.copyMakeBorder(img, h // 4, h // 4, w // 4, w // 4, cv2.BORDER_CONSTANT)
        faces = _worker_engine.analyze(img, max_faces=1)
        return faces[0][1] if faces else None
    except Exception:  # ảnh hỏng -> bỏ qua
        return None


train_state = {"running": False, "message": "Sẵn sàng.", "ok": None}


def train(store, progress=print):
    """Mã hoá ảnh mới / đã sửa (giữ kết quả cũ), ghi bộ nhớ đệm, đồng bộ Qdrant. Trả về thống kê."""
    cache = {}
    if config.EMBEDDINGS_PATH.exists():
        with np.load(config.EMBEDDINGS_PATH) as m:
            cache = {p: (t, lbl, e) for p, t, lbl, e in zip(m["paths"], m["mtimes"], m["labels"], m["vectors"])}

    files = [(str(f.relative_to(config.TRAIN_DIR)), f.stat().st_mtime, user_id)
             for user_id, folder in person_dirs().items() for f in photos(folder)]
    # so mtime theo giây: chép qua docker cp / tar / ổ exFAT làm tròn phần lẻ của giây
    todo = [f for f in files if f[0] not in cache or abs(cache[f[0]][0] - f[1]) >= 1]
    progress(f"{len(files)} ảnh, cần mã hoá {len(todo)} ảnh mới...")

    if todo:  # mỗi tiến trình con có ONNX Runtime riêng -> tận dụng mọi nhân CPU
        workers = max(1, min((os.cpu_count() or 2) // 2, 6, len(todo)))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            paths = [str(config.TRAIN_DIR / t[0]) for t in todo]
            for i, ((rel, mtime, user_id), vec) in enumerate(zip(todo, pool.map(_encode_file, paths, chunksize=16)), 1):
                cache[rel] = (mtime, user_id if vec is not None else -1,
                              vec if vec is not None else np.zeros(faceengine.EMBED_DIM, np.float32))
                if i % 250 == 0:
                    progress(f"Đã mã hoá {i}/{len(todo)} ảnh...")

    entries = [(rel, *cache[rel]) for rel, _, _ in files]  # bỏ ảnh đã bị xoá khỏi thư mục
    tmp = config.EMBEDDINGS_PATH.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, paths=np.array([e[0] for e in entries]), mtimes=np.array([e[1] for e in entries]),
                 labels=np.array([e[2] for e in entries], dtype=np.int64),
                 vectors=np.array([e[3] for e in entries], dtype=np.float32).reshape(-1, faceengine.EMBED_DIM))
    os.replace(tmp, config.EMBEDDINGS_PATH)

    faces = [e for e in entries if e[2] >= 0]
    progress(f"Đồng bộ {len(faces)} vector vào Qdrant...")
    added, removed = store.sync(faces)
    return {"images": len(entries), "faces": len(faces), "people": len({e[2] for e in faces}),
            "new": len(todo), "added": added, "removed": removed}


# ─── Camera ───────────────────────────────────────────────────────────────────

class Camera:
    """Đọc camera trong luồng riêng, luôn giữ khung hình mới nhất. Mất kết nối thì tự mở lại."""

    def __init__(self, source):
        self.source = int(source) if str(source).isdigit() else source
        network = "://" in str(self.source)
        self.label = "Camera IP" if network else str(self.source)
        self.is_file = not network and isinstance(self.source, str) and Path(self.source).is_file()
        self.error = "Đang mở camera..."
        self.fps = 0.0
        self._frame, self._stamp, self._lock = None, 0.0, threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                self.error = f"Không mở được camera: {self.label}"
                time.sleep(2)
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            delay = 1 / (cap.get(cv2.CAP_PROP_FPS) or 25) if self.is_file else 0
            count, since = 0, time.time()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break                     # hết video demo / camera ngắt -> mở lại (video sẽ phát lặp)
                self.error = None
                with self._lock:
                    self._frame, self._stamp = frame, time.time()
                count += 1
                if time.time() - since >= 2:
                    self.fps, count, since = count / (time.time() - since), 0, time.time()
                if delay:
                    time.sleep(delay)
            cap.release()
            self.fps = 0.0
            time.sleep(0.2 if self.is_file else 2)

    def read(self, with_time=False):
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            return (frame, self._stamp) if with_time else frame

    def age(self):
        """Số giây từ khung hình mới nhất (None nếu chưa có khung nào)."""
        return None if self._frame is None else time.time() - self._stamp


def roi(frame):
    """Khung vàng ở giữa hình (x, y, cạnh) — chỉ nhận diện người đứng trong khung."""
    h, w = frame.shape[:2]
    if os.getenv("CAMERA_ROI"):
        # x, y, cạnh tính theo khung hình tham chiếu 2560 x 1440 của camera hành lang.
        left, top, size = map(int, os.environ["CAMERA_ROI"].split(","))
        side = round(size * min(w / 2560, h / 1440))
        x, y = round(left * w / 2560), round(top * h / 1440)
        if min(x, y) < 0 or side < 1 or x + side > w or y + side > h:
            raise ValueError("CAMERA_ROI vượt giới hạn khung hình")
        return x, y, side
    side = int(min(h, w) * 0.8)
    return (w - side) // 2, (h - side) // 2, side


def capture_face(engine, frame):
    """Cắt khuôn mặt (nới rộng 50%) làm ảnh train. None nếu không thấy đúng 1 khuôn mặt rõ."""
    faces = [f for f in engine.detector.detect(frame) if f[0][4] >= 0.6]
    if len(faces) != 1:
        return None
    x1, y1, x2, y2 = (int(v) for v in faces[0][0][:4])
    pad = (y2 - y1) // 2
    h, w = frame.shape[:2]
    crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    scale = min(1.0, 400 / max(crop.shape[:2]))
    return cv2.resize(crop, None, fx=scale, fy=scale) if scale < 1 else crop


# ─── Đo độ trễ ────────────────────────────────────────────────────────────────

class Metrics:
    """Thời gian từng bước của các lần nhận diện gần nhất (ms) + bộ đếm, cho /metrics và trang quản trị."""
    STAGES = ("detect", "embed", "search", "total", "frame_age")

    def __init__(self, size=300):
        self.samples = {s: deque(maxlen=size) for s in self.STAGES}
        self.frames = self.faces = self.checkins = 0
        self.started = time.time()

    def add(self, **ms):
        for stage, value in ms.items():
            self.samples[stage].append(value)

    def summary(self):
        out = {}
        for stage, values in self.samples.items():
            v = np.array(values) if values else np.zeros(1)
            out[stage] = {"p50": round(float(np.percentile(v, 50)), 1), "p95": round(float(np.percentile(v, 95)), 1)}
        return out


# ─── Nhận diện + chấm công ────────────────────────────────────────────────────

def decide(ranked, threshold=None, ratio=None):
    """Kết luận từ [(user_id, điểm)] xếp tăng dần -> (uid, điểm người đứng đầu).

    uid = user_id nếu đủ gần VÀ bỏ xa người thứ 2; UNSURE nếu giống 2 người gần như nhau; None = người lạ.
    """
    threshold = config.DISTANCE_THRESHOLD if threshold is None else threshold
    ratio = config.MATCH_RATIO if ratio is None else ratio
    if not ranked or ranked[0][1] > threshold:
        return None, ranked[0][1] if ranked else 1.0
    (user_id, dist), second = ranked[0], ranked[1][1] if len(ranked) > 1 else 1.0
    return (UNSURE if dist > ratio * second else user_id), dist


EDGE = 0.02   # mặt nằm sát mép khung vàng (trong 2% cạnh) -> nhắc đưa vào giữa
DIM = 0.40    # độ sáng trung bình vùng khung vàng (0–1) dưới mức này thì tăng sáng hình HIỂN THỊ
_LUTS = {}


def display_gamma(luma):
    """Gamma kéo độ sáng trung bình về ~0,45 khi phòng tối; 1.0 = giữ nguyên. Làm tròn 0,05 để dùng lại bảng tra."""
    if luma is None or luma >= DIM:
        return 1.0
    gamma = min(1.0, max(0.4, math.log(0.45) / math.log(max(luma, 0.03))))
    return round(gamma * 20) / 20


def brighten(frame, gamma):
    """Tăng sáng bằng bảng tra gamma (chỉ cho hình hiển thị; nhận dạng và ảnh lưu vẫn dùng hình gốc)."""
    if gamma >= 1.0:
        return frame
    lut = _LUTS.get(gamma)
    if lut is None:
        lut = _LUTS[gamma] = np.round((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
    return cv2.LUT(frame, lut)


def face_status(uid, user_id, confirmed):
    """Trạng thái 1 khuôn mặt: stranger | unsure | recognized (đã xác nhận đủ khung) | verifying."""
    if uid is None:
        return "stranger"
    if uid == UNSURE:
        return "unsure"
    return "recognized" if uid == user_id and confirmed else "verifying"


def live_state(faces, small):
    """Hướng dẫn cho giao diện từ kết quả 1 khung. faces: mặt đủ lớn trong khung vàng ({status, edge});
    small: số mặt quá nhỏ (đã bị bỏ qua khi nhận diện)."""
    if len(faces) > 1:
        return "multiple"
    if faces:
        if faces[0]["status"] == "recognized":
            return "recognized"
        return "off_center" if faces[0]["edge"] else faces[0]["status"]
    return "too_small" if small else "no_face"


class Recognizer:
    def __init__(self, camera, engine, store):
        self.camera, self.engine, self.store = camera, engine, store
        self.metrics = Metrics()
        self.faces = []                    # [(x1, y1, x2, y2, nhãn, màu)] để vẽ lên hình
        self.live = None                   # kết quả khung gần nhất cho giao diện (/api/live)
        self.luma = None                   # độ sáng trung bình vùng khung vàng (0–1, làm mượt theo thời gian)
        self.last_checkin = None
        self._names, self._names_at = {}, 0.0
        self._last_logged = {}             # user_id -> thời điểm ghi gần nhất (cooldown)
        self._votes = deque(maxlen=config.CONFIRM_NEEDED + 2)  # người nhận ra ở các khung hình gần nhất
        threading.Thread(target=self._run, daemon=True).start()

    def names(self, refresh=False):
        """Tên nhân viên đang làm việc (nạp lại từ DB mỗi 30 giây)."""
        if refresh or time.time() - self._names_at > 30:
            self._names, self._names_at = db.member_names(), time.time()
        return self._names

    def _run(self):
        last_stamp = None
        while True:
            started = time.time()
            frame, stamp = self.camera.read(with_time=True)
            if frame is None or started - stamp > 3:
                self._votes.clear()
            elif stamp != last_stamp:
                if last_stamp is not None and stamp - last_stamp > 3:
                    self._votes.clear()
                last_stamp = stamp
                try:
                    self._process(frame, stamp)
                except Exception as e:  # không để lỗi DB/Qdrant/ảnh làm dừng luồng nhận diện
                    print("[recognizer]", e)
            time.sleep(max(0.0, config.PROCESS_INTERVAL - (time.time() - started)))

    def identify(self, vector, names):
        return decide(self.store.match(vector, TOP_K, user_ids=names.keys()) if names else [])

    def _process(self, frame, stamp):
        t0 = time.perf_counter()
        x, y, side = roi(frame)
        crop = frame[y:y + side, x:x + side]
        luma = float(cv2.cvtColor(crop[::4, ::4], cv2.COLOR_BGR2GRAY).mean()) / 255
        self.luma = luma if self.luma is None else 0.8 * self.luma + 0.2 * luma
        raw = self.engine.detector.detect(crop)
        detected = [f for f in raw if f[0][3] - f[0][1] >= side * 0.12]  # bỏ mặt quá nhỏ
        t1 = time.perf_counter()
        vectors = self.engine.embedder.embed(crop, [p for _, p in detected])
        t2 = time.perf_counter()
        names = self.names()
        found, best = [], None
        for ((x1, y1, x2, y2, _), _), vec in zip(detected, vectors):
            uid, dist = self.identify(vec, names)
            found.append((x + int(x1), y + int(y1), x + int(x2), y + int(y2), uid, dist))
            if uid not in (None, UNSURE) and (best is None or dist < best[1]):
                best = (uid, dist)
        t3 = time.perf_counter()

        # Xác nhận: trong vài khung hình gần nhất, cùng 1 người được nhận ra CONFIRM_NEEDED lần
        # và không khung nào ra người khác (khung "chưa chắc chắn" không tính phiếu cho ai)
        self._votes.append(best[0] if best else None)
        tally = Counter(v for v in self._votes if v is not None)
        user_id, count = tally.most_common(1)[0] if tally else (None, 0)
        confirmed = len(tally) == 1 and count >= config.CONFIRM_NEEDED

        faces = []
        for x1, y1, x2, y2, uid, dist in found:
            pct = f"{(1 - dist) * 100:.0f}%"
            status = face_status(uid, user_id, confirmed)
            if status == "stranger":
                faces.append((x1, y1, x2, y2, f"Khong xac dinh {pct}", RED))
            elif status == "unsure":
                faces.append((x1, y1, x2, y2, "Chua chac chan - nhin thang camera", ORANGE))
            elif status == "recognized":
                faces.append((x1, y1, x2, y2, f"{ascii_text(names[uid])} {pct}", GREEN))
            else:
                faces.append((x1, y1, x2, y2, f"{ascii_text(names[uid])} {pct} [{tally[uid]}/{config.CONFIRM_NEEDED}]",
                              ORANGE))
        self.faces = faces
        self.metrics.frames += 1
        self.metrics.faces += len(found)
        if found:   # chỉ tính độ trễ của khung có mặt người (khung trống chỉ tốn bước detect)
            self.metrics.add(detect=(t1 - t0) * 1000, embed=(t2 - t1) * 1000, search=(t3 - t2) * 1000,
                             total=(t3 - t0) * 1000, frame_age=(time.time() - stamp) * 1000)

        if confirmed and time.time() - self._last_logged.get(user_id, 0) >= config.COOLDOWN_SECONDS:
            self._log(user_id, names[user_id], crop)
        self.live = self._live(frame.shape, (x, y, side), detected, found, len(raw) - len(detected),
                               user_id, confirmed, tally, names)

    def _live(self, shape, box, detected, found, small, user_id, confirmed, tally, names):
        """Kết quả khung này cho lớp vẽ trên trình duyệt: toạ độ chuẩn hoá 0–1 theo khung hình HIỂN THỊ
        (đã lật gương nếu CAMERA_MIRROR, giống /stream); 5 điểm mốc SCRFD: 2 mắt, mũi, 2 khoé miệng."""
        h, w = shape[:2]
        x, y, side = box
        # float(): toạ độ SCRFD là numpy.float32, jsonify không tuần tự hoá được
        fx = (lambda v: round(float(w - v) / w, 4)) if config.CAMERA_MIRROR else (lambda v: round(float(v) / w, 4))
        fy = lambda v: round(float(v) / h, 4)  # noqa: E731
        faces = []
        for ((x1, y1, x2, y2, _), pts), (*_, uid, _dist) in zip(detected, found):
            status = face_status(uid, user_id, confirmed)
            left, right = sorted((fx(x + x1), fx(x + x2)))
            item = {"box": [left, fy(y + y1), right, fy(y + y2)],
                    "points": [[fx(x + px), fy(y + py)] for px, py in pts],
                    "status": status, "edge": bool(min(x1, y1, side - x2, side - y2) < side * EDGE)}
            if status == "verifying":
                item["votes"] = tally.get(uid, 0)
            if status == "recognized":
                item["user_id"], item["name"] = uid, names[uid]
                logged = self._last_logged.get(uid)
                if logged and time.time() - logged < config.COOLDOWN_SECONDS:
                    item["logged_at"] = datetime.fromtimestamp(logged).strftime("%H:%M:%S")
            faces.append(item)
        return {"at": time.time(), "frame": [w, h], "roi": [(w - x - side if config.CAMERA_MIRROR else x) / w,
                        y / h, side / w, side / h],
                "faces": faces, "state": live_state(faces, small), "luma": round(self.luma or 0, 3),
                "brightened": bool(config.DISPLAY_BRIGHTEN and display_gamma(self.luma) < 1)}

    def _log(self, user_id, name, image):
        now = datetime.now().replace(microsecond=0)
        img_url = f"logs/{now:%Y_%m_%d}/{user_id}/{int(now.timestamp())}.jpg"
        path = config.LOG_DIR.parent / img_url
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        db.add_log(user_id, name, now, img_url)
        self._last_logged[user_id] = time.time()
        self._votes.clear()
        self.metrics.checkins += 1
        self.last_checkin = {"user_id": user_id, "name": name, "time": now.isoformat()}
        print(f"Xin chào {name} (ID {user_id}) lúc {now:%H:%M:%S}", flush=True)

    def render(self, frame, overlay=True):
        """Khung hình hiển thị: khung vàng + ô mặt + tên (lật gương nếu CAMERA_MIRROR).
        overlay=False: chỉ lật gương, không vẽ gì — giao diện tự vẽ lớp phủ từ /api/live."""
        if frame is None:
            frame = np.zeros((720, 1280, 3), np.uint8)
            if overlay:
                cv2.putText(frame, ascii_text(self.camera.error or "Khong co hinh"), (40, 360),
                            cv2.FONT_HERSHEY_DUPLEX, 1.0, RED, 2, cv2.LINE_AA)
            return frame
        w = frame.shape[1]
        flip = (lambda v: w - v) if config.CAMERA_MIRROR else (lambda v: v)
        if config.CAMERA_MIRROR:
            frame = cv2.flip(frame, 1)
        if config.DISPLAY_BRIGHTEN:
            frame = brighten(frame, display_gamma(self.luma))   # phòng tối: hình hiển thị sáng hơn
        if not overlay:
            return frame
        x, y, side = roi(frame)
        cv2.rectangle(frame, (x, y), (x + side, y + side), YELLOW, 3)
        cv2.putText(frame, "CHAM CONG KHUON MAT", (x + 10, y + side - 15),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, YELLOW, 2, cv2.LINE_AA)
        for x1, y1, x2, y2, label, color in self.faces:
            left, right = sorted((flip(x1), flip(x2)))
            cv2.rectangle(frame, (left, y1), (right, y2), color, 3)
            cv2.putText(frame, label, (left, max(20, y1 - 10)), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2, cv2.LINE_AA)
        return frame
