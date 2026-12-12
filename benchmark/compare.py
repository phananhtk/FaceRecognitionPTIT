"""So sánh các pipeline nhận dạng khuôn mặt trên dữ liệu thật của hệ thống (CLO1).

    benchmark/.venv/bin/python benchmark/compare.py      # -> benchmark/results/results.json (+ ảnh biểu đồ)

Giao thức (giống nhau cho mọi pipeline):
* Mỗi nhân viên lấy tối đa PER_PERSON ảnh trải đều trong thư mục train (sắp theo thứ tự chụp);
  nửa đầu làm gallery (đăng ký), nửa sau làm probe (kiểm tra) -> hai nửa là các thời điểm khác nhau.
* Điểm của probe với mỗi người = trung bình TOP_K khoảng cách nhỏ nhất tới ảnh gallery của người đó
  (LBPH dùng khoảng cách chi-square của chính nó). Từ ma trận điểm tính top-1, EER, TAR@FAR.
* Ảnh train là ảnh cắt sát mặt (vd 224x224) nên mọi ảnh được thêm viền 25% mỗi cạnh trước khi đưa vào
  detector — giống khung hình camera thật, công bằng cho mọi pipeline.
* ID 200 bị loại: tâm vector ArcFace của ID 200 và ID 35 có cosine 0.88 (các cặp người khác nhau: trung vị
  0.08, cao nhất 0.31) — thư mục 200 chứa ảnh của chính người ID 35 (lỗi gán nhãn dữ liệu; 20 ảnh này đã
  được chuyển sang data/quarantine/ ngày 12/12/2026).
* Bộ "hiện trường": ảnh chấm công thật ngày 12/12/2026 tại nơi khác văn phòng — 1 nhân viên (ID 35, đeo
  kính khác) và 1 em bé không phải nhân viên. Chỉ lấy ảnh chụp trước FIELD_UNTIL (21:30, lúc chạy benchmark):
  63 ảnh nhân viên + 3 ảnh em bé; lượt chấm công sau đó không làm thay đổi bộ này. Ảnh train bổ sung chụp sau
  17:30 cùng ngày bị loại khỏi gallery để bài kiểm tra này vẫn là "điều kiện mới".
* Độ trễ đo trên 30 khung hình 1280x720 (1 khuôn mặt/khung) của video demo, CPU Apple M1 Max.
"""
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import faceengine  # noqa: E402

TRAIN, FIELD_DIR = ROOT / "data/train", ROOT / "data/logs/2026_12_12"
VIDEO = ROOT / "media/demo.mp4"   # video 1280x720 dựng từ ảnh thật của nhân viên ID 35 (đo độ trễ, demo RTSP)
OUT = ROOT / "benchmark/results"
PER_PERSON, TOP_K = 30, 5
CUTOFF = datetime(2026, 12, 12, 17, 30).timestamp()        # ảnh train chụp sau mốc này không vào gallery
FIELD_UNTIL = datetime(2026, 12, 12, 21, 30).timestamp()   # bộ hiện trường = ảnh chấm công trước mốc này
FIELD_PERSON = 35
EXCLUDE = {200}                      # trùng người với ID 35 (xem docstring)
KID_DIRS = ("63", "118", "146")      # thư mục log chứa ảnh em bé (phiên bản đầu dùng dlib đã chấm nhầm)


def natural(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)]


def load_split():
    gallery, probe = [], []
    for d in sorted(TRAIN.iterdir()):
        if not (d.is_dir() and d.name.split("_")[0].isdigit()):
            continue
        uid = int(d.name.split("_")[0])
        if uid in EXCLUDE:
            continue
        files = sorted((f for f in d.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
                        and f.stat().st_mtime < CUTOFF), key=natural)
        pick = [files[i] for i in sorted(set(np.linspace(0, len(files) - 1, min(PER_PERSON, len(files)))
                                             .round().astype(int)))]
        half = len(pick) // 2
        gallery += [(uid, f) for f in pick[:half]]
        probe += [(uid, f) for f in pick[half:]]
    return gallery, probe


def load_field():
    def logs(sub):
        return [f for f in sorted((FIELD_DIR / sub).glob("*.jpg")) if f.stat().st_mtime < FIELD_UNTIL]
    man = [(FIELD_PERSON, f) for sub in (str(FIELD_PERSON), "200") for f in logs(sub)]  # cả 2 thư mục là ID 35
    kid = [(-1, f) for sub in KID_DIRS for f in logs(sub)]
    return man, kid


def largest(boxes):
    return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)


# ─── Các pipeline ─────────────────────────────────────────────────────────────
# detect(bgr) -> danh sách mặt (mặt to nhất đầu tiên); represent(bgr, face) -> vector / ảnh xám (LBPH)

class HaarLBPH:
    name, short, metric = "Haar Cascade + LBPH", "Haar+LBPH", "lbph"
    weights = [Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"]

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(str(self.weights[0]))

    def detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        side = max(30, min(gray.shape) // 8)
        found = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(side, side))
        return largest([(x, y, x + w, y + h) for x, y, w, h in found])

    def represent(self, bgr, face):
        x1, y1, x2, y2 = face
        gray = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(cv2.resize(gray, (100, 100)))


class MTCNNFaceNet:
    name, short, metric = "MTCNN + FaceNet (InceptionResNetV1-VGGFace2)", "MTCNN+FaceNet", "cos"

    def __init__(self):
        import torch
        from facenet_pytorch import MTCNN, InceptionResnetV1
        torch.set_num_threads(8)
        self.torch = torch
        self.mtcnn = MTCNN(image_size=160, margin=14, keep_all=True, post_process=True, device="cpu")
        self.net = InceptionResnetV1(pretrained="vggface2").eval()
        import facenet_pytorch
        home = Path(torch.hub._get_torch_home()) / "checkpoints"        # facenet-pytorch lưu ở đây
        bundled = Path(facenet_pytorch.__file__).parent / "data"                # P-Net, R-Net, O-Net của MTCNN
        self.weights = list(home.glob("*vggface2*.pt")) + list(bundled.glob("*.pt"))

    def detect(self, bgr):
        boxes, _ = self.mtcnn.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return [] if boxes is None else largest([tuple(b) for b in boxes])

    def represent(self, bgr, face):
        crop = self.mtcnn.extract(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.array([face]), None)
        with self.torch.no_grad():
            return self.net(crop).numpy()[0]


class RetinaArcFace:
    name, short, metric = "RetinaFace (ResNet-50) + ArcFace (R50)", "RetinaFace+ArcFace", "cos"

    def __init__(self):
        from batch_face import RetinaFace
        self.det = RetinaFace(gpu_id=-1, network="resnet50")
        self.emb = faceengine.Embedder()
        self.weights = [faceengine.MODEL_DIR / "w600k_r50.onnx"] + list(
            Path.home().glob(".cache/torch/hub/checkpoints/*Resnet50*")) + list(
            Path.home().glob(".cache/torch/hub/checkpoints/*resnet50*"))

    def detect(self, bgr):
        faces = self.det(bgr, threshold=0.9, cv=True)
        return sorted(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]), reverse=True)

    def represent(self, bgr, face):
        return self.emb.embed(bgr, [face[1]])[0]


class YoloArcFace:
    name, short, metric = "YOLOv8n-Face + ArcFace (R50)", "YOLOv8-Face+ArcFace", "cos"

    def __init__(self):
        from ultralytics import YOLO
        path = ROOT / "benchmark/models/yolov8n-face.pt"
        self.model = YOLO(str(path))
        self.emb = faceengine.Embedder()
        self.weights = [path, faceengine.MODEL_DIR / "w600k_r50.onnx"]

    def detect(self, bgr):
        r = self.model.predict(bgr, conf=0.5, verbose=False, device="cpu")[0]
        return largest([tuple(b) for b in r.boxes.xyxy.cpu().numpy()])

    def represent(self, bgr, face):
        # Mô hình YOLOv8-Face dùng ở đây chỉ trả về hộp (không có điểm mốc) -> cắt vuông quanh hộp, không xoay.
        x1, y1, x2, y2 = face
        cx, cy, side = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.1
        h, w = bgr.shape[:2]
        a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        crop = bgr[b:int(min(h, cy + side / 2)), a:int(min(w, cx + side / 2))]
        return self.emb.embed_aligned([cv2.resize(crop, (112, 112))])[0]


class ScrfdArcFace:
    name, short, metric = "SCRFD-10G + ArcFace (R50)", "SCRFD+ArcFace", "cos"
    weights = [faceengine.MODEL_DIR / "det_10g.onnx", faceengine.MODEL_DIR / "w600k_r50.onnx"]

    def __init__(self):
        self.det, self.emb = faceengine.Detector(), faceengine.Embedder()

    def detect(self, bgr):
        return self.det.detect(bgr)

    def represent(self, bgr, face):
        return self.emb.embed(bgr, [face[1]])[0]


class DlibHOG:
    name, short, metric = "HOG + dlib ResNet-128 (baseline)", "HOG+dlib", "l2"

    def __init__(self):
        import face_recognition
        import face_recognition_models
        self.fr = face_recognition
        self.weights = [Path(face_recognition_models.face_recognition_model_location()),
                        Path(face_recognition_models.pose_predictor_five_point_model_location())]

    def detect(self, bgr):
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        return largest([(left, t, r, b) for t, r, b, left in self.fr.face_locations(rgb)])

    def represent(self, bgr, face):
        x1, y1, x2, y2 = face
        return np.array(self.fr.face_encodings(np.ascontiguousarray(bgr[:, :, ::-1]), [(y1, x2, y2, x1)])[0])


PIPELINES = [HaarLBPH, MTCNNFaceNet, RetinaArcFace, YoloArcFace, ScrfdArcFace, DlibHOG]


# ─── Đo ───────────────────────────────────────────────────────────────────────

def extract(pipe, items):
    """[(uid, vector/None)], số ảnh phát hiện được mặt, thời gian detect/represent (ms)."""
    out, t_det, t_rep = [], [], []
    for uid, path in items:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        img = cv2.copyMakeBorder(img, h // 4, h // 4, w // 4, w // 4, cv2.BORDER_CONSTANT)
        t0 = time.perf_counter()
        faces = pipe.detect(img)
        t1 = time.perf_counter()
        rep = pipe.represent(img, faces[0]) if faces else None
        t2 = time.perf_counter()
        t_det.append((t1 - t0) * 1000)
        if faces:
            t_rep.append((t2 - t1) * 1000)
        out.append((uid, rep))
    return out, t_det, t_rep


def class_scores(pipe, gallery, probes):
    """Ma trận khoảng cách (probe x người) + danh sách người. Nhỏ = giống."""
    people = sorted({u for u, r in gallery if r is not None})
    if pipe.metric == "lbph":
        model = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
        model.train([r for _, r in gallery if r is not None],
                    np.array([u for u, r in gallery if r is not None], dtype=np.int32))
        rows = []
        for rep in probes:
            col = cv2.face.StandardCollector_create()
            model.predict_collect(rep, col)
            dist = {}
            for label, d in col.getResults(False):
                dist.setdefault(label, []).append(d)
            rows.append([np.mean(sorted(dist[p])[:TOP_K]) for p in people])
        return np.array(rows), people
    G = np.array([r for _, r in gallery if r is not None])
    gl = np.array([u for u, r in gallery if r is not None])
    P = np.array(probes)
    if pipe.metric == "cos":
        D = 1 - (P / np.linalg.norm(P, axis=1, keepdims=True)) @ (G / np.linalg.norm(G, axis=1, keepdims=True)).T
    else:
        D = np.sqrt(np.maximum((P ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2 * P @ G.T, 0))
    return np.stack([np.sort(D[:, gl == p], axis=1)[:, :TOP_K].mean(1) for p in people], axis=1), people


def roc(genuine, impostor):
    thr = np.unique(np.concatenate([genuine, impostor]))
    tar = np.searchsorted(np.sort(genuine), thr, side="right") / len(genuine)
    far = np.searchsorted(np.sort(impostor), thr, side="right") / len(impostor)
    i = int(np.argmin(np.abs(far - (1 - tar))))
    at = {f: (float(tar[far <= f].max()) if (far <= f).any() else 0.0,
              float(thr[far <= f].max()) if (far <= f).any() else float(thr.min())) for f in (0.01, 0.001)}
    return {"eer": float((far[i] + 1 - tar[i]) / 2), "tar_far1": at[0.01][0], "thr_far1": at[0.01][1],
            "tar_far01": at[0.001][0], "far": far[::max(1, len(far) // 400)].tolist(),
            "tar": tar[::max(1, len(tar) // 400)].tolist()}


def latency(pipe, frames):
    det, total = [], []
    for f in frames:
        t0 = time.perf_counter()
        faces = pipe.detect(f)
        t1 = time.perf_counter()
        if faces:
            pipe.represent(f, faces[0])
        t2 = time.perf_counter()
        det.append((t1 - t0) * 1000)
        total.append((t2 - t0) * 1000)
    return {"det_ms_p50": float(np.median(det)), "total_ms_p50": float(np.median(total)),
            "total_ms_p95": float(np.percentile(total, 95)), "fps": float(1000 / np.median(total))}


def video_frames(n=30):
    cap, frames = cv2.VideoCapture(str(VIDEO)), []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (1280, 720)) if f.shape[:2] != (720, 1280) else f)
    return frames


def evaluate(cls, gallery_items, probe_items, man, kid, frames):
    t_load = time.perf_counter()
    pipe = cls()
    print(f"\n=== {pipe.name} (nạp model {time.perf_counter() - t_load:.1f}s)", flush=True)
    gal, td_g, tr_g = extract(pipe, gallery_items)
    prb, td_p, tr_p = extract(pipe, probe_items)
    fld, _, _ = extract(pipe, man + kid)
    found = [r is not None for _, r in gal + prb]
    ok_probe = [(u, r) for u, r in prb if r is not None]
    S, people = class_scores(pipe, gal, [r for _, r in ok_probe])
    labels = np.array([u for u, _ in ok_probe])
    col = np.array([people.index(u) for u in labels])
    top1 = (np.array(people)[S.argmin(1)] == labels)
    genuine = S[np.arange(len(S)), col]
    mask = np.ones_like(S, bool)
    mask[np.arange(len(S)), col] = False
    r = roc(genuine, S[mask])
    # Hiện trường: cùng ngưỡng FAR=1% suy ra từ bộ probe
    Sf, _ = class_scores(pipe, gal, [rep for _, rep in fld if rep is not None]) if any(
        rep is not None for _, rep in fld) else (np.empty((0, len(people))), people)
    kinds = [u for u, rep in fld if rep is not None]
    i35 = people.index(FIELD_PERSON)
    man_rows = [s for s, u in zip(Sf, kinds) if u == FIELD_PERSON]
    kid_rows = [s for s, u in zip(Sf, kinds) if u == -1]
    thr = r["thr_far1"]
    field = {
        "man_detected": f"{len(man_rows)}/{len(man)}",
        "man_top1": float(np.mean([s.argmin() == i35 for s in man_rows])) if man_rows else 0.0,
        "man_accepted": float(np.mean([s.argmin() == i35 and s[i35] <= thr for s in man_rows])) if man_rows else 0.0,
        "man_ratio_1st_2nd": float(np.median([np.sort(s)[0] / np.sort(s)[1] for s in man_rows])) if man_rows else None,
        "kid_detected": f"{len(kid_rows)}/{len(kid)}",
        "kid_rejected": float(np.mean([s.min() > thr for s in kid_rows])) if kid_rows else None,
    }
    lat = latency(pipe, frames)
    size = sum(p.stat().st_size for p in pipe.weights if Path(p).exists()) / 2 ** 20
    res = {"name": pipe.name, "short": pipe.short, "images": len(found), "people": len(people),
           "detect_rate": float(np.mean(found)), "top1": float(top1.mean()),
           "top1_incl_missed": float(top1.sum() / len(prb)), **{k: v for k, v in r.items()},
           "det_ms_crop": float(np.median(td_g + td_p)),
           "rep_ms": float(np.median(tr_g + tr_p)) if tr_g + tr_p else None,
           **lat, "model_mb": round(size, 1), "field": field}
    print(json.dumps({k: v for k, v in res.items() if k not in ("far", "tar")}, ensure_ascii=False, indent=1),
          flush=True)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gallery, probe = load_split()
    man, kid = load_field()
    frames = video_frames()
    print(f"gallery {len(gallery)} ảnh, probe {len(probe)} ảnh, {len({u for u, _ in gallery})} người; "
          f"hiện trường: {len(man)} ảnh nhân viên + {len(kid)} ảnh người lạ; {len(frames)} khung video")
    only = set(sys.argv[1:])
    path = OUT / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for cls in PIPELINES:
        if only and cls.short not in only:
            continue
        results[cls.short] = evaluate(cls, gallery, probe, man, kid, frames)
        path.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    meta = {"generated": datetime.now().isoformat(timespec="seconds"), "gallery": len(gallery),
            "probe": len(probe), "field_man": len(man), "field_kid": len(kid), "frames": len(frames),
            "per_person": PER_PERSON, "top_k": TOP_K}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
