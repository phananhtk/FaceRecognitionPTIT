"""Bộ nhận dạng khuôn mặt chạy bằng ONNX Runtime — không cần dlib, không cần PyTorch.

* Detector SCRFD-10G (InsightFace, thế hệ kế tiếp RetinaFace của cùng nhóm tác giả): tìm khuôn mặt
  và 5 điểm mốc (2 mắt, mũi, 2 khoé miệng).
* ArcFace ResNet-50 (huấn luyện trên WebFace600K): ảnh mặt đã căn chỉnh 112x112 -> vector 512 chiều
  chuẩn hoá L2. Khoảng cách dùng trong hệ thống = 1 - cosine (0 = giống hệt, càng lớn càng khác).

Model lấy từ gói buffalo_l của InsightFace: models/det_10g.onnx, models/w600k_r50.onnx.
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = Path(__file__).resolve().parent / "models"
EMBED_DIM = 512
# Vị trí chuẩn của 5 điểm mốc trên ảnh 112x112 mà ArcFace được huấn luyện
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def _session(path, threads=0):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = threads      # 0 = ONNX Runtime tự chọn theo số nhân CPU
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def similarity_transform(src, dst):
    """Ma trận 2x3 (xoay + co giãn đều + tịnh tiến) đưa src về dst, bình phương tối thiểu (Umeyama)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    u, sig, vt = np.linalg.svd(d.T @ s / len(src))
    fix = np.diag([1.0, np.sign(np.linalg.det(u) * np.linalg.det(vt))])  # không cho lật gương
    rot = u @ fix @ vt
    scale = (sig * np.diag(fix)).sum() / s.var(0).sum()
    return np.hstack([scale * rot, (mu_d - scale * rot @ mu_s)[:, None]]).astype(np.float32)


class Detector:
    """SCRFD: trả về [(x1, y1, x2, y2, điểm tin cậy), 5 điểm mốc] — khuôn mặt to nhất đứng đầu."""

    def __init__(self, path=MODEL_DIR / "det_10g.onnx", input_size=640, threshold=0.5, nms=0.4, threads=0):
        self.sess = _session(path, threads)
        self.input = self.sess.get_inputs()[0].name
        self.size, self.threshold, self.nms = input_size, threshold, nms
        self._centers = {}

    def _anchor_centers(self, stride):
        if stride not in self._centers:
            n = self.size // stride
            grid = np.stack(np.mgrid[:n, :n][::-1], axis=-1).reshape(-1, 2).astype(np.float32) * stride
            self._centers[stride] = np.repeat(grid, 2, axis=0)  # 2 anchor tại mỗi vị trí
        return self._centers[stride]

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        canvas = np.zeros((self.size, self.size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (self.size, self.size), (127.5,) * 3, swapRB=True)
        outs = self.sess.run(None, {self.input: blob})
        scores, boxes, points = [], [], []
        for i, stride in enumerate((8, 16, 32)):          # đầu ra: 3 điểm số, 3 hộp, 3 bộ điểm mốc
            score = outs[i].reshape(-1)
            keep = score >= self.threshold
            if not keep.any():
                continue
            centers = self._anchor_centers(stride)[keep]
            dist = outs[i + 3].reshape(-1, 4)[keep] * stride
            kps = outs[i + 6].reshape(-1, 10)[keep] * stride
            scores.append(score[keep])
            boxes.append(np.hstack([centers - dist[:, :2], centers + dist[:, 2:]]))
            points.append((np.tile(centers, 5) + kps).reshape(-1, 5, 2))
        if not scores:
            return []
        scores, boxes, points = np.concatenate(scores), np.vstack(boxes) / scale, np.vstack(points) / scale
        xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes]
        keep = np.array(cv2.dnn.NMSBoxes(xywh, scores.tolist(), self.threshold, self.nms)).reshape(-1)
        faces = [((*boxes[k], scores[k]), points[k]) for k in keep]
        return sorted(faces, key=lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1]), reverse=True)


class Embedder:
    """ArcFace: ảnh BGR + 5 điểm mốc -> vector 512 chiều chuẩn hoá L2."""

    def __init__(self, path=MODEL_DIR / "w600k_r50.onnx", threads=0):
        self.sess = _session(path, threads)
        self.input = self.sess.get_inputs()[0].name

    @staticmethod
    def align(bgr, points):
        return cv2.warpAffine(bgr, similarity_transform(np.asarray(points, np.float32), ARCFACE_DST),
                              (112, 112), borderValue=0)

    def embed_aligned(self, faces):
        blob = cv2.dnn.blobFromImages(faces, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        vec = self.sess.run(None, {self.input: blob})[0]
        return vec / np.linalg.norm(vec, axis=1, keepdims=True)

    def embed(self, bgr, points_list):
        if not len(points_list):
            return np.empty((0, EMBED_DIM), np.float32)
        return self.embed_aligned([self.align(bgr, p) for p in points_list])


class FaceEngine:
    """Gộp detector + embedder. analyze(ảnh BGR) -> [(x1, y1, x2, y2, điểm), vector] cho từng mặt."""

    def __init__(self, det_size=640, threads=0):
        self.detector = Detector(input_size=det_size, threads=threads)
        self.embedder = Embedder(threads=threads)

    def analyze(self, bgr, max_faces=None):
        faces = self.detector.detect(bgr)[:max_faces]
        vectors = self.embedder.embed(bgr, [p for _, p in faces])
        return [(box, vec) for (box, _), vec in zip(faces, vectors)]
