"""Bộ nhận dạng ONNX: căn chỉnh 5 điểm mốc, đầu ra ArcFace."""
import cv2
import numpy as np
import pytest

import faceengine

HAS_MODELS = all((faceengine.MODEL_DIR / f).exists() for f in ("det_10g.onnx", "w600k_r50.onnx"))
needs_models = pytest.mark.skipif(not HAS_MODELS, reason="chưa tải mô hình (scripts/fetch_models.sh)")


def test_similarity_transform_recovers_known_transform():
    angle, scale, shift = np.deg2rad(12), 1.7, np.array([20.0, -5.0])
    rot = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    src = faceengine.ARCFACE_DST * 0.8 + 10
    dst = src @ rot.T + shift
    m = faceengine.similarity_transform(src.astype(np.float32), dst.astype(np.float32))
    np.testing.assert_allclose(m[:, :2], rot, atol=1e-4)
    np.testing.assert_allclose(src @ m[:, :2].T + m[:, 2], dst, atol=1e-3)


def test_align_returns_112_crop():
    img = np.full((300, 300, 3), 127, np.uint8)
    assert faceengine.Embedder.align(img, faceengine.ARCFACE_DST + 50).shape == (112, 112, 3)


@needs_models
def test_detector_finds_nothing_on_blank_image():
    assert faceengine.Detector().detect(np.zeros((480, 640, 3), np.uint8)) == []


@needs_models
def test_embedding_is_unit_512_and_flip_stable():
    rng = np.random.default_rng(1)
    face = cv2.GaussianBlur(rng.integers(0, 255, (112, 112, 3), dtype=np.uint8), (9, 9), 3)
    emb = faceengine.Embedder()
    a, b = emb.embed_aligned([face, face.copy()])
    assert a.shape == (512,) and abs(np.linalg.norm(a) - 1) < 1e-5
    assert float(a @ b) > 0.9999                               # cùng ảnh -> cùng vector
