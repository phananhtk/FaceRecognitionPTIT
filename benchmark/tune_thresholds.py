"""Chọn ngưỡng nhận diện cho hệ thống đã triển khai (SCRFD + ArcFace, luật trung bình top-5 + tỷ lệ người thứ 2).

    .venv/bin/python benchmark/tune_thresholds.py    ->  benchmark/results/thresholds.json

Dùng vector đã mã hoá của toàn bộ ảnh train (data/embeddings_arcface.npz):
* Mỗi người: ảnh xếp theo thứ tự chụp, nửa đầu làm gallery, nửa sau làm probe (khác thời điểm).
* Người quen: probe so với gallery đủ mọi người -> tỷ lệ nhận đúng / nhận nhầm / "chưa chắc chắn".
* Người lạ: lần lượt coi từng người là người lạ (bỏ người đó khỏi gallery) -> tỷ lệ bị nhận nhầm thành nhân viên.
Tỷ lệ tính theo TỪNG KHUNG HÌNH; hệ thống còn yêu cầu 3/5 khung liên tiếp cùng 1 người nên lỗi thực tế thấp hơn.
ID 200 bị loại (trùng người với ID 35 — xem benchmark/compare.py).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

TOP_K, EXCLUDE = 5, {200}
THRESHOLDS = np.round(np.arange(0.40, 0.721, 0.02), 2)
RATIOS = np.round(np.arange(0.60, 0.951, 0.05), 2)


def natural(path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path)]


def per_person_scores(sim, labels, people):
    """Điểm (probe x người) = trung bình TOP_K khoảng cách (1 - cosine) nhỏ nhất."""
    out = np.empty((sim.shape[0], len(people)), np.float32)
    for j, p in enumerate(people):
        d = 1 - sim[:, labels == p]
        k = min(TOP_K, d.shape[1])
        out[:, j] = np.partition(d, k - 1, axis=1)[:, :k].mean(1)
    return out


def decide(scores, people, threshold, ratio):
    order = np.argsort(scores, axis=1)
    best = scores[np.arange(len(scores)), order[:, 0]]
    second = scores[np.arange(len(scores)), order[:, 1]]
    accepted = (best <= threshold) & (best <= ratio * second)
    return np.array(people)[order[:, 0]], accepted, best <= threshold


def main():
    with np.load(config.EMBEDDINGS_PATH) as m:
        paths, labels, vecs = m["paths"], m["labels"], m["vectors"]
    keep = (labels >= 0) & ~np.isin(labels, list(EXCLUDE))
    paths, labels, vecs = paths[keep], labels[keep], vecs[keep]
    gal, prb = [], []
    for p in np.unique(labels):
        idx = sorted(np.where(labels == p)[0], key=lambda i: natural(str(paths[i])))
        half = len(idx) // 2
        gal += idx[:half]
        prb += idx[half:]
    gal, prb = np.array(gal), np.array(prb)
    G, P, gl, pl = vecs[gal], vecs[prb], labels[gal], labels[prb]
    people = sorted(np.unique(gl).tolist())
    print(f"{len(people)} người, gallery {len(gal)} ảnh, probe {len(prb)} ảnh")
    sim = P @ G.T
    S = per_person_scores(sim, gl, people)

    # Người lạ: bỏ cột của chính người đó
    col = np.array([people.index(u) for u in pl])
    S_open = S.copy()
    S_open[np.arange(len(S)), col] = np.inf

    grid = []
    for t in THRESHOLDS:
        for r in RATIOS:
            who, acc, _ = decide(S, people, t, r)
            right = acc & (who == pl)
            wrong = acc & (who != pl)
            _, acc_open, _ = decide(S_open, people, t, r)
            grid.append({"threshold": float(t), "ratio": float(r), "genuine_accept": float(right.mean()),
                         "genuine_wrong": float(wrong.mean()), "stranger_accept": float(acc_open.mean())})
    genuine = S[np.arange(len(S)), col]
    impostor_best = S_open.min(1)
    stats = {"people": len(people), "gallery": int(len(gal)), "probe": int(len(prb)),
             "genuine_score_p50": float(np.median(genuine)), "genuine_score_p99": float(np.percentile(genuine, 99)),
             "stranger_best_p1": float(np.percentile(impostor_best, 1)),
             "stranger_best_min": float(impostor_best.min()), "grid": grid}
    out = ROOT / "benchmark/results/thresholds.json"
    out.write_text(json.dumps(stats, indent=1))
    print(f"Điểm người quen: trung vị {stats['genuine_score_p50']:.3f}, 99% <= {stats['genuine_score_p99']:.3f}")
    print(f"Điểm gần nhất của người lạ: nhỏ nhất {stats['stranger_best_min']:.3f}, "
          f"1% <= {stats['stranger_best_p1']:.3f}")
    print("ngưỡng  tỷ lệ  nhận đúng  nhận nhầm  người lạ lọt")
    for g in grid:
        if g["ratio"] in (0.7, 0.8, 0.9) and g["threshold"] in (0.45, 0.5, 0.55, 0.6, 0.65):
            print(f"{g['threshold']:.2f}    {g['ratio']:.2f}   {g['genuine_accept']:.4f}     "
                  f"{g['genuine_wrong']:.4f}     {g['stranger_accept']:.5f}")


if __name__ == "__main__":
    main()
