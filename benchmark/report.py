"""Tạo bảng + biểu đồ từ benchmark/results/results.json (dùng cho báo cáo).

    benchmark/.venv/bin/python benchmark/report.py
    -> benchmark/results/{report.md, roc.png, accuracy.png, latency.png}
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
ORDER = ["Haar+LBPH", "MTCNN+FaceNet", "RetinaFace+ArcFace", "YOLOv8-Face+ArcFace", "SCRFD+ArcFace", "HOG+dlib"]
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # thứ tự cố định, an toàn mù màu
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pct(v):
    return f"{v * 100:.1f}%"


def main():
    res = json.loads((OUT / "results.json").read_text())
    meta = json.loads((OUT / "meta.json").read_text()) if (OUT / "meta.json").exists() else {}
    rows = [res[k] for k in ORDER if k in res]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT})

    # Đường DET: tỷ lệ bỏ sót (1 - TAR) theo FAR, cả 2 trục log -> càng sát góc dưới trái càng tốt
    floor = 1e-3
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    for r, color in zip(rows, SERIES):
        far = [max(f, 1e-5) for f in r["far"]]
        ax.plot(far, [max(1 - t, floor) for t in r["tar"]], color=color, linewidth=2, label=r["short"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(floor * 0.8, 1)
    ax.set_xlabel("FAR — tỷ lệ nhận nhầm sang người khác", color=MUTED)
    ax.set_ylabel("Tỷ lệ bỏ sót (1 − TAR)", color=MUTED)
    ax.set_title("Đường DET trên 34 nhân viên (càng thấp càng tốt; đáy = 0 lỗi)", loc="left", fontsize=11,
                 color=TEXT)
    style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(OUT / "roc.png")
    plt.close(fig)

    # Độ chính xác: top-1 và TAR@FAR=0.1% (cùng thang %)
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    names = [r["short"] for r in rows]
    xs = range(len(rows))
    w = 0.36
    b1 = ax.bar([x - w / 2 - 0.01 for x in xs], [r["top1"] for r in rows], w, color=SERIES[0],
                label="Top-1 (nhận đúng người)")
    b2 = ax.bar([x + w / 2 + 0.01 for x in xs], [r["tar_far01"] for r in rows], w, color=SERIES[1],
                label="TAR @ FAR = 0,1%")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height() * 100:.0f}",
                    ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(list(xs), names, rotation=15, ha="right")
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.set_title("Độ chính xác nhận dạng", loc="left", fontsize=11)
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png")
    plt.close(fig)

    # Độ trễ: ms / khung 1280x720 (p50), 1 chuỗi, sắp xếp
    lat = sorted(rows, key=lambda r: r["total_ms_p50"])
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    bars = ax.barh([r["short"] for r in lat], [r["total_ms_p50"] for r in lat], height=0.55, color=SERIES[0])
    for bar, r in zip(bars, lat):
        ax.text(bar.get_width() + 4, bar.get_y() + bar.get_height() / 2,
                f"{r['total_ms_p50']:.0f} ms  ({r['fps']:.1f} khung/s)", va="center", fontsize=8, color=MUTED)
    ax.invert_yaxis()
    ax.set_xlabel("ms cho 1 khung hình 1280×720 có 1 khuôn mặt (trung vị, CPU Apple M1 Max)", color=MUTED)
    ax.set_xlim(0, max(r["total_ms_p50"] for r in lat) * 1.35)
    ax.set_title("Độ trễ phát hiện + mã hoá", loc="left", fontsize=11)
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "latency.png")
    plt.close(fig)

    # Bảng markdown
    head = ("| Pipeline | Phát hiện mặt | Top-1 | EER | TAR@FAR1% | TAR@FAR0,1% | ms/khung | Model (MB) "
            "| Hiện trường: NV đúng | Hiện trường: người lạ bị từ chối |")
    lines = [f"# Kết quả so sánh pipeline (benchmark/compare.py, {meta.get('generated', '')})", "",
             f"Gallery {meta.get('gallery')} ảnh, probe {meta.get('probe')} ảnh của 34 nhân viên; hiện trường "
             f"{meta.get('field_man')} ảnh nhân viên + {meta.get('field_kid')} ảnh người lạ; độ trễ trên "
             f"{meta.get('frames')} khung video.", "", head, "|" + "---|" * 10]
    for r in rows:
        f = r["field"]
        kid = pct(f["kid_rejected"]) if f["kid_rejected"] is not None else "–"
        lines.append(f"| {r['name']} | {pct(r['detect_rate'])} | {pct(r['top1'])} | {pct(r['eer'])} | "
                     f"{pct(r['tar_far1'])} | {pct(r['tar_far01'])} | {r['total_ms_p50']:.0f} | {r['model_mb']} | "
                     f"{pct(f['man_top1'])} ({f['man_detected']}) | {kid} ({f['kid_detected']}) |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
