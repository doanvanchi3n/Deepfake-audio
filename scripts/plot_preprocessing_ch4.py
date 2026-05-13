"""
Vẽ Hình 4.2 – Sơ đồ khối pipeline tiền xử lý audio (riêng cho Chương 4).

Cách dùng:
    .venv/bin/python scripts/plot_preprocessing_ch4.py
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = "docs/images/hinh_4_2_pipeline_tien_xu_ly.png"


def add_box(ax, xy, w, h, text, fc, text_color="#111", fontsize=10.5):
    x, y = xy
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=1.5,
        facecolor=fc,
        edgecolor="#263238",
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold",
        color=text_color,
    )
    return x + w / 2, y + h, x + w / 2, y


def add_arrow(ax, x1, y1, x2, y2):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=18,
        lw=2.2,
        color="#37474F",
    )
    ax.add_patch(arr)


def main():
    fig, ax = plt.subplots(figsize=(8.5, 11))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12.5)
    ax.set_aspect("equal")
    ax.axis("off")

    cx = 5.0
    bw = 6.2
    bh = 0.72
    gap = 0.38

    colors = [
        "#546E7A",
        "#1976D2",
        "#0288D1",
        "#00838F",
        "#00695C",
        "#2E7D32",
        "#558B2F",
    ]

    steps = [
        "Đầu vào\nFile audio (.wav / .mp3)",
        "Load waveform\nTensor [channels, samples]",
        "Chuyển Mono\nTrung bình các kênh → 1 kênh",
        "Resample\n→ 16.000 Hz",
        "Chuẩn hóa biên độ\nx / (max|x| + ε) → [-1, 1]",
        "Cắt / Pad độ dài\n→ 4 giây (64.000 mẫu @ 16 kHz)",
        "Đầu ra tiền xử lý\nWaveform 1D → Feature Extractor",
    ]

    y_top = 11.35
    y = y_top
    centers = []
    for i, (txt, col) in enumerate(zip(steps, colors)):
        tc = "white" if i < 6 else "#1B5E20"
        add_box(ax, (cx - bw / 2, y - bh), bw, bh, txt, col, text_color=tc)
        centers.append((cx, y - bh / 2))
        y -= bh + gap

    for i in range(len(centers) - 1):
        x1, cy1 = centers[i]
        x2, cy2 = centers[i + 1]
        add_arrow(ax, x1, cy1 - bh / 2 - 0.02, x2, cy2 + bh / 2 + 0.02)

    fig.suptitle(
        "Hình 4.2 – Pipeline tiền xử lý tín hiệu âm thanh (Chương 4)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax.text(
        5.0,
        0.55,
        "Pipeline thống nhất cho huấn luyện và suy luận",
        ha="center",
        va="center",
        fontsize=11,
        style="italic",
        color="#455A64",
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(
        OUT_PATH,
        dpi=180,
        bbox_inches="tight",
        facecolor="#FAFAFA",
        pad_inches=0.35,
    )
    print(f"Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
