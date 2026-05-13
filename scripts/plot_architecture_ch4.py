"""
Vẽ Hình 4.3 – Kiến trúc tổng thể: Backbone → Mean+Std → Classifier.

Cách dùng:
    .venv/bin/python scripts/plot_architecture_ch4.py
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT_PATH = "docs/images/hinh_4_3_kien_truc_backbone_pooling_classifier.png"


def box(ax, xy, w, h, text, fc, ec="#263238", fs=9.0, tc="white", bold=True):
    x, y = xy
    b = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.4,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(b)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        linespacing=1.15,
    )


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=14,
            lw=1.9,
            color="#37474F",
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(16.2, 7.2))
    ax.set_xlim(-0.2, 16.4)
    ax.set_ylim(0.8, 7.4)
    ax.axis("off")

    y_row = 5.05
    h = 1.05
    yc = y_row + h / 2

    x_in = 0.22
    w_in = 2.62
    h_in = 1.12
    box(
        ax,
        (x_in, y_row - (h_in - h) / 2),
        w_in,
        h_in,
        "Đầu vào\nWaveform 4s @ 16 kHz\n(đã tiền xử lý)",
        "#455A64",
        fs=9.2,
    )
    yc_in = y_row - (h_in - h) / 2 + h_in / 2

    gap = 0.2
    x_bb = x_in + w_in + gap
    w_bb = 1.75
    box(
        ax,
        (x_bb, y_row),
        w_bb,
        h,
        "Backbone SSL\nWav2Vec2 / WavLM\nEncoder",
        "#1565C0",
        fs=8.6,
    )

    x_hd = x_bb + w_bb + gap
    w_hd = 1.55
    box(
        ax,
        (x_hd, y_row),
        w_hd,
        h,
        "last_hidden_state\n[B, T, H]",
        "#0277BD",
        fs=9.0,
    )

    arrow(ax, x_in + w_in + 0.02, yc_in, x_bb - 0.02, yc)
    arrow(ax, x_bb + w_bb + 0.02, yc, x_hd - 0.02, yc)

    cx_h = x_hd + w_hd / 2
    yb_hidden = y_row

    pool_w = 1.55
    pool_gap = 0.22
    pool_total = 2 * pool_w + pool_gap
    pool_x0 = cx_h - pool_total / 2
    mean_x = pool_x0
    std_x = pool_x0 + pool_w + pool_gap
    y_mean = 3.05
    y_std = 3.05
    h_pool = 0.82
    box(
        ax,
        (mean_x, y_mean),
        pool_w,
        h_pool,
        "Mean pool\n(dim = time)\n[B, H]",
        "#00838F",
        fs=7.9,
    )
    box(
        ax,
        (std_x, y_std),
        pool_w,
        h_pool,
        "Std pool\n(dim = time)\n[B, H]",
        "#00695C",
        fs=7.9,
    )

    w_cat = 1.75
    cat_x = pool_x0 + (2 * pool_w + pool_gap - w_cat) / 2
    y_cat = 1.72
    h_cat = 0.78
    box(
        ax,
        (cat_x, y_cat),
        w_cat,
        h_cat,
        "Concatenate\n[B, 2H] = 1536",
        "#2E7D32",
        fs=8.4,
    )

    dash_x = min(mean_x, cat_x) - 0.2
    dash_right = max(std_x + pool_w, cat_x + w_cat) + 0.2
    dash_w = dash_right - dash_x
    dash_bottom = y_cat - 0.12
    dash_top = y_mean + h_pool + 0.14
    dash_h = dash_top - dash_bottom
    dash_y = dash_bottom
    ax.add_patch(
        Rectangle(
            (dash_x, dash_y),
            dash_w,
            dash_h,
            fill=False,
            linestyle="--",
            linewidth=1.5,
            edgecolor="#546E7A",
        )
    )
    ax.text(
        dash_x + dash_w / 2,
        dash_top + 0.14,
        "Pooling (Mean + Std)",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
        color="#263238",
    )

    arrow(ax, cx_h, yb_hidden, mean_x + pool_w / 2, y_mean + h_pool)
    arrow(ax, cx_h, yb_hidden, std_x + pool_w / 2, y_mean + h_pool)

    mc = mean_x + pool_w / 2
    sc = std_x + pool_w / 2
    arrow(ax, mc, y_mean, mc, y_cat + h_cat)
    arrow(ax, sc, y_mean, sc, y_cat + h_cat)

    clf_x = dash_x + dash_w + 0.28
    clf_w = 2.95
    clf_h = 1.38
    clf_y = y_row + (h - clf_h) / 2
    box(
        ax,
        (clf_x, clf_y),
        clf_w,
        clf_h,
        "Classifier\n"
        "Linear(1536 → 256)\n"
        "ReLU + Dropout(0.3)\n"
        "Linear(256 → 2)\n"
        "→ logits",
        "#F57C00",
        fs=7.6,
    )

    cat_mid_y = y_cat + h_cat * 0.52
    elbow_x = clf_x - 0.42
    ax.add_patch(
        FancyArrowPatch(
            (cat_x + w_cat + 0.04, cat_mid_y),
            (elbow_x - 0.02, cat_mid_y),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.9,
            color="#37474F",
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (elbow_x, cat_mid_y),
            (elbow_x, clf_y + clf_h * 0.42),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.9,
            color="#37474F",
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (elbow_x, clf_y + clf_h * 0.42),
            (clf_x - 0.02, clf_y + clf_h * 0.42),
            arrowstyle="-|>",
            mutation_scale=12,
            lw=1.9,
            color="#37474F",
        )
    )

    sm_x = clf_x + clf_w + 0.12
    sm_w = 1.42
    box(ax, (sm_x, y_row), sm_w, h, "Softmax\nReal / Fake", "#6A1B9A", fs=8.8)
    arrow(ax, clf_x + clf_w + 0.06, yc, sm_x - 0.02, yc)

    out_x = sm_x + sm_w + 0.1
    out_w = 1.75
    box(ax, (out_x, y_row), out_w, h, "Dự đoán\n+ confidence", "#37474F", fs=8.6)
    arrow(ax, sm_x + sm_w + 0.08, yc, out_x, yc)

    fig.suptitle(
        "Hình 4.3 – Kiến trúc tổng thể: Backbone → Mean+Std → Classifier",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(
        OUT_PATH,
        dpi=200,
        bbox_inches="tight",
        facecolor="#FAFAFA",
        pad_inches=0.35,
    )
    print(f"Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
