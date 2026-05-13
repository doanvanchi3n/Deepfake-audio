"""
Sơ đồ sequence inference: Browser → Flask → infer → model.

Không ghi tiêu đề hình (Hình 4.x) trong ảnh — chú thích đặt trong Markdown.

Cách dùng:
    .venv/bin/python scripts/plot_sequence_inference_ch4.py
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = "docs/images/hinh_4_5_sequence_inference.png"


def head_box(ax, cx, y, w, h, text, fc, fs=8.8):
    x = cx - w / 2
    b = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.35,
        facecolor=fc,
        edgecolor="#263238",
    )
    ax.add_patch(b)
    ax.text(
        cx,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color="white",
        linespacing=1.12,
    )
    return x, y, w, h


def lifeline(ax, cx, y_top, y_bot, color="#90A4AE"):
    ax.plot([cx, cx], [y_top, y_bot], linestyle=(0, (5, 4)), color=color, lw=1.15)


def msg_arrow(ax, x1, x2, y, dashed=False):
    style = (0, (6, 4)) if dashed else "solid"
    ax.add_patch(
        FancyArrowPatch(
            (x1, y),
            (x2, y),
            arrowstyle="-|>",
            mutation_scale=11,
            lw=1.75,
            color="#37474F",
            linestyle=style,
        )
    )


def msg_label(ax, x1, x2, y, text, dy=0.14):
    ax.text((x1 + x2) / 2, y + dy, text, ha="center", va="bottom", fontsize=8.2, color="#263238")


def main():
    fig, ax = plt.subplots(figsize=(11.2, 7.4))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0.35, 8.15)
    ax.axis("off")
    fig.patch.set_facecolor("#FAFAFA")
    ax.set_facecolor("#FAFAFA")

    h_head = 0.62
    y_head = 7.35
    w = 1.35

    centers = [1.15, 3.45, 6.05, 8.55]
    titles = [
        "Browser",
        "Flask\n(app.py)",
        "infer.py",
        "DeepfakeClassifier\n(model)",
    ]
    colors = ["#37474F", "#1565C0", "#00838F", "#6A1B9A"]

    for cx, title, fc in zip(centers, titles, colors):
        head_box(
            ax,
            cx,
            y_head,
            w,
            h_head,
            title,
            fc,
            fs=8.2 if "\n" in title else 9.0,
        )

    y_line_top = y_head - 0.02
    y_line_bot = 0.55
    for cx in centers:
        lifeline(ax, cx, y_line_top, y_line_bot)

    c_b, c_f, c_i, c_m = centers
    edge_l = lambda cx: cx - w / 2 + 0.06
    edge_r = lambda cx: cx + w / 2 - 0.06

    # Request / response steps (time ↓)
    y = 6.85
    msg_arrow(ax, edge_r(c_b), edge_l(c_f), y)
    msg_label(ax, edge_r(c_b), edge_l(c_f), y, "HTTP POST / — upload audio")

    y = 6.05
    msg_arrow(ax, edge_r(c_f), edge_l(c_i), y)
    msg_label(ax, edge_r(c_f), edge_l(c_i), y, "infer(path)")

    y = 5.25
    msg_arrow(ax, edge_r(c_i), edge_l(c_m), y)
    msg_label(
        ax,
        edge_r(c_i),
        edge_l(c_m),
        y,
        "forward(**inputs) → logits",
    )
    ax.text(
        c_i,
        y - 0.38,
        "preprocess + feature_extractor",
        ha="center",
        va="top",
        fontsize=7.4,
        style="italic",
        color="#546E7A",
    )

    y = 4.35
    msg_arrow(ax, edge_l(c_m), edge_r(c_i), y, dashed=True)
    msg_label(ax, edge_l(c_m), edge_r(c_i), y, "logits")

    y = 3.55
    msg_arrow(ax, edge_l(c_i), edge_r(c_f), y, dashed=True)
    msg_label(ax, edge_l(c_i), edge_r(c_f), y, "dict: label, score, probs")

    y = 2.75
    msg_arrow(ax, edge_l(c_f), edge_r(c_b), y, dashed=True)
    msg_label(ax, edge_l(c_f), edge_r(c_b), y, "HTML (render_template + result)")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(
        OUT_PATH,
        dpi=200,
        bbox_inches="tight",
        facecolor="#FAFAFA",
        pad_inches=0.28,
    )
    print(f"Đã lưu: {OUT_PATH}")


if __name__ == "__main__":
    main()
