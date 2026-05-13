"""
Vẽ Hình 2.4: Sơ đồ kiến trúc Transformer Encoder với các thành phần
Multi-Head Self-Attention, Feed-Forward, Add & Layer Norm.

Cách dùng:
    .venv/bin/python scripts/plot_transformer_encoder.py
"""
import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = "docs/images/hinh_2_4_transformer_encoder.png"


def add_block(ax, xy, w, h, text, fc, ec="#222", fontsize=11, fontweight="bold", text_color="white"):
    x, y = xy
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.4,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        color=text_color,
        fontsize=fontsize,
        fontweight=fontweight,
    )
    return (x + w / 2, y, x + w / 2, y + h)


def add_arrow(ax, x1, y1, x2, y2, color="#222", lw=1.6):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=14,
        lw=lw,
        color=color,
    )
    ax.add_patch(arrow)


def add_circle(ax, xy, r=0.07, text="+", fc="white", ec="#222"):
    x, y = xy
    circ = mpatches.Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=1.4)
    ax.add_patch(circ)
    ax.text(x, y, text, ha="center", va="center", fontsize=13, fontweight="bold", color="#222")


def main():
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.set_aspect("equal")
    ax.set_axis_off()

    color_input = "#455A64"
    color_pos = "#7E57C2"
    color_attn = "#1976D2"
    color_norm = "#26A69A"
    color_ffn = "#F57C00"
    color_output = "#388E3C"

    cx = 5.0
    block_w = 4.0
    block_h = 0.8
    add_w = 0.7
    add_h = 0.7

    add_block(ax, (cx - block_w / 2, 0.6), block_w, block_h,
              "Input Embedding\n(Waveform feature / Token)",
              color_input)

    add_circle(ax, (cx, 2.2), r=0.18, text="+")
    add_block(ax, (cx - 3.6, 2.05), 1.6, 0.7,
              "Positional\nEncoding",
              color_pos, fontsize=10)
    add_arrow(ax, cx - 2.0, 2.4, cx - 0.18, 2.25)

    add_arrow(ax, cx, 1.4, cx, 2.05)

    y_norm1 = 3.1
    add_block(ax, (cx - block_w / 2, y_norm1), block_w, block_h,
              "Layer Normalization",
              color_norm)
    add_arrow(ax, cx, 2.4 + 0.18, cx, y_norm1)

    y_attn = 4.4
    add_block(ax, (cx - block_w / 2, y_attn), block_w, 1.2,
              "Multi-Head Self-Attention\n(Q, K, V projections)",
              color_attn)
    add_arrow(ax, cx, y_norm1 + block_h, cx, y_attn)

    y_add1 = 6.2
    add_circle(ax, (cx, y_add1), r=0.22, text="+")
    add_arrow(ax, cx, y_attn + 1.2, cx, y_add1 - 0.22)

    ax.annotate(
        "",
        xy=(cx + 0.22, y_add1),
        xytext=(cx + 2.6, 1.0),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#777",
                        connectionstyle="arc3,rad=-0.45"),
    )
    ax.text(cx + 2.95, 3.5, "Residual\n(Skip)", color="#555",
            fontsize=10, fontweight="bold", ha="left", va="center")

    y_norm2 = 6.85
    add_block(ax, (cx - block_w / 2, y_norm2), block_w, block_h,
              "Layer Normalization",
              color_norm)
    add_arrow(ax, cx, y_add1 + 0.22, cx, y_norm2)

    y_ffn = 8.0
    add_block(ax, (cx - block_w / 2, y_ffn), block_w, 1.4,
              "Feed-Forward Network\nLinear → GELU → Linear",
              color_ffn)
    add_arrow(ax, cx, y_norm2 + block_h, cx, y_ffn)

    y_add2 = 10.0
    add_circle(ax, (cx, y_add2), r=0.22, text="+")
    add_arrow(ax, cx, y_ffn + 1.4, cx, y_add2 - 0.22)

    ax.annotate(
        "",
        xy=(cx + 0.22, y_add2),
        xytext=(cx + 2.6, y_norm2 + 0.4),
        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#777",
                        connectionstyle="arc3,rad=-0.45"),
    )
    ax.text(cx + 2.95, 8.3, "Residual\n(Skip)", color="#555",
            fontsize=10, fontweight="bold", ha="left", va="center")

    y_output = 11.2
    add_block(ax, (cx - block_w / 2, y_output), block_w, block_h,
              "Hidden States Output\n[B, T, H]",
              color_output)
    add_arrow(ax, cx, y_add2 + 0.22, cx, y_output)
    add_arrow(ax, cx, y_output + block_h, cx, y_output + block_h + 0.4)

    rect = FancyBboxPatch(
        (cx - block_w / 2 - 0.4, 2.95),
        block_w + 0.8,
        y_add2 + 0.4 - 2.95,
        boxstyle="round,pad=0.02,rounding_size=0.1",
        linewidth=1.2,
        linestyle="--",
        facecolor="none",
        edgecolor="#777",
    )
    ax.add_patch(rect)
    ax.text(
        cx - block_w / 2 - 0.6,
        y_add2 - 0.2,
        "N×",
        ha="right",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#444",
    )
    ax.text(
        cx - block_w / 2 - 0.6,
        y_add2 - 0.8,
        "(stack N\nencoder\nblocks)",
        ha="right",
        va="center",
        fontsize=9.5,
        color="#666",
    )

    legend_items = [
        ("Input / Output", color_input),
        ("Positional Encoding", color_pos),
        ("Multi-Head Self-Attention", color_attn),
        ("Layer Normalization", color_norm),
        ("Feed-Forward Network", color_ffn),
        ("Hidden States", color_output),
    ]
    patches = [mpatches.Patch(color=c, label=l) for l, c in legend_items]
    ax.legend(
        handles=patches,
        loc="upper left",
        bbox_to_anchor=(-0.05, -0.01),
        ncol=3,
        fontsize=9.5,
        frameon=False,
    )

    fig.suptitle(
        "Hình 2.4 – Kiến trúc Transformer Encoder",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=170, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    print(f"Đã lưu ảnh: {OUT_PATH}")


if __name__ == "__main__":
    main()
