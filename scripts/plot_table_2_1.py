"""
Vẽ Bảng 2.1 (dạng ảnh) – So sánh hai hướng tiếp cận trong bài toán
phát hiện audio deepfake: Hand-crafted features vs Self-Supervised Learning.

Cách dùng:
    .venv/bin/python scripts/plot_table_2_1.py
"""
import os

import matplotlib.pyplot as plt

OUT_PATH = "docs/images/bang_2_1_so_sanh_huong_tiep_can.png"

HEADERS = [
    "Tiêu chí",
    "Hand-crafted Features\n(CQCC / LFCC / MFCC\n+ GMM / SVM / RF)",
    "Self-Supervised Learning\n(Wav2Vec2 / WavLM\nend-to-end)",
]

ROWS = [
    [
        "Độ chính xác",
        "Trung bình – tốt trên dữ liệu\ntương đồng với tập train.",
        "Cao và rất cao; đạt > 99%\ntrên nhiều benchmark\n(ASVspoof, SUPERB).",
    ],
    [
        "Khả năng\nkhái quát",
        "Hạn chế; dễ giảm hiệu năng\nkhi gặp deepfake mới hoặc\nmiền dữ liệu khác.",
        "Tốt; nhờ pre-training trên\nhàng nghìn giờ audio không\nnhãn nên biểu diễn tổng quát.",
    ],
    [
        "Chi phí\nhuấn luyện",
        "Thấp; có thể chạy được\ntrên CPU, dataset nhỏ.",
        "Cao; cần GPU để fine-tune;\nbộ trọng số pretrained lớn\n(95M – 300M tham số).",
    ],
    [
        "Chống lại\ndeepfake mới",
        "Yếu; đặc trưng thủ công khó\nnắm bắt sai khác tinh vi của\nvocoder hiện đại.",
        "Mạnh; biểu diễn cấp cao nên\ndễ thích nghi với deepfake\nchưa từng thấy.",
    ],
    [
        "Tính linh hoạt",
        "Cần thiết kế đặc trưng riêng\ncho từng bài toán.",
        "Một backbone dùng được cho\nnhiều bài toán: ASR, SER,\nanti-spoofing, SID...",
    ],
]


def main():
    n_rows = len(ROWS)
    col_widths = [0.16, 0.42, 0.42]

    row_height_unit = 0.85
    fig_h = 1.2 + n_rows * row_height_unit
    fig, ax = plt.subplots(figsize=(13.5, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    header_h = 0.16
    body_h = (1 - header_h) / n_rows

    col_x = [0.0]
    for w in col_widths:
        col_x.append(col_x[-1] + w)

    for c_idx, header in enumerate(HEADERS):
        x = col_x[c_idx]
        w = col_widths[c_idx]
        ax.add_patch(
            plt.Rectangle((x, 1 - header_h), w, header_h, facecolor="#1565C0", edgecolor="white", linewidth=1.5)
        )
        ax.text(
            x + w / 2,
            1 - header_h / 2,
            header,
            ha="center",
            va="center",
            color="white",
            fontsize=11.5,
            fontweight="bold",
        )

    for r_idx, row in enumerate(ROWS):
        y = 1 - header_h - (r_idx + 1) * body_h
        row_color = "#F5F9FF" if r_idx % 2 == 0 else "#FFFFFF"
        for c_idx, text in enumerate(row):
            x = col_x[c_idx]
            w = col_widths[c_idx]
            ax.add_patch(
                plt.Rectangle((x, y), w, body_h, facecolor=row_color, edgecolor="#BBBBBB", linewidth=1)
            )
            if c_idx == 0:
                ax.text(
                    x + w / 2,
                    y + body_h / 2,
                    text,
                    ha="center",
                    va="center",
                    color="#0D47A1",
                    fontsize=11,
                    fontweight="bold",
                )
            else:
                ax.text(
                    x + 0.012,
                    y + body_h / 2,
                    text,
                    ha="left",
                    va="center",
                    color="#222222",
                    fontsize=10.5,
                )

    fig.suptitle(
        "Bảng 2.1 – So sánh hai hướng tiếp cận trong bài toán phát hiện audio deepfake",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight", facecolor="white", pad_inches=0.2)
    print(f"Đã lưu ảnh: {OUT_PATH}")


if __name__ == "__main__":
    main()
