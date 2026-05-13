"""
Vẽ Bảng 2.2 (dạng ảnh) – So sánh Wav2Vec2 và WavLM theo các tiêu chí:
phương pháp huấn luyện, dữ liệu pre-training, số tham số,
khả năng chống nhiễu, hiệu năng trên SUPERB benchmark.

Cách dùng:
    .venv/bin/python scripts/plot_table_2_2.py
"""
import os

import matplotlib.pyplot as plt

OUT_PATH = "docs/images/bang_2_2_so_sanh_wav2vec2_wavlm.png"

HEADERS = [
    "Tiêu chí",
    "Wav2Vec2\n(Facebook AI, 2020)",
    "WavLM\n(Microsoft, 2021)",
]

ROWS = [
    [
        "Phương pháp\nhuấn luyện",
        "Contrastive learning với\nmasking; mô hình dự đoán\nquantized target tại vị trí\nbị che.",
        "Masked Speech Prediction +\nSpeech Denoising; thêm cơ chế\nutterance mixing để học biểu\ndiễn robust với nhiễu.",
    ],
    [
        "Dữ liệu\npre-training",
        "LibriSpeech 960h (base);\nLibri-Light 60.000h (large).\nÂm thanh sạch, đọc sách.",
        "LibriLight 60.000h (base+);\nMix94k 94.000h (large) gồm\nLibri-Light + GigaSpeech +\nVoxPopuli — đa dạng hơn.",
    ],
    [
        "Số tham số",
        "~95 triệu (base);\n~317 triệu (large).",
        "~94.7 triệu (base);\n~316 triệu (large).",
    ],
    [
        "Khả năng\nchống nhiễu",
        "Hạn chế; chỉ học trên audio\nsạch nên giảm hiệu năng khi\ngặp nhiễu nền hoặc nhiều\nngười nói.",
        "Tốt; cơ chế denoising +\nutterance mixing giúp mô hình\nhoạt động ổn định trong môi\ntrường thực tế.",
    ],
    [
        "Hiệu năng\ntrên SUPERB",
        "Khá; mạnh ở ASR nhưng kém\nhơn ở các task không phải\nâm vị (SID, ER, anti-spoofing).",
        "State-of-the-art trên 12/13\ntask của SUPERB tại thời điểm\nra mắt; tốt cho nhiều task\nspeech-related.",
    ],
    [
        "Phù hợp với\nbài toán fake-audio",
        "Tốt – đạt > 97% accuracy\ntrong thực nghiệm đồ án.",
        "Vượt trội – đạt > 99%\naccuracy và F1 trong thực\nnghiệm đồ án.",
    ],
]


def main():
    n_rows = len(ROWS)
    col_widths = [0.18, 0.41, 0.41]

    row_height_unit = 1.1
    fig_h = 1.2 + n_rows * row_height_unit
    fig, ax = plt.subplots(figsize=(13.5, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    header_h = 0.13
    body_h = (1 - header_h) / n_rows

    col_x = [0.0]
    for w in col_widths:
        col_x.append(col_x[-1] + w)

    for c_idx, header in enumerate(HEADERS):
        x = col_x[c_idx]
        w = col_widths[c_idx]
        ax.add_patch(
            plt.Rectangle(
                (x, 1 - header_h),
                w,
                header_h,
                facecolor="#1565C0",
                edgecolor="white",
                linewidth=1.5,
            )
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
                plt.Rectangle(
                    (x, y),
                    w,
                    body_h,
                    facecolor=row_color,
                    edgecolor="#BBBBBB",
                    linewidth=1,
                )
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
        "Bảng 2.2 – So sánh hai mô hình Self-Supervised Learning: Wav2Vec2 và WavLM",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight", facecolor="white", pad_inches=0.2)
    print(f"Đã lưu ảnh: {OUT_PATH}")


if __name__ == "__main__":
    main()
