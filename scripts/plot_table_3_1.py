"""
Vẽ Bảng 3.1 (dạng ảnh) – Tổng hợp các yêu cầu chức năng (FR)
và yêu cầu phi chức năng (NFR) của hệ thống.

Cách dùng:
    .venv/bin/python scripts/plot_table_3_1.py
"""
import os

import matplotlib.pyplot as plt

OUT_PATH = "docs/images/bang_3_1_yeu_cau_he_thong.png"

HEADERS = ["Mã yêu cầu", "Mô tả", "Mức ưu tiên"]

ROWS = [
    ("__section__", "YÊU CẦU CHỨC NĂNG (Functional Requirements)", None),
    ("FR1", "Tải lên file audio định dạng .wav hoặc .mp3 từ máy người dùng.", "Cao"),
    ("FR2", "Kiểm tra hợp lệ file (định dạng, dung lượng) trước khi xử lý.", "Cao"),
    ("FR3", "Tiền xử lý audio: resample 16 kHz, mono, normalize, pad/cắt 4 giây.", "Cao"),
    ("FR4", "Phân loại Real / Fake bằng mô hình WavLM hoặc Wav2Vec2.", "Cao"),
    ("FR5", "Hiển thị nhãn dự đoán và độ tin cậy (confidence) trên giao diện.", "Cao"),
    ("FR6", "Cho phép lựa chọn mô hình AI (WavLM / Wav2Vec2) – mở rộng.", "Trung bình"),
    ("FR7", "Lưu lịch sử các lần suy luận (filename, label, confidence) – mở rộng.", "Thấp"),
    ("__section__", "YÊU CẦU PHI CHỨC NĂNG (Non-Functional Requirements)", None),
    ("NFR1", "Thời gian xử lý ≤ 5 giây trên CPU, ≤ 1 giây trên GPU.", "Cao"),
    ("NFR2", "Mô hình đạt Accuracy ≥ 95% và F1-score ≥ 95% trên tập test.", "Cao"),
    ("NFR3", "Giao diện đơn giản, tối đa 2 thao tác để hoàn tất phân loại.", "Cao"),
    ("NFR4", "Hệ thống ổn định, có cơ chế xử lý ngoại lệ khi file lỗi.", "Cao"),
    ("NFR5", "Dễ mở rộng: thay mô hình qua biến môi trường CHECKPOINT_PATH.", "Trung bình"),
    ("NFR6", "Tương thích Windows/Linux/macOS và các trình duyệt phổ biến.", "Trung bình"),
]


def priority_color(text):
    if text is None:
        return "#FFFFFF"
    if text == "Cao":
        return "#FFEBEE"
    if text == "Trung bình":
        return "#FFF8E1"
    if text == "Thấp":
        return "#E8F5E9"
    return "#FFFFFF"


def priority_text_color(text):
    if text == "Cao":
        return "#B71C1C"
    if text == "Trung bình":
        return "#E65100"
    if text == "Thấp":
        return "#1B5E20"
    return "#222222"


def main():
    col_widths = [0.13, 0.70, 0.17]

    n_rows = len(ROWS)
    row_height_unit = 0.55
    fig_h = 1.2 + n_rows * row_height_unit
    fig, ax = plt.subplots(figsize=(13.5, fig_h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()

    header_h = 0.075
    body_h = (1 - header_h) / n_rows

    col_x = [0.0]
    for w in col_widths:
        col_x.append(col_x[-1] + w)

    for c_idx, header in enumerate(HEADERS):
        x = col_x[c_idx]
        w = col_widths[c_idx]
        ax.add_patch(
            plt.Rectangle(
                (x, 1 - header_h), w, header_h,
                facecolor="#1565C0", edgecolor="white", linewidth=1.5,
            )
        )
        ax.text(
            x + w / 2, 1 - header_h / 2, header,
            ha="center", va="center",
            color="white", fontsize=11.5, fontweight="bold",
        )

    for r_idx, (code, desc, prio) in enumerate(ROWS):
        y = 1 - header_h - (r_idx + 1) * body_h

        if code == "__section__":
            ax.add_patch(
                plt.Rectangle(
                    (0, y), 1, body_h,
                    facecolor="#0D47A1", edgecolor="white", linewidth=1,
                )
            )
            ax.text(
                0.5, y + body_h / 2, desc,
                ha="center", va="center",
                color="white", fontsize=11.5, fontweight="bold",
            )
            continue

        row_color = "#F5F9FF" if r_idx % 2 == 0 else "#FFFFFF"

        x = col_x[0]; w = col_widths[0]
        ax.add_patch(plt.Rectangle((x, y), w, body_h,
                                    facecolor=row_color, edgecolor="#BBBBBB", linewidth=1))
        ax.text(x + w / 2, y + body_h / 2, code,
                ha="center", va="center", color="#0D47A1",
                fontsize=11, fontweight="bold")

        x = col_x[1]; w = col_widths[1]
        ax.add_patch(plt.Rectangle((x, y), w, body_h,
                                    facecolor=row_color, edgecolor="#BBBBBB", linewidth=1))
        ax.text(x + 0.012, y + body_h / 2, desc,
                ha="left", va="center", color="#222222",
                fontsize=10.5)

        x = col_x[2]; w = col_widths[2]
        ax.add_patch(plt.Rectangle((x, y), w, body_h,
                                    facecolor=priority_color(prio), edgecolor="#BBBBBB", linewidth=1))
        ax.text(x + w / 2, y + body_h / 2, prio,
                ha="center", va="center", color=priority_text_color(prio),
                fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "Bảng 3.1 – Tổng hợp các yêu cầu chức năng (FR) và phi chức năng (NFR) của hệ thống",
        fontsize=13.5, fontweight="bold", y=0.995,
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight",
                facecolor="white", pad_inches=0.2)
    print(f"Đã lưu ảnh: {OUT_PATH}")


if __name__ == "__main__":
    main()
