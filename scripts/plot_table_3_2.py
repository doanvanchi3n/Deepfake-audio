"""
Vẽ Bảng 3.2 (dạng ảnh) – Tóm tắt các use case còn lại (UC4–UC6).

Cách dùng:
    .venv/bin/python scripts/plot_table_3_2.py
"""
import os

import matplotlib.pyplot as plt

OUT_PATH = "docs/images/bang_3_2_tom_tat_use_case.png"

HEADERS = ["Mã", "Tên use case", "Tác nhân", "Mục tiêu", "Luồng chính (tóm tắt)"]

ROWS = [
    [
        "UC4",
        "Xem lịch sử\nsuy luận",
        "User\n(mở rộng)",
        "Xem lại các file audio đã\nphân loại trước đây cùng\nkết quả tương ứng.",
        "1. Truy cập trang /history.\n2. Hệ thống hiển thị danh\n    sách lịch sử inference.\n3. Người dùng lọc theo\n    nhãn / thời gian (tùy chọn).",
    ],
    [
        "UC5",
        "Quản lý\nmô hình AI",
        "Admin",
        "Thêm, thay thế hoặc xóa\ncác checkpoint mô hình AI\nđang được sử dụng.",
        "1. Admin upload file .pt mới.\n2. Hệ thống kiểm tra hợp lệ.\n3. Lưu vào models/ và cập\n    nhật CHECKPOINT_PATH.\n4. Restart Flask app.",
    ],
    [
        "UC6",
        "Theo dõi\nlog hệ thống",
        "Admin",
        "Quan sát log inference,\nlỗi runtime và hiệu năng\ncủa hệ thống.",
        "1. Admin truy cập trang\n    /admin/logs.\n2. Hệ thống hiển thị log\n    dạng bảng / streaming.\n3. Admin lọc theo cấp độ\n    (INFO / WARN / ERROR).",
    ],
]


def main():
    col_widths = [0.07, 0.16, 0.12, 0.27, 0.38]
    n_rows = len(ROWS)
    row_height_unit = 1.05
    fig_h = 1.2 + n_rows * row_height_unit

    fig, ax = plt.subplots(figsize=(14, fig_h))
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
                (x, 1 - header_h), w, header_h,
                facecolor="#1565C0", edgecolor="white", linewidth=1.5,
            )
        )
        ax.text(
            x + w / 2, 1 - header_h / 2, header,
            ha="center", va="center",
            color="white", fontsize=11.5, fontweight="bold",
        )

    for r_idx, row in enumerate(ROWS):
        y = 1 - header_h - (r_idx + 1) * body_h
        row_color = "#F5F9FF" if r_idx % 2 == 0 else "#FFFFFF"
        for c_idx, text in enumerate(row):
            x = col_x[c_idx]
            w = col_widths[c_idx]
            ax.add_patch(
                plt.Rectangle(
                    (x, y), w, body_h,
                    facecolor=row_color, edgecolor="#BBBBBB", linewidth=1,
                )
            )
            if c_idx == 0:
                ax.text(x + w / 2, y + body_h / 2, text,
                        ha="center", va="center",
                        color="#0D47A1", fontsize=11.5, fontweight="bold")
            elif c_idx == 1:
                ax.text(x + w / 2, y + body_h / 2, text,
                        ha="center", va="center",
                        color="#0D47A1", fontsize=11, fontweight="bold")
            elif c_idx == 2:
                ax.text(x + w / 2, y + body_h / 2, text,
                        ha="center", va="center",
                        color="#37474F", fontsize=10.5, fontweight="bold")
            else:
                ax.text(x + 0.012, y + body_h / 2, text,
                        ha="left", va="center",
                        color="#222222", fontsize=10.5)

    fig.suptitle(
        "Bảng 3.2 – Tóm tắt các use case còn lại (UC4, UC5, UC6)",
        fontsize=13.5, fontweight="bold", y=0.995,
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180, bbox_inches="tight",
                facecolor="white", pad_inches=0.2)
    print(f"Đã lưu ảnh: {OUT_PATH}")


if __name__ == "__main__":
    main()
