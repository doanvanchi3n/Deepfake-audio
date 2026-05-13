"""
Vẽ Hình 3.8: Sơ đồ flow 3 bước người dùng – 3 mockup screen liên tiếp:
    Bước 1: Trang chủ (chưa upload)
    Bước 2: Đang xử lý (Analyzing...)
    Bước 3: Trang kết quả (Prediction: real / fake)

Quy trình:
    1) Render 3 phiên bản HTML với trạng thái khác nhau.
    2) Dùng Chrome headless screenshot từng phiên bản.
    3) Ghép 3 ảnh lại theo chiều ngang, có mũi tên + số bước.

Cách dùng:
    .venv/bin/python scripts/plot_user_flow.py
"""
import os
import shutil
import subprocess
import tempfile

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from jinja2 import Environment, FileSystemLoader
from matplotlib.patches import FancyArrowPatch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATES_DIR = os.path.join(PROJECT_ROOT, "templates")
STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
OUT_PATH = "docs/images/hinh_3_8_user_flow.png"


def render_html(state: str) -> str:
    """
    state: 'idle' | 'processing' | 'result'
    """
    env = Environment(loader=FileSystemLoader(TEMPLATES_DIR))
    env.globals["url_for"] = lambda endpoint, **kwargs: f"static/{kwargs['filename']}"
    template = env.get_template("index.html")

    if state == "idle":
        return template.render(result=None)

    if state == "processing":
        html = template.render(result=None)
        injection = """
        <div class="result" style="background:#FFF3E0;border-left:4px solid #FB8C00;color:#E65100;">
            ⏳ Analyzing audio... please wait
        </div>
        """
        html = html.replace("</form>", "</form>\n" + injection)
        return html

    if state == "result":
        return template.render(result="Prediction: real (confidence: 0.9912)")

    raise ValueError(f"Unknown state: {state}")


def screenshot_html(html: str, out_png: str, width: int = 900, height: int = 720):
    with tempfile.TemporaryDirectory() as tmp:
        index_path = os.path.join(tmp, "index.html")
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(html)
        shutil.copytree(STATIC_DIR, os.path.join(tmp, "static"))
        cmd = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-sandbox",
            f"--window-size={width},{height}",
            f"--screenshot={os.path.abspath(out_png)}",
            f"file://{index_path}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr)
            raise RuntimeError("Chrome headless thất bại")


def main():
    tmp_dir = "/tmp/userflow_screens"
    os.makedirs(tmp_dir, exist_ok=True)

    screens = [
        ("Bước 1: Trang chủ", "idle", os.path.join(tmp_dir, "s1.png")),
        ("Bước 2: Đang xử lý", "processing", os.path.join(tmp_dir, "s2.png")),
        ("Bước 3: Kết quả", "result", os.path.join(tmp_dir, "s3.png")),
    ]
    for title, state, path in screens:
        print(f"Screenshot {state} -> {path}")
        screenshot_html(render_html(state), path)

    fig = plt.figure(figsize=(17, 7.5))
    gs = fig.add_gridspec(
        1, 5,
        width_ratios=[5, 1, 5, 1, 5],
    )

    img_axes = []
    for i in range(3):
        ax = fig.add_subplot(gs[0, i * 2])
        img = mpimg.imread(screens[i][2])
        ax.imshow(img)
        ax.set_title(screens[i][0], fontsize=13, fontweight="bold",
                     color="#0D47A1", pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#90A4AE")
            s.set_linewidth(1.4)
        img_axes.append(ax)

    captions = [
        "Người dùng chọn file\n.wav / .mp3 và bấm Analyze",
        "Hệ thống tiền xử lý audio\nvà chạy mô hình AI",
        "Hiển thị nhãn Real / Fake\nkèm độ tin cậy",
    ]
    for ax, cap in zip(img_axes, captions):
        ax.set_xlabel(cap, fontsize=11, color="#37474F", labelpad=10)

    for i in range(2):
        ax_arr = fig.add_subplot(gs[0, i * 2 + 1])
        ax_arr.set_xlim(0, 1)
        ax_arr.set_ylim(0, 1)
        ax_arr.axis("off")
        arrow = FancyArrowPatch(
            (0.05, 0.5),
            (0.95, 0.5),
            arrowstyle="-|>",
            mutation_scale=28,
            lw=3,
            color="#1976D2",
        )
        ax_arr.add_patch(arrow)
        ax_arr.text(0.5, 0.62, f"{i + 1} → {i + 2}",
                    ha="center", va="bottom",
                    fontsize=13, fontweight="bold", color="#1976D2")

    fig.suptitle(
        "Hình 3.8 – Sơ đồ flow 3 bước sử dụng hệ thống Fake Audio Detector",
        fontsize=15, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=170, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    print(f"Đã lưu ảnh: {OUT_PATH}")


if __name__ == "__main__":
    main()
