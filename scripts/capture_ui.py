"""
Capture Hình 2.5: ảnh chụp giao diện trang chủ ứng dụng Fake Audio Detector.

Quy trình:
  1. Render templates/index.html bằng Jinja2 (thay url_for bằng đường dẫn local).
  2. Lưu vào thư mục tmp, copy kèm static/styles.css.
  3. Chrome headless mở file local và screenshot.

Cách dùng:
    .venv/bin/python scripts/capture_ui.py
hoặc thêm kết quả (Real/Fake) để chụp dạng đã predict:
    .venv/bin/python scripts/capture_ui.py --result "Prediction: real (confidence: 0.9912)"
"""
import argparse
import os
import shutil
import subprocess
import tempfile

from jinja2 import Environment, FileSystemLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", default=None, help="Nếu set thì render kèm khối kết quả.")
    parser.add_argument("--out", default="docs/images/hinh_2_5a_giao_dien.png")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=860)
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    templates_dir = os.path.join(project_root, "templates")
    static_dir = os.path.join(project_root, "static")

    env = Environment(loader=FileSystemLoader(templates_dir))
    env.globals["url_for"] = lambda endpoint, **kwargs: f"static/{kwargs['filename']}"
    template = env.get_template("index.html")
    rendered_html = template.render(result=args.result)

    with tempfile.TemporaryDirectory() as tmp:
        index_path = os.path.join(tmp, "index.html")
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(rendered_html)
        shutil.copytree(static_dir, os.path.join(tmp, "static"))

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        cmd = [
            "google-chrome",
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-sandbox",
            f"--window-size={args.width},{args.height}",
            f"--screenshot={os.path.abspath(args.out)}",
            f"file://{index_path}",
        ]
        print("Running:", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            raise RuntimeError("Chrome headless thất bại")

        print(f"Đã lưu screenshot: {args.out}")


if __name__ == "__main__":
    main()
