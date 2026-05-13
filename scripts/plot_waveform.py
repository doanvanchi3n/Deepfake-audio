"""
Script vẽ waveform của audio thật và audio deepfake để minh họa cho báo cáo.

Cách dùng (mặc định đọc uploads/real.wav và uploads/fake.wav):
    .venv/bin/python scripts/plot_waveform.py

Hoặc chỉ định đường dẫn:
    .venv/bin/python scripts/plot_waveform.py --real path/to/real.wav --fake path/to/fake.wav
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def load_audio(path: str):
    wav, sr = sf.read(path, always_2d=True)
    if wav.shape[1] > 1:
        wav = wav.mean(axis=1)
    else:
        wav = wav[:, 0]
    wav = wav.astype(np.float32)
    wav = wav / (np.max(np.abs(wav)) + 1e-9)
    return wav, sr


def plot_waveform(ax, wav, sr, title, color):
    t = np.linspace(0, len(wav) / sr, num=len(wav))
    ax.plot(t, wav, color=color, linewidth=0.6)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Thời gian (giây)")
    ax.set_ylabel("Biên độ")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, alpha=0.3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", default="uploads/real.wav")
    parser.add_argument("--fake", default="uploads/fake.wav")
    parser.add_argument("--out", default="docs/images/hinh_2_2_waveform_real_vs_fake.png")
    args = parser.parse_args()

    real_wav, real_sr = load_audio(args.real)
    fake_wav, fake_sr = load_audio(args.fake)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=False)

    plot_waveform(
        axes[0],
        real_wav,
        real_sr,
        f"Audio THẬT (Real) – sr={real_sr} Hz, dài {len(real_wav) / real_sr:.2f}s",
        color="#1976D2",
    )
    plot_waveform(
        axes[1],
        fake_wav,
        fake_sr,
        f"Audio DEEPFAKE (Fake) – sr={fake_sr} Hz, dài {len(fake_wav) / fake_sr:.2f}s",
        color="#D32F2F",
    )

    fig.suptitle(
        "Hình 2.2 – So sánh waveform giữa audio thật và audio deepfake",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print(f"Đã lưu ảnh: {args.out}")


if __name__ == "__main__":
    main()
