"""
Vẽ Hình 2.3: Minh họa pipeline Waveform -> Mel-Spectrogram -> Embedding (WavLM).

Cách dùng:
    .venv/bin/python scripts/plot_pipeline.py
hoặc
    .venv/bin/python scripts/plot_pipeline.py --audio uploads/real.wav --out docs/images/hinh_2_3_pipeline.png
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torchaudio.transforms as T
from matplotlib.patches import FancyArrowPatch
from transformers import AutoModel, Wav2Vec2FeatureExtractor

TARGET_SR = 16000
CLIP_SECONDS = 4
BACKBONE = os.getenv("BACKBONE_NAME", "microsoft/wavlm-base")


def load_and_preprocess(path: str):
    wav, sr = sf.read(path, always_2d=True)
    if wav.shape[1] > 1:
        wav = wav.mean(axis=1)
    else:
        wav = wav[:, 0]
    wav = wav.astype(np.float32)

    if sr != TARGET_SR:
        wav_t = torch.tensor(wav).unsqueeze(0)
        wav_t = torchaudio_resample(wav_t, sr, TARGET_SR)
        wav = wav_t.squeeze(0).numpy()
        sr = TARGET_SR

    wav = wav / (np.max(np.abs(wav)) + 1e-9)
    target_len = TARGET_SR * CLIP_SECONDS
    if len(wav) >= target_len:
        wav = wav[:target_len]
    else:
        wav = np.pad(wav, (0, target_len - len(wav)))
    return wav, sr


def torchaudio_resample(wav: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    import torchaudio.functional as F

    return F.resample(wav, sr_in, sr_out)


def compute_mel(wav: np.ndarray, sr: int) -> np.ndarray:
    mel = T.MelSpectrogram(
        sample_rate=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=80,
        f_min=20,
        f_max=sr // 2,
    )
    db = T.AmplitudeToDB(top_db=80)
    wav_t = torch.tensor(wav).unsqueeze(0)
    mel_spec = db(mel(wav_t))
    return mel_spec.squeeze(0).numpy()


@torch.no_grad()
def compute_embedding(wav: np.ndarray, sr: int) -> np.ndarray:
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(BACKBONE)
    model = AutoModel.from_pretrained(BACKBONE).eval()
    inputs = feature_extractor(wav, sampling_rate=sr, return_tensors="pt")
    out = model(**inputs)
    hs = out.last_hidden_state.squeeze(0).numpy()  # [T, H]
    return hs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default="uploads/real.wav")
    parser.add_argument("--out", default="docs/images/hinh_2_3_pipeline.png")
    args = parser.parse_args()

    print(f"[1/3] Đang load và preprocess audio: {args.audio}")
    wav, sr = load_and_preprocess(args.audio)

    print("[2/3] Đang tính Mel-Spectrogram...")
    mel_db = compute_mel(wav, sr)

    print(f"[3/3] Đang trích embedding qua {BACKBONE}...")
    emb = compute_embedding(wav, sr)

    fig = plt.figure(figsize=(15, 4.6))
    gs = fig.add_gridspec(1, 7, width_ratios=[5, 0.6, 5, 0.6, 5, 0.25, 0.25])

    ax1 = fig.add_subplot(gs[0, 0])
    t = np.linspace(0, len(wav) / sr, len(wav))
    ax1.plot(t, wav, color="#1976D2", linewidth=0.5)
    ax1.set_title("(a) Waveform thô", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Thời gian (s)")
    ax1.set_ylabel("Biên độ")
    ax1.set_ylim(-1.05, 1.05)
    ax1.grid(True, alpha=0.3)

    ax_arrow1 = fig.add_subplot(gs[0, 1])
    ax_arrow1.axis("off")
    ax_arrow1.annotate(
        "STFT\n+ Mel",
        xy=(1, 0.5),
        xytext=(0, 0.5),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=2, color="#444"),
    )

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0, len(wav) / sr, 0, mel_db.shape[0]],
    )
    ax2.set_title("(b) Mel-Spectrogram", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Thời gian (s)")
    ax2.set_ylabel("Mel bins")
    fig.colorbar(im2, ax=ax2, fraction=0.04, pad=0.02, label="dB")

    ax_arrow2 = fig.add_subplot(gs[0, 3])
    ax_arrow2.axis("off")
    ax_arrow2.annotate(
        "WavLM /\nWav2Vec2",
        xy=(1, 0.5),
        xytext=(0, 0.5),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=2, color="#444"),
    )

    ax3 = fig.add_subplot(gs[0, 4])
    im3 = ax3.imshow(
        emb.T,
        origin="lower",
        aspect="auto",
        cmap="viridis",
    )
    ax3.set_title(
        f"(c) Embedding hidden states\n(T={emb.shape[0]}, H={emb.shape[1]})",
        fontsize=12,
        fontweight="bold",
    )
    ax3.set_xlabel("Time step")
    ax3.set_ylabel("Hidden dim")
    fig.colorbar(im3, ax=ax3, fraction=0.04, pad=0.02, label="Giá trị")

    fig.suptitle(
        "Hình 2.3 – Pipeline: Waveform → Mel-Spectrogram → Embedding",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print(f"Đã lưu ảnh: {args.out}")


if __name__ == "__main__":
    main()
