import os
import torch
import torch.nn as nn
import torchaudio
from transformers import AutoModel, Wav2Vec2FeatureExtractor


# ==============================
# 1) CẤU HÌNH
# ==============================

# Đường dẫn checkpoint .pt do bạn train trên Kaggle.
# Có thể đổi qua biến môi trường:
#   export CHECKPOINT_PATH=/duong/dan/toi/deepfake_wavlm.pt
CHECKPOINT_PATH = os.getenv(
    "CHECKPOINT_PATH",
    os.path.join(os.path.dirname(__file__), "models", "deepfake_wavlm.pt"),
)

# Backbone mặc định nếu checkpoint không lưu kèm tên backbone.
# Đặt đúng theo lúc train: "microsoft/wavlm-base" hoặc "facebook/wav2vec2-base".
DEFAULT_BACKBONE = os.getenv("BACKBONE_NAME", "microsoft/wavlm-base")

TARGET_SR = 16000
CLIP_SECONDS = 4
DEFAULT_ID2LABEL = {0: "real", 1: "fake"}

device = "cuda" if torch.cuda.is_available() else "cpu"


# ==============================
# 2) ĐỊNH NGHĨA KIẾN TRÚC ĐÚNG NHƯ LÚC TRAIN
# ==============================
class DeepfakeClassifier(nn.Module):
    """
    Kiến trúc tương ứng với báo cáo đồ án:
      backbone -> mean+std pooling -> Linear(2H, 256) + ReLU + Dropout(0.3) -> Linear(256, 2)
    """

    def __init__(self, backbone_name: str, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        hidden = self.backbone.config.hidden_size  # 768 cho *-base
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_values, attention_mask=None):
        out = self.backbone(
            input_values=input_values,
            attention_mask=attention_mask,
        )
        hs = out.last_hidden_state                  # [B, T, H]
        mean = hs.mean(dim=1)                       # [B, H]
        std = hs.std(dim=1)                         # [B, H]
        emb = torch.cat([mean, std], dim=1)         # [B, 2H]
        return self.classifier(emb)                 # [B, num_classes]


# ==============================
# 3) NẠP CHECKPOINT
# ==============================
def _load_checkpoint():
    """
    Hỗ trợ 2 định dạng checkpoint:
    A) dict có metadata (khuyên dùng):
        {
            "state_dict": <model.state_dict()>,
            "backbone_name": "microsoft/wavlm-base",
            "id2label": {0: "real", 1: "fake"},
        }
    B) state_dict thuần (chỉ chứa tensor). Khi đó dùng DEFAULT_BACKBONE.
    """
    if not os.path.isfile(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint tại: {CHECKPOINT_PATH}\n"
            f"Hãy copy file .pt từ Kaggle vào, hoặc set biến môi trường CHECKPOINT_PATH."
        )

    blob = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)

    if isinstance(blob, dict) and "state_dict" in blob:
        state_dict = blob["state_dict"]
        backbone_name = blob.get("backbone_name", DEFAULT_BACKBONE)
        id2label = blob.get("id2label", DEFAULT_ID2LABEL)
    else:
        state_dict = blob
        backbone_name = DEFAULT_BACKBONE
        id2label = DEFAULT_ID2LABEL

    model = DeepfakeClassifier(backbone_name=backbone_name)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"[infer] Missing keys: {missing}")
    if unexpected:
        print(f"[infer] Unexpected keys: {unexpected}")

    model.to(device).eval()

    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(backbone_name)
    return model, feature_extractor, id2label, backbone_name


model, feature_extractor, id2label, backbone_name = _load_checkpoint()
print(f"[infer] Loaded checkpoint: {CHECKPOINT_PATH}")
print(f"[infer] Backbone: {backbone_name} | Device: {device} | Labels: {id2label}")


# ==============================
# 4) PREPROCESS AUDIO
# ==============================
def preprocess(path: str) -> torch.Tensor:
    wav, sr = torchaudio.load(path)

    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)

    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)

    wav = wav.squeeze(0)
    wav = wav / (wav.abs().max() + 1e-9)

    target_len = TARGET_SR * CLIP_SECONDS
    if wav.numel() >= target_len:
        wav = wav[:target_len]
    else:
        wav = torch.nn.functional.pad(wav, (0, target_len - wav.numel()))

    return wav


# ==============================
# 5) INFERENCE
# ==============================
@torch.no_grad()
def infer(path: str) -> dict:
    wav = preprocess(path)

    inputs = feature_extractor(
        wav.cpu().numpy(),
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    logits = model(**inputs)
    probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()
    pred_idx = int(torch.argmax(probs).item())

    return {
        "mode": "classification",
        "label": str(id2label.get(pred_idx, f"class_{pred_idx}")),
        "score": float(probs[pred_idx].item()),
        "probs": {str(id2label.get(i, f"class_{i}")): float(p) for i, p in enumerate(probs.tolist())},
    }
