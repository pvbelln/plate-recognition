from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .postprocess import (
    build_tta_crops,
    ctc_prefix_beam_search,
    needs_tta,
    refine_plate_type,
)


DEFAULT_RECOGNIZER_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "plate_recognizer.pt"

# Exact 74 characters from CBLPRD-330k (index 0 is reserved for CTC blank)
DEFAULT_CHARS = (
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "临云京使冀吉学宁川挂新晋桂沪津浙渝港湘澳琼甘皖粤苏蒙藏豫贵赣辽鄂闽陕青领鲁黑"
)

DEFAULT_PLATE_TYPES = (
    "普通蓝牌",
    "新能源小型车",
    "单层黄牌",
    "新能源大型车",
    "双层黄牌",
    "拖拉机绿牌",
    "黑色车牌",
)

IMG_HEIGHT = 48
IMG_WIDTH = 168


@dataclass
class PlateRecognition:
    """Recognition output for a single cropped license plate."""

    text: str
    confidence: float
    plate_type: str = ""
    type_confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
            "plate_type": self.plate_type,
            "type_confidence": round(float(self.type_confidence), 4),
        }


class _SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, ch: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = False) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = _SEBlock(out_ch) if use_se else nn.Identity()
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x), inplace=True)


class PlateCRNN(nn.Module):
    """Lightweight SE-ResNet-CRNN with CTC head + auxiliary plate-type classification head.

    Input shape:  (B, 3, 48, 168)  [or (B, 3, 48, 128) for legacy v1 checkpoints]
    CTC logits:   (T=W/4, B, num_classes) where index 0 is CTC blank
    Type logits:  (B, num_plate_types)
    """

    def __init__(
        self,
        num_classes: int,
        num_plate_types: int = len(DEFAULT_PLATE_TYPES),
        arch: str = "v2",
    ) -> None:
        super().__init__()
        self.arch = arch
        use_se = arch == "v2"

        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (64, 24, W/2)
        )
        self.stage2 = nn.Sequential(
            _ResBlock(64, 128, use_se=use_se),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (128, 12, W/4)
        )
        if arch == "v2":
            self.stage3 = nn.Sequential(
                _ResBlock(128, 256, use_se=True),
                _ResBlock(256, 256, use_se=True),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> (256, 6, W/4)
            )
            self.stage4 = nn.Sequential(
                _ResBlock(256, 256, use_se=True),
                _ResBlock(256, 256, use_se=True),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> (256, 3, W/4)
            )
        else:
            self.stage3 = nn.Sequential(
                _ResBlock(128, 256, use_se=False),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            )
            self.stage4 = nn.Sequential(
                _ResBlock(256, 256, use_se=False),
                nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            )

        # Preserve vertical order (top/mid/bottom) for double-layer plates
        self.height_collapse = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=(3, 1), stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),  # -> (256, 1, W/4)
        )

        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=256,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.1,
        )
        self.classifier = nn.Linear(512, num_classes)
        self.type_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(256, num_plate_types),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stem(x)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)

        type_logits = self.type_head(feat)

        seq = self.height_collapse(feat).squeeze(2).permute(0, 2, 1)  # (B, T, 256)
        seq, _ = self.rnn(seq)  # (B, T, 512)
        logits = self.classifier(seq).permute(1, 0, 2)  # (T, B, num_classes)
        return logits, type_logits


def ctc_greedy_decode(logits: torch.Tensor, idx_to_char: Sequence[str]) -> list[tuple[str, float]]:
    """Decode CTC logits of shape (T, B, C) into list of (text, mean_char_prob)."""
    probs = F.softmax(logits, dim=-1)
    max_probs, max_indices = probs.max(dim=-1)  # (T, B)
    max_probs = max_probs.detach().cpu().numpy()
    max_indices = max_indices.detach().cpu().numpy()

    batch_size = max_indices.shape[1]
    results: list[tuple[str, float]] = []

    for b in range(batch_size):
        chars: list[str] = []
        char_probs: list[float] = []
        prev_idx = 0
        for t in range(max_indices.shape[0]):
            idx = int(max_indices[t, b])
            if idx != 0 and idx != prev_idx:
                chars.append(idx_to_char[idx])
                char_probs.append(float(max_probs[t, b]))
            prev_idx = idx
        text = "".join(chars)
        conf = float(np.mean(char_probs)) if char_probs else 0.0
        results.append((text, conf))
    return results


def preprocess_plate_bgr(
    bgr: np.ndarray,
    img_w: int = IMG_WIDTH,
    img_h: int = IMG_HEIGHT,
) -> torch.Tensor:
    """Resize and normalize a BGR cropped plate image into a (3, H, W) float32 tensor."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1))


class LicensePlateRecognizer:
    """High-level inference wrapper for trained PlateCRNN checkpoints."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_RECOGNIZER_WEIGHTS,
        device: str | None = None,
        use_beam_search: bool = True,
        use_tta: bool = True,
        use_color_refine: bool = True,
    ) -> None:
        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Recognizer weights not found at: {weights_path}\n"
                "Run `python train_recognizer.py` to train the license plate recognizer."
            )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.chars: str = ckpt["chars"]
        self.idx_to_char: list[str] = [""] + list(self.chars)
        self.plate_types: list[str] = list(ckpt.get("plate_types", DEFAULT_PLATE_TYPES))
        self.img_h: int = int(ckpt.get("img_h", IMG_HEIGHT))
        self.img_w: int = int(ckpt.get("img_w", 128 if "arch" not in ckpt else IMG_WIDTH))
        self.arch: str = str(ckpt.get("arch", "v1"))

        self.use_beam_search = use_beam_search
        self.use_tta = use_tta
        self.use_color_refine = use_color_refine

        self.model = PlateCRNN(
            num_classes=len(self.idx_to_char),
            num_plate_types=len(self.plate_types),
            arch=self.arch,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.inference_mode()
    def _forward_probs(self, crops_bgr: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        tensors = [preprocess_plate_bgr(c, self.img_w, self.img_h) for c in crops_bgr]
        batch = torch.stack(tensors, dim=0).to(self.device)
        logits, type_logits = self.model(batch)
        # (B, T, C) and (B, num_types)
        probs = F.softmax(logits, dim=-1).permute(1, 0, 2).cpu().numpy()
        type_probs = F.softmax(type_logits, dim=-1).cpu().numpy()
        return probs, type_probs

    def _decode_single(
        self,
        crop_bgr: np.ndarray,
        probs: np.ndarray,
        type_probs: np.ndarray,
    ) -> PlateRecognition:
        raw_tid = int(np.argmax(type_probs))
        raw_ptype = self.plate_types[raw_tid] if 0 <= raw_tid < len(self.plate_types) else ""

        if self.use_beam_search:
            text, conf = ctc_prefix_beam_search(probs, self.idx_to_char, plate_type=raw_ptype)
        else:
            max_ids = np.argmax(probs, axis=-1)
            max_ps = probs[np.arange(len(max_ids)), max_ids]
            chars, cprobs = [], []
            prev = 0
            for idx, p in zip(max_ids, max_ps):
                i = int(idx)
                if i != 0 and i != prev:
                    chars.append(self.idx_to_char[i])
                    cprobs.append(float(p))
                prev = i
            text = "".join(chars)
            conf = float(np.mean(cprobs)) if cprobs else 0.0

        if self.use_color_refine:
            ptype, tconf = refine_plate_type(crop_bgr, text, type_probs, self.plate_types)
        else:
            ptype = raw_ptype
            tconf = float(type_probs[raw_tid])

        # Re-decode with refined plate_type if type changed (e.g. black -> blue or NEV)
        if self.use_beam_search and ptype != raw_ptype:
            text, conf = ctc_prefix_beam_search(probs, self.idx_to_char, plate_type=ptype)

        return PlateRecognition(text=text, confidence=conf, plate_type=ptype, type_confidence=tconf)

    @torch.inference_mode()
    def recognize_batch(self, crops_bgr: Sequence[np.ndarray]) -> list[PlateRecognition]:
        if not crops_bgr:
            return []

        probs_batch, type_probs_batch = self._forward_probs(crops_bgr)
        outputs: list[PlateRecognition] = []

        for i, crop in enumerate(crops_bgr):
            rec = self._decode_single(crop, probs_batch[i], type_probs_batch[i])
            if self.use_tta and needs_tta(rec.text, rec.confidence, probs_batch[i]):
                views = build_tta_crops(crop)
                if len(views) > 1:
                    # Run extra views (views[1:]) and blend probabilities with view 0
                    extra_probs, extra_tprobs = self._forward_probs(views[1:])
                    all_probs = np.concatenate([probs_batch[i : i + 1], extra_probs], axis=0)
                    all_tprobs = np.concatenate([type_probs_batch[i : i + 1], extra_tprobs], axis=0)
                    # Weighted average: original view 0.5, extra views share 0.5
                    weights = np.array([0.5] + [0.5 / len(extra_probs)] * len(extra_probs), dtype=np.float32)
                    fused_probs = np.tensordot(weights, all_probs, axes=(0, 0))
                    fused_tprobs = np.tensordot(weights, all_tprobs, axes=(0, 0))
                    rec = self._decode_single(crop, fused_probs, fused_tprobs)
            outputs.append(rec)

        return outputs

    def recognize(self, crop_bgr: np.ndarray) -> PlateRecognition:
        return self.recognize_batch([crop_bgr])[0]
