from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .postprocess import extract_context_crop, warp_plate_from_corners


DEFAULT_RECTIFIER_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "plate_rectifier.pt"
RECT_IMG_HEIGHT = 96
RECT_IMG_WIDTH = 192


class _SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class _DownResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = _SEBlock(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x), inplace=True)


class PlateCornerNet(nn.Module):
    """Lightweight CoordConv SE-ResNet for regressing 4 normalized plate corners.

    Input:  (B, 3, 96, 192) RGB normalized to [-1, 1]
    Output: (B, 8) normalized coordinates in [0, 1] ordered as
            [tl_x, tl_y, tr_x, tr_y, br_x, br_y, bl_x, bl_y].
    """

    def __init__(self, img_h: int = RECT_IMG_HEIGHT, img_w: int = RECT_IMG_WIDTH) -> None:
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w

        # Fixed CoordConv channels registered as buffer (exported cleanly as ONNX constant)
        ys = torch.linspace(-1.0, 1.0, img_h).view(1, 1, img_h, 1).expand(1, 1, img_h, img_w)
        xs = torch.linspace(-1.0, 1.0, img_w).view(1, 1, 1, img_w).expand(1, 1, img_h, img_w)
        self.register_buffer("coord_grid", torch.cat([xs, ys], dim=1), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1, bias=False),  # -> (32, 48, 96)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            _DownResBlock(32, 64, stride=2),   # -> (64, 24, 48)
            _DownResBlock(64, 64, stride=1),
        )
        self.stage2 = nn.Sequential(
            _DownResBlock(64, 128, stride=2),  # -> (128, 12, 24)
            _DownResBlock(128, 128, stride=1),
        )
        self.stage3 = nn.Sequential(
            _DownResBlock(128, 192, stride=2),  # -> (192, 6, 12)
            _DownResBlock(192, 192, stride=1),
        )
        self.stage4 = nn.Sequential(
            _DownResBlock(192, 256, stride=2),  # -> (256, 3, 6)
        )

        # Preserve spatial layout via a 3x6 -> 1x1 conv rather than destructive global avg pool
        self.spatial_head = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=(3, 6), stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 8),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        coords = self.coord_grid.expand(b, -1, -1, -1)
        x = torch.cat([x, coords], dim=1)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.spatial_head(x)


def preprocess_rect_bgr(
    bgr: np.ndarray,
    img_w: int = RECT_IMG_WIDTH,
    img_h: int = RECT_IMG_HEIGHT,
) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1))


class LicensePlateRectifier:
    """High-level PyTorch inference wrapper for 4-corner perspective rectification."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_RECTIFIER_WEIGHTS,
        device: str | None = None,
    ) -> None:
        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Rectifier weights not found at: {weights_path}\n"
                "Run `python train_rectifier.py` to train the corner rectifier."
            )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.img_h: int = int(ckpt.get("img_h", RECT_IMG_HEIGHT))
        self.img_w: int = int(ckpt.get("img_w", RECT_IMG_WIDTH))

        self.model = PlateCornerNet(img_h=self.img_h, img_w=self.img_w).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.inference_mode()
    def predict_corners_batch(self, context_crops_bgr: Sequence[np.ndarray]) -> np.ndarray:
        """Predict normalized 4-corner coordinates of shape (B, 4, 2) in [0, 1]."""
        if not context_crops_bgr:
            return np.zeros((0, 4, 2), dtype=np.float32)
        tensors = [preprocess_rect_bgr(c, self.img_w, self.img_h) for c in context_crops_bgr]
        batch = torch.stack(tensors, dim=0).to(self.device)
        preds = self.model(batch).cpu().numpy()  # (B, 8)
        return preds.reshape(-1, 4, 2)

    def rectify_from_image(
        self,
        image_bgr: np.ndarray,
        bboxes: Sequence[tuple[int, int, int, int]],
        fallback_crops: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Rectify all detected plates in an image; gracefully falls back on double-layer or invalid quads."""
        if not bboxes:
            return []

        valid_indices: list[int] = []
        context_crops: list[np.ndarray] = []
        outputs: list[np.ndarray] = list(fallback_crops)

        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = bbox
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            # Allow strongly tilted single-layer plates (AABB aspect ratio down to 0.60);
            # double-layer plates are still safely filtered by warp_plate_from_corners (quad AR < 1.4)
            if (bw / bh) < 0.60:
                continue
            ctx_crop, _ = extract_context_crop(image_bgr, bbox)
            if ctx_crop.shape[0] < 10 or ctx_crop.shape[1] < 20:
                continue
            valid_indices.append(i)
            context_crops.append(ctx_crop)

        if not context_crops:
            return outputs

        corners_batch = self.predict_corners_batch(context_crops)
        for idx, ctx_crop, corners_norm in zip(valid_indices, context_crops, corners_batch):
            warped = warp_plate_from_corners(ctx_crop, corners_norm)
            if warped is not None:
                outputs[idx] = warped

        return outputs
