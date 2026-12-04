from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.rectifier import (
    DEFAULT_RECTIFIER_WEIGHTS,
    RECT_IMG_HEIGHT,
    RECT_IMG_WIDTH,
    PlateCornerNet,
)


def parse_ccpd_corners(path: Path) -> np.ndarray | None:
    """Parse 4 corners from CCPD filename in clockwise [TL, TR, BR, BL] order, shape (4, 2)."""
    parts = path.stem.split("-")
    if len(parts) < 5:
        return None
    try:
        raw = [tuple(map(float, s.split("&"))) for s in parts[3].split("_")]
        if len(raw) != 4:
            return None
        # CCPD order: [BR, BL, TL, TR] -> convert to [TL, TR, BR, BL]
        return np.array([raw[2], raw[3], raw[0], raw[1]], dtype=np.float32)
    except Exception:
        return None


class CCPDCornerDataset(Dataset):
    """In-memory JPEG-cached CCPD 4-corner dataset with strong color-agnostic augmentations."""

    def __init__(
        self,
        img_dir: Path,
        augment: bool = True,
        eval_color_shift: bool = False,
        seed: int = 42,
    ) -> None:
        self.augment = augment
        self.eval_color_shift = eval_color_shift
        self.items: list[tuple[bytes, np.ndarray]] = []  # (roi_jpeg_bytes, corners_in_roi (4,2))

        img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
        t0 = time.perf_counter()

        for p in img_paths:
            corners = parse_ccpd_corners(p)
            if corners is None:
                continue
            data = np.fromfile(str(p), dtype=np.uint8)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            h, w = bgr.shape[:2]

            # Cache a generous ROI (60% padding around GT bbox) as compact JPEG bytes in RAM
            x1, y1 = corners[:, 0].min(), corners[:, 1].min()
            x2, y2 = corners[:, 0].max(), corners[:, 1].max()
            bw, bh = max(10.0, x2 - x1), max(6.0, y2 - y1)

            rx1 = max(0, int(round(x1 - bw * 0.85)))
            ry1 = max(0, int(round(y1 - bh * 1.15)))
            rx2 = min(w, int(round(x2 + bw * 0.85)))
            ry2 = min(h, int(round(y2 + bh * 1.15)))
            roi = bgr[ry1:ry2, rx1:rx2]
            if roi.size == 0:
                continue

            local_corners = corners.copy()
            local_corners[:, 0] -= float(rx1)
            local_corners[:, 1] -= float(ry1)

            ok, enc = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if not ok:
                continue
            self.items.append((enc.tobytes(), local_corners))

        dt = time.perf_counter() - t0
        print(f"Cached {len(self.items)} ROIs from {img_dir} in {dt:.1f}s", flush=True)

        # Deterministic rng for eval_color_shift
        self._eval_rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def _color_agnostic_augment(rgb: np.ndarray) -> np.ndarray:
        """Strip green-plate color shortcut so the corner net works identically on blue/yellow/black/green plates."""
        # 1. Full-range random Hue rotation (0-180 in OpenCV) + Saturation/Value jitter
        if random.random() < 0.70:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(0.0, 180.0)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.25, 1.45), 0, 255)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.40, 1.35) + random.uniform(-20, 20), 0, 255)
            rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # 2. Random channel permutation
        if random.random() < 0.35:
            perm = [0, 1, 2]
            random.shuffle(perm)
            rgb = rgb[:, :, perm]

        # 3. Random inversion: turns green-bg/black-text into dark-bg/white-text (simulates blue & black plates!)
        if random.random() < 0.45:
            rgb = 255 - rgb

        # 4. Random grayscale (forces pure edge/geometry reliance)
        if random.random() < 0.20:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        # 5. Gamma / directional lighting / blur / noise
        if random.random() < 0.40:
            gamma = random.uniform(0.55, 1.85)
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
            rgb = lut[rgb]

        if random.random() < 0.30:
            h, w = rgb.shape[:2]
            grad = np.linspace(random.uniform(0.6, 1.15), random.uniform(0.6, 1.15), w, dtype=np.float32)[None, :, None]
            rgb = np.clip(rgb.astype(np.float32) * grad, 0, 255).astype(np.uint8)

        if random.random() < 0.30:
            k = random.choice([3, 5])
            rgb = cv2.GaussianBlur(rgb, (k, k), 0)

        return rgb

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        jpg_bytes, corners_orig = self.items[idx]
        bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        corners = corners_orig.copy()
        rh, rw = rgb.shape[:2]

        # Optional random rotation around plate center (training only, covers up to ±48 deg for extreme tilt)
        if self.augment and random.random() < 0.70:
            if random.random() < 0.55:
                angle = random.uniform(-20.0, 20.0)
            else:
                angle = random.uniform(20.0, 48.0) * random.choice([-1.0, 1.0])
            cx, cy = float(corners[:, 0].mean()), float(corners[:, 1].mean())
            mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            rot_rgb = cv2.warpAffine(rgb, mat, (rw, rh), borderMode=cv2.BORDER_REPLICATE)
            ones = np.ones((4, 1), dtype=np.float32)
            rot_pts = (np.hstack([corners, ones]) @ mat.T).astype(np.float32)
            if (
                rot_pts[:, 0].min() >= 1
                and rot_pts[:, 0].max() <= rw - 2
                and rot_pts[:, 1].min() >= 1
                and rot_pts[:, 1].max() <= rh - 2
            ):
                rgb = rot_rgb
                corners = rot_pts

        # Extract context crop around GT bbox (matches inference pad_x=0.16, pad_y=0.24 on val, randomized on train)
        x1, y1 = float(corners[:, 0].min()), float(corners[:, 1].min())
        x2, y2 = float(corners[:, 0].max()), float(corners[:, 1].max())
        bw, bh = max(8.0, x2 - x1), max(4.0, y2 - y1)

        if self.augment:
            pl = random.uniform(0.05, 0.32)
            pr = random.uniform(0.05, 0.32)
            pt = random.uniform(0.08, 0.42)
            pb = random.uniform(0.08, 0.42)
        else:
            pl = pr = 0.16
            pt = pb = 0.24

        cx1 = max(0, int(round(x1 - bw * pl)))
        cy1 = max(0, int(round(y1 - bh * pt)))
        cx2 = min(rw, int(round(x2 + bw * pr)))
        cy2 = min(rh, int(round(y2 + bh * pb)))
        crop = rgb[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]

        local_pts = corners.copy()
        local_pts[:, 0] = np.clip((local_pts[:, 0] - cx1) / max(1.0, float(cw)), 0.0, 1.0)
        local_pts[:, 1] = np.clip((local_pts[:, 1] - cy1) / max(1.0, float(ch)), 0.0, 1.0)

        crop = cv2.resize(crop, (RECT_IMG_WIDTH, RECT_IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)

        if self.augment:
            crop = self._color_agnostic_augment(crop)
        elif self.eval_color_shift:
            # Deterministic dark-blue/inverted transform to verify color invariance on validation
            hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + 60.0) % 180.0
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 0.75, 0, 255)
            crop = 255 - cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        arr = (crop.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(arr.transpose(2, 0, 1))
        target = torch.from_numpy(local_pts.reshape(8))
        return tensor, target


@torch.inference_mode()
def evaluate_corners(model: PlateCornerNet, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return (mean_l1_norm, mean_px_error_on_192x96)."""
    model.eval()
    total_l1 = 0.0
    total_px = 0.0
    count = 0
    scale = torch.tensor([RECT_IMG_WIDTH, RECT_IMG_HEIGHT], dtype=torch.float32, device=device)

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        preds = model(images)

        l1 = torch.abs(preds - targets).mean(dim=1)
        pred_pts = preds.view(-1, 4, 2) * scale
        gt_pts = targets.view(-1, 4, 2) * scale
        px_err = torch.linalg.norm(pred_pts - gt_pts, dim=-1).mean(dim=1)

        total_l1 += float(l1.sum().item())
        total_px += float(px_err.sum().item())
        count += images.size(0)

    return total_l1 / max(1, count), total_px / max(1, count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train color-agnostic PlateCornerNet on CCPD2020.")
    parser.add_argument("--data-root", type=str, default="ccpd_green", help="Path to ccpd_green directory.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_RECTIFIER_WEIGHTS), help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=45, help="Training epochs (default: 45).")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size (default: 128).")
    parser.add_argument("--lr", type=float, default=2e-3, help="Max LR for OneCycleLR (default: 2e-3).")
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint path to fine-tune from.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training PlateCornerNet ({RECT_IMG_HEIGHT}x{RECT_IMG_WIDTH}) on device: {device}", flush=True)

    root = Path(args.data_root)
    train_ds = CCPDCornerDataset(root / "train", augment=True, seed=args.seed)
    val_ds = CCPDCornerDataset(root / "val", augment=False, eval_color_shift=False, seed=args.seed)
    val_shifted_ds = CCPDCornerDataset(root / "val", augment=False, eval_color_shift=True, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    val_shifted_loader = DataLoader(val_shifted_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    model = PlateCornerNet(img_h=RECT_IMG_HEIGHT, img_w=RECT_IMG_WIDTH).to(device)
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        print(f"Resumed weights from {args.resume}", flush=True)
    criterion = nn.SmoothL1Loss(beta=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            preds = model(images)
            loss = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        val_l1, val_px = evaluate_corners(model, val_loader, device)
        shift_l1, shift_px = evaluate_corners(model, val_shifted_loader, device)
        avg_px = 0.5 * (val_px + shift_px)
        dt = time.perf_counter() - t0

        if epoch % 5 == 0 or epoch == 1 or avg_px < best_score:
            print(
                f"Epoch [{epoch:02d}/{args.epochs}] ({dt:.1f}s) Loss={running_loss/len(train_loader):.5f} | "
                f"Val(orig)={val_px:.2f}px | Val(inverted/shifted)={shift_px:.2f}px",
                flush=True,
            )

        if avg_px < best_score:
            best_score = avg_px
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "img_h": RECT_IMG_HEIGHT,
                    "img_w": RECT_IMG_WIDTH,
                    "val_px_orig": val_px,
                    "val_px_shifted": shift_px,
                    "epoch": epoch,
                },
                out_path,
            )

    print(f"Training complete! Best avg corner error: {best_score:.2f}px (on 192x96) -> {out_path}")


if __name__ == "__main__":
    main()
