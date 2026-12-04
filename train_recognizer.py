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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.recognizer import (
    DEFAULT_CHARS,
    DEFAULT_PLATE_TYPES,
    DEFAULT_RECOGNIZER_WEIGHTS,
    IMG_HEIGHT,
    IMG_WIDTH,
    PlateCRNN,
    ctc_greedy_decode,
)


class CBLPRDDataset(Dataset):
    """Dataset loader for CBLPRD-330k with strong real-world domain-randomization augmentations."""

    def __init__(
        self,
        root_dir: Path,
        label_file: Path,
        char_to_idx: dict[str, int],
        type_to_idx: dict[str, int],
        augment: bool = False,
        max_samples: int = 0,
        seed: int = 42,
    ) -> None:
        self.root_dir = root_dir
        self.char_to_idx = char_to_idx
        self.type_to_idx = type_to_idx
        self.augment = augment

        samples: list[tuple[str, str, int]] = []
        with label_file.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                rel_path, plate = parts[0], parts[1]
                ptype = parts[2] if len(parts) >= 3 else ""
                if not all(ch in char_to_idx for ch in plate):
                    continue
                type_idx = type_to_idx.get(ptype, -1)
                samples.append((rel_path, plate, type_idx))

        if max_samples > 0 and max_samples < len(samples):
            rng = random.Random(seed)
            samples = rng.sample(samples, max_samples)

        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augment(self, rgb: np.ndarray, type_idx: int) -> np.ndarray:
        h, w = rgb.shape[:2]

        # 1. Simulate YOLO crop margin: loose padding (dark/gray/replicated bumper) or tight crop
        r_margin = random.random()
        if r_margin < 0.45:
            pad_l = int(w * random.uniform(0.0, 0.08))
            pad_r = int(w * random.uniform(0.0, 0.08))
            pad_t = int(h * random.uniform(0.0, 0.14))
            pad_b = int(h * random.uniform(0.0, 0.14))
            if pad_l + pad_r + pad_t + pad_b > 0:
                if random.random() < 0.65:
                    # Solid dark/gray/metallic bumper border
                    c_val = random.randint(15, 130)
                    color = (
                        max(0, min(255, c_val + random.randint(-15, 15))),
                        max(0, min(255, c_val + random.randint(-15, 15))),
                        max(0, min(255, c_val + random.randint(-15, 15))),
                    )
                    rgb = cv2.copyMakeBorder(
                        rgb, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=color
                    )
                else:
                    rgb = cv2.copyMakeBorder(
                        rgb, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE
                    )
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        elif r_margin < 0.65:
            # Slightly tight crop
            cl = int(w * random.uniform(0.0, 0.03))
            cr = int(w * random.uniform(0.0, 0.03))
            ct = int(h * random.uniform(0.0, 0.05))
            cb = int(h * random.uniform(0.0, 0.05))
            if w - cl - cr > 24 and h - ct - cb > 12:
                rgb = rgb[ct : h - cb, cl : w - cr]
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)

        # 2. Affine tilt / scale / shift
        if random.random() < 0.72:
            angle = random.uniform(-13.0, 13.0)
            scale = random.uniform(0.88, 1.06)
            tx = random.uniform(-0.04, 0.04) * w
            ty = random.uniform(-0.06, 0.06) * h
            mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            rgb = cv2.warpAffine(rgb, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 3. Perspective warp (angled street/parking camera shots)
        if random.random() < 0.52:
            dx = w * 0.075
            dy = h * 0.14
            src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            dst = np.float32(
                [
                    [random.uniform(0, dx), random.uniform(0, dy)],
                    [w - 1 - random.uniform(0, dx), random.uniform(0, dy)],
                    [w - 1 - random.uniform(0, dx), h - 1 - random.uniform(0, dy)],
                    [random.uniform(0, dx), h - 1 - random.uniform(0, dy)],
                ]
            )
            pmat = cv2.getPerspectiveTransform(src, dst)
            rgb = cv2.warpPerspective(rgb, pmat, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 4. Stroke thickness variation (morphological dilate/erode) — helps '冀' vs '黑' & embossed fonts
        if random.random() < 0.30:
            kernel = np.ones((2, 2), np.uint8)
            if random.random() < 0.55:
                morph = cv2.dilate(rgb, kernel, iterations=1)
            else:
                morph = cv2.erode(rgb, kernel, iterations=1)
            blend = random.uniform(0.35, 0.80)
            rgb = cv2.addWeighted(rgb, 1.0 - blend, morph, blend, 0)

        # 5. Simulate mounting screws / rivets on top/bottom edges of real plates
        if random.random() < 0.35:
            screw_color = random.randint(60, 210)
            c = (screw_color, screw_color, screw_color)
            y_pos = int(h * random.uniform(0.08, 0.22)) if random.random() < 0.8 else int(h * random.uniform(0.78, 0.92))
            for x_frac in (random.uniform(0.22, 0.32), random.uniform(0.68, 0.78)):
                x_pos = int(w * x_frac)
                rad = random.randint(2, 4)
                cv2.circle(rgb, (x_pos, y_pos), rad, c, -1)

        # 6. Strong HSV / dark-lighting / color-cast augmentation
        # Crucial for teaching the model that dark-blue plates are still '普通蓝牌', NOT '黑色车牌'!
        if random.random() < 0.80:
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            # Small hue shift (preserve plate color identity while covering camera WB variance)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-6.0, 6.0)) % 180.0
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.50, 1.25), 0, 255)
            # Aggressive low-light dark-blue simulation for non-black plates (type_idx != 6)
            if type_idx == 0 and random.random() < 0.45:
                v_scale = random.uniform(0.28, 0.78)
            else:
                v_scale = random.uniform(0.45, 1.25)
            hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_scale + random.uniform(-16, 16), 0, 255)
            rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # 7. Gamma + per-channel white balance jitter
        if random.random() < 0.45:
            gamma = random.uniform(0.55, 2.0)
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
            rgb = lut[rgb]

        if random.random() < 0.40:
            gains = np.array(
                [random.uniform(0.88, 1.12), random.uniform(0.90, 1.10), random.uniform(0.88, 1.12)],
                dtype=np.float32,
            )
            rgb = np.clip(rgb.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)

        # 8. Linear directional shadow / glare gradient
        if random.random() < 0.35:
            if random.random() < 0.5:
                grad = np.linspace(random.uniform(0.55, 1.15), random.uniform(0.55, 1.15), w, dtype=np.float32)[None, :, None]
            else:
                grad = np.linspace(random.uniform(0.55, 1.15), random.uniform(0.55, 1.15), h, dtype=np.float32)[:, None, None]
            rgb = np.clip(rgb.astype(np.float32) * grad, 0, 255).astype(np.uint8)

        # 9. Blur / motion blur / downscale-upscale / sharpen / noise / JPEG compression
        r_deg = random.random()
        if r_deg < 0.18:
            k = random.choice([3, 5])
            rgb = cv2.GaussianBlur(rgb, (k, k), 0)
        elif r_deg < 0.34:
            # Directional motion blur (simulates moving vehicles / ccpd_challenge)
            ksize = random.choice([5, 7, 9])
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            if random.random() < 0.7:
                kernel[ksize // 2, :] = 1.0 / ksize
            else:
                np.fill_diagonal(kernel, 1.0 / ksize)
            rgb = cv2.filter2D(rgb, -1, kernel)
        elif r_deg < 0.54:
            small_w = random.randint(38, 96)
            small_h = max(14, int(small_w * h / w))
            rgb = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        elif r_deg < 0.66:
            blur = cv2.GaussianBlur(rgb, (0, 0), sigmaX=1.0)
            rgb = cv2.addWeighted(rgb, 1.4, blur, -0.4, 0)

        if random.random() < 0.25:
            sigma = random.uniform(3.0, 12.0)
            noise = np.random.normal(0.0, sigma, rgb.shape).astype(np.float32)
            rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        if random.random() < 0.25:
            quality = random.randint(35, 88)
            ok, enc = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    rgb = dec

        return rgb

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, list[int], str, int]:
        rel_path, plate, type_idx = self.samples[idx]
        img_path = self.root_dir / rel_path
        data = np.fromfile(str(img_path), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = np.zeros((IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != IMG_WIDTH or rgb.shape[0] != IMG_HEIGHT:
            rgb = cv2.resize(rgb, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_CUBIC)

        if self.augment:
            rgb = self._apply_augment(rgb, type_idx)

        arr = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = torch.from_numpy(arr.transpose(2, 0, 1))
        target = [self.char_to_idx[ch] for ch in plate]
        return tensor, target, plate, type_idx


def collate_fn(batch: list[tuple[torch.Tensor, list[int], str, int]]):
    images, targets_list, texts, type_ids = zip(*batch)
    images_t = torch.stack(images, dim=0)
    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets_flat = torch.tensor([idx for t in targets_list for idx in t], dtype=torch.long)
    type_ids_t = torch.tensor(type_ids, dtype=torch.long)
    return images_t, targets_flat, target_lengths, list(texts), type_ids_t


@torch.inference_mode()
def evaluate(
    model: PlateCRNN,
    loader: DataLoader,
    idx_to_char: list[str],
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_plates = 0
    correct_plates = 0
    total_chars = 0
    correct_chars = 0
    total_types = 0
    correct_types = 0

    for images, _, _, texts, type_ids in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits, type_logits = model(images)

        preds = ctc_greedy_decode(logits.float(), idx_to_char)
        for (pred_text, _), gt_text in zip(preds, texts):
            total_plates += 1
            if pred_text == gt_text:
                correct_plates += 1
            total_chars += len(gt_text)
            for p_ch, g_ch in zip(pred_text, gt_text):
                if p_ch == g_ch:
                    correct_chars += 1

        valid_mask = type_ids >= 0
        if valid_mask.any():
            pred_types = type_logits.argmax(dim=-1).cpu()
            total_types += int(valid_mask.sum().item())
            correct_types += int((pred_types[valid_mask] == type_ids[valid_mask]).sum().item())

    plate_acc = correct_plates / max(1, total_plates)
    char_acc = correct_chars / max(1, total_chars)
    type_acc = correct_types / max(1, total_types)
    return plate_acc, char_acc, type_acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PlateCRNN v2 on CBLPRD-330k.")
    parser.add_argument("--data-root", type=str, default="CBLPRD-330k_v1", help="Path to CBLPRD-330k_v1 directory.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_RECOGNIZER_WEIGHTS), help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10).")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size (default: 256).")
    parser.add_argument("--lr", type=float, default=2.2e-3, help="Max learning rate for OneCycleLR (default: 2.2e-3).")
    parser.add_argument("--num-workers", type=int, default=6, help="DataLoader workers (default: 6).")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Limit train samples (0 = all).")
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
    print(f"Training PlateCRNN v2 (48x{IMG_WIDTH}, SE-ResNet) on device: {device}")

    root = Path(args.data_root)
    chars = DEFAULT_CHARS
    idx_to_char = [""] + list(chars)
    char_to_idx = {ch: i + 1 for i, ch in enumerate(chars)}
    plate_types = list(DEFAULT_PLATE_TYPES)
    type_to_idx = {t: i for i, t in enumerate(plate_types)}

    train_ds = CBLPRDDataset(
        root_dir=root,
        label_file=root / "train.txt",
        char_to_idx=char_to_idx,
        type_to_idx=type_to_idx,
        augment=True,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )
    val_ds = CBLPRDDataset(
        root_dir=root,
        label_file=root / "val.txt",
        char_to_idx=char_to_idx,
        type_to_idx=type_to_idx,
        augment=False,
    )
    print(f"Dataset loaded: train={len(train_ds)}, val={len(val_ds)}, classes={len(idx_to_char)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        collate_fn=collate_fn,
    )

    model = PlateCRNN(num_classes=len(idx_to_char), num_plate_types=len(plate_types), arch="v2").to(device)
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        print(f"Resumed recognizer weights from {args.resume}", flush=True)
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    type_loss_fn = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=0.05)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.12,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_plate_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0

        for step, (images, targets_flat, target_lengths, _, type_ids) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            targets_flat = targets_flat.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            type_ids = type_ids.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits, type_logits = model(images)
                # CTCLoss requires float32 log_probs
                log_probs = F.log_softmax(logits.float(), dim=-1)
                input_lengths = torch.full(
                    size=(images.size(0),),
                    fill_value=logits.size(0),
                    dtype=torch.long,
                    device=device,
                )
                loss_ctc = ctc_loss_fn(log_probs, targets_flat, input_lengths, target_lengths)
                loss_type = type_loss_fn(type_logits, type_ids)
                loss = loss_ctc + 0.30 * loss_type

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item())
            if step % 250 == 0 or step == len(train_loader):
                avg_loss = running_loss / step
                print(
                    f"Epoch [{epoch}/{args.epochs}] Step [{step}/{len(train_loader)}] "
                    f"Loss: {avg_loss:.4f} LR: {scheduler.get_last_lr()[0]:.6f}",
                    flush=True,
                )

        val_plate_acc, val_char_acc, val_type_acc = evaluate(model, val_loader, idx_to_char, device)
        elapsed = time.perf_counter() - t0
        print(
            f"--> Epoch {epoch} done in {elapsed:.1f}s | "
            f"Val Plate Acc: {val_plate_acc:.4%} | "
            f"Val Char Acc: {val_char_acc:.4%} | "
            f"Val Type Acc: {val_type_acc:.4%}",
            flush=True,
        )

        if val_plate_acc > best_plate_acc:
            best_plate_acc = val_plate_acc
            torch.save(
                {
                    "arch": "v2",
                    "model_state": model.state_dict(),
                    "chars": chars,
                    "plate_types": plate_types,
                    "img_h": IMG_HEIGHT,
                    "img_w": IMG_WIDTH,
                    "val_plate_acc": val_plate_acc,
                    "val_char_acc": val_char_acc,
                    "val_type_acc": val_type_acc,
                    "epoch": epoch,
                },
                out_path,
            )
            print(f"    Saved new best checkpoint to {out_path} (Plate Acc={best_plate_acc:.4%})", flush=True)

    print(f"Training complete. Best Val Plate Accuracy: {best_plate_acc:.4%}")


if __name__ == "__main__":
    main()
