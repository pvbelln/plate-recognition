from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .postprocess import merge_and_filter_boxes


DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "weights" / "license_plate_detector.pt"


@dataclass
class PlateDetection:
    """Single detected license plate."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coordinates
    confidence: float
    class_id: int
    class_name: str
    crop: np.ndarray  # BGR cropped plate image

    def to_dict(self) -> dict:
        x1, y1, x2, y2 = self.bbox
        return {
            "bbox": [x1, y1, x2, y2],
            "width": x2 - x1,
            "height": y2 - y1,
            "confidence": round(float(self.confidence), 4),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
        }


def imread_unicode(path: str | Path) -> np.ndarray:
    """Read an image from a path that may contain non-ASCII (e.g. Chinese) characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image


def imwrite_unicode(path: str | Path, image: np.ndarray) -> None:
    """Write an image to a path that may contain non-ASCII characters."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image for: {out_path}")
    encoded.tofile(str(out_path))


def _load_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try loading a Chinese-capable system font on Windows/Linux, fallback to default."""
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for font_path in candidates:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


class LicensePlateDetector:
    """YOLOv8-based license plate detector and visualizer."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS_PATH,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        weights_path = Path(weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Detector weights not found at: {weights_path}\n"
                "Run `python scripts/download_weights.py` to download pretrained weights."
            )
        self.weights_path = weights_path
        self.device = device
        self.model = YOLO(str(weights_path))

    def detect(
        self,
        image: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 960,
        crop_padding: float = 0.04,
    ) -> list[PlateDetection]:
        """Detect all license plates in a BGR image and return sorted detections."""
        h, w = image.shape[:2]
        predict_kwargs = {
            "source": image,
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self.model.predict(**predict_kwargs)
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        names = result.names or {}
        detections: list[PlateDetection] = []

        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)

        raw_boxes: list[tuple[int, int, int, int]] = []
        raw_scores: list[float] = []
        for (x1_f, y1_f, x2_f, y2_f), score in zip(xyxy_list, conf_list):
            x1 = max(0, min(w - 1, int(round(x1_f))))
            y1 = max(0, min(h - 1, int(round(y1_f))))
            x2 = max(x1 + 1, min(w, int(round(x2_f))))
            y2 = max(y1 + 1, min(h, int(round(y2_f))))
            raw_boxes.append((x1, y1, x2, y2))
            raw_scores.append(float(score))

        merged_boxes = merge_and_filter_boxes(raw_boxes, raw_scores, img_w=w, img_h=h)
        default_cls_id = int(cls_list[0]) if len(cls_list) > 0 else 0
        default_cls_name = str(names.get(default_cls_id, "license_plate"))

        for (x1, y1, x2, y2), score in merged_boxes:
            # Slight padding on crop helps downstream OCR avoid clipping edge characters
            pad_x = int(round((x2 - x1) * crop_padding))
            pad_y = int(round((y2 - y1) * crop_padding))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            crop = image[cy1:cy2, cx1:cx2].copy()

            detections.append(
                PlateDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score),
                    class_id=default_cls_id,
                    class_name=default_cls_name,
                    crop=crop,
                )
            )

        # Sort left-to-right, top-to-bottom for deterministic indexing
        detections.sort(key=lambda d: (d.bbox[1] // 40, d.bbox[0]))
        return detections

    @staticmethod
    def draw_boxes(
        image: np.ndarray,
        detections: Sequence[PlateDetection],
        labels: Sequence[str] | None = None,
        box_color_rgb: tuple[int, int, int] = (0, 220, 90),
        text_color_rgb: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        """Draw bounding boxes and labels (supports Chinese text via Pillow)."""
        if not detections:
            return image.copy()

        h, w = image.shape[:2]
        line_width = max(2, int(round(min(h, w) / 250)))
        font_size = max(16, int(round(min(h, w) / 36)))
        font = _load_font(font_size)

        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det.bbox
            draw.rectangle([x1, y1, x2, y2], outline=box_color_rgb, width=line_width)

            if labels is not None and idx < len(labels) and labels[idx]:
                text = labels[idx]
            else:
                text = f"Plate #{idx + 1} {det.confidence:.2f}"

            text_bbox = draw.textbbox((0, 0), text, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            pad = max(3, line_width)

            label_y1 = y1 - th - pad * 2
            if label_y1 < 0:
                label_y1 = y2
            label_y2 = label_y1 + th + pad * 2
            label_w = tw + pad * 2
            label_x1 = max(0, min(x1, w - label_w))
            label_x2 = min(w, label_x1 + label_w)

            draw.rectangle([label_x1, label_y1, label_x2, label_y2], fill=box_color_rgb)
            draw.text((label_x1 + pad, label_y1 + pad - text_bbox[1]), text, fill=text_color_rgb, font=font)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def iter_image_paths(source: str | Path) -> Iterable[Path]:
    """Yield image paths from a single file or a directory."""
    src = Path(source)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if src.is_file():
        yield src
        return
    if src.is_dir():
        for p in sorted(src.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                yield p
        return
    raise FileNotFoundError(f"Input source not found: {src}")
