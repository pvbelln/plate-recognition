from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

from .postprocess import (
    build_tta_crops,
    ctc_prefix_beam_search,
    extract_context_crop,
    is_valid_plate_result,
    merge_and_filter_boxes,
    needs_tta,
    plate_grammar_bonus,
    refine_plate_type,
    warp_plate_from_corners,
)


def get_base_dir() -> Path:
    """Return bundle root when frozen by PyInstaller, or project root in dev mode."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


DEFAULT_DET_ONNX = get_base_dir() / "weights" / "license_plate_detector.onnx"
DEFAULT_REC_ONNX = get_base_dir() / "weights" / "plate_recognizer.onnx"
DEFAULT_REC_META = get_base_dir() / "weights" / "plate_recognizer_meta.json"
DEFAULT_RECT_ONNX = get_base_dir() / "weights" / "plate_rectifier.onnx"


@dataclass
class PlateDetection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str
    crop: np.ndarray


@dataclass
class PlateRecognition:
    text: str
    confidence: float
    plate_type: str = ""
    type_confidence: float = 0.0


@dataclass
class PlateResult:
    detection: PlateDetection
    recognition: PlateRecognition


def imread_unicode(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    return image


def imwrite_unicode(path: str | Path, image: np.ndarray) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix or ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image for: {out_path}")
    encoded.tofile(str(out_path))


def _load_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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


def _letterbox(
    image: np.ndarray,
    new_shape: int = 960,
    stride: int = 32,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = image.shape[:2]
    ratio = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * ratio)), int(round(h * ratio)))
    dw = (new_shape - new_unpad[0]) % stride
    dh = (new_shape - new_unpad[1]) % stride
    dw /= 2.0
    dh /= 2.0

    if (w, h) != new_unpad:
        resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, ratio, (left, top)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def draw_plate_boxes(
    image: np.ndarray,
    detections: Sequence[PlateDetection],
    labels: Sequence[str] | None = None,
    box_color_rgb: tuple[int, int, int] = (0, 220, 90),
    text_color_rgb: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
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


class OnnxLicensePlatePipeline:
    """Standalone ONNX Runtime pipeline (zero PyTorch/Ultralytics dependency)."""

    def __init__(
        self,
        det_onnx: str | Path = DEFAULT_DET_ONNX,
        rec_onnx: str | Path = DEFAULT_REC_ONNX,
        rec_meta: str | Path = DEFAULT_REC_META,
        rect_onnx: str | Path | None = DEFAULT_RECT_ONNX,
        use_rectifier: bool = True,
    ) -> None:
        det_path = Path(det_onnx)
        rec_path = Path(rec_onnx)
        meta_path = Path(rec_meta)

        for p, name in [(det_path, "Detector ONNX"), (rec_path, "Recognizer ONNX"), (meta_path, "Recognizer meta")]:
            if not p.exists():
                raise FileNotFoundError(f"{name} file not found: {p}")

        providers = ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.det_session = ort.InferenceSession(str(det_path), sess_options=sess_opts, providers=providers)
        self.det_input_name = self.det_session.get_inputs()[0].name

        self.rec_session = ort.InferenceSession(str(rec_path), sess_options=sess_opts, providers=providers)
        self.rec_input_name = self.rec_session.get_inputs()[0].name

        self.rect_session: ort.InferenceSession | None = None
        self.rect_input_name: str = ""
        self.rect_h: int = 96
        self.rect_w: int = 192
        if use_rectifier and rect_onnx is not None and Path(rect_onnx).exists():
            self.rect_session = ort.InferenceSession(str(rect_onnx), sess_options=sess_opts, providers=providers)
            rect_in = self.rect_session.get_inputs()[0]
            self.rect_input_name = rect_in.name
            if len(rect_in.shape) == 4 and isinstance(rect_in.shape[2], int) and isinstance(rect_in.shape[3], int):
                self.rect_h = int(rect_in.shape[2])
                self.rect_w = int(rect_in.shape[3])

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.chars: str = meta["chars"]
        self.idx_to_char: list[str] = [""] + list(self.chars)
        self.plate_types: list[str] = list(meta["plate_types"])
        self.img_h: int = int(meta["img_h"])
        self.img_w: int = int(meta["img_w"])

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 960,
        crop_padding: float = 0.04,
    ) -> list[PlateDetection]:
        h, w = image_bgr.shape[:2]
        padded, ratio, (pad_x_lb, pad_y_lb) = _letterbox(image_bgr, new_shape=imgsz)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # (1, 3, H, W)

        outputs = self.det_session.run(None, {self.det_input_name: blob})
        preds = outputs[0]  # (1, 4+C, N)
        if preds.ndim == 3:
            preds = preds[0]
        preds = preds.T  # (N, 4+C)

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(preds)), class_ids]

        mask = scores >= conf
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        # Convert cx, cy, bw, bh -> x1, y1, bw, bh for OpenCV NMSBoxes
        x1s = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        y1s = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        nms_boxes = np.stack([x1s, y1s, boxes_xywh[:, 2], boxes_xywh[:, 3]], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), conf, iou)
        if len(indices) == 0:
            return []

        keep = np.array(indices).reshape(-1)
        raw_boxes: list[tuple[int, int, int, int]] = []
        raw_scores: list[float] = []

        for idx in keep:
            cx, cy, bw, bh = boxes_xywh[idx]
            bx1 = (cx - bw / 2.0 - pad_x_lb) / ratio
            by1 = (cy - bh / 2.0 - pad_y_lb) / ratio
            bx2 = (cx + bw / 2.0 - pad_x_lb) / ratio
            by2 = (cy + bh / 2.0 - pad_y_lb) / ratio

            x1 = max(0, min(w - 1, int(round(bx1))))
            y1 = max(0, min(h - 1, int(round(by1))))
            x2 = max(x1 + 1, min(w, int(round(bx2))))
            y2 = max(y1 + 1, min(h, int(round(by2))))
            raw_boxes.append((x1, y1, x2, y2))
            raw_scores.append(float(scores[idx]))

        merged = merge_and_filter_boxes(raw_boxes, raw_scores, img_w=w, img_h=h)
        detections: list[PlateDetection] = []

        for (x1, y1, x2, y2), score in merged:
            pad_x = int(round((x2 - x1) * crop_padding))
            pad_y = int(round((y2 - y1) * crop_padding))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            crop = image_bgr[cy1:cy2, cx1:cx2].copy()

            detections.append(
                PlateDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score),
                    class_id=0,
                    class_name="license_plate",
                    crop=crop,
                )
            )

        detections.sort(key=lambda d: (d.bbox[1] // 40, d.bbox[0]))
        return detections

    def _run_rec_batch(self, crops_bgr: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        blobs = []
        for crop_bgr in crops_bgr:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_CUBIC)
            arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
            blobs.append(np.transpose(arr, (2, 0, 1)))
        batch = np.stack(blobs, axis=0)  # (B, 3, H, W)
        ctc_logits, type_logits = self.rec_session.run(None, {self.rec_input_name: batch})
        # ctc_logits: (T, B, C) -> probs: (B, T, C)
        probs = _softmax(np.transpose(ctc_logits, (1, 0, 2)), axis=-1)
        t_probs = _softmax(type_logits, axis=-1)
        return probs, t_probs

    def _decode_single(
        self,
        crop_bgr: np.ndarray,
        probs: np.ndarray,
        t_probs: np.ndarray,
    ) -> PlateRecognition:
        raw_tid = int(np.argmax(t_probs))
        raw_ptype = self.plate_types[raw_tid] if 0 <= raw_tid < len(self.plate_types) else ""
        text, rec_conf = ctc_prefix_beam_search(probs, self.idx_to_char, plate_type=raw_ptype)
        ptype, t_conf = refine_plate_type(crop_bgr, text, t_probs, self.plate_types)
        if ptype != raw_ptype:
            text, rec_conf = ctc_prefix_beam_search(probs, self.idx_to_char, plate_type=ptype)
        return PlateRecognition(text=text, confidence=rec_conf, plate_type=ptype, type_confidence=t_conf)

    def recognize_one(self, crop_bgr: np.ndarray, use_tta: bool = True) -> PlateRecognition:
        probs_b, t_probs_b = self._run_rec_batch([crop_bgr])
        rec = self._decode_single(crop_bgr, probs_b[0], t_probs_b[0])
        if use_tta and needs_tta(rec.text, rec.confidence, probs_b[0]):
            views = build_tta_crops(crop_bgr)
            if len(views) > 1:
                extra_probs, extra_tprobs = self._run_rec_batch(views[1:])
                all_probs = np.concatenate([probs_b, extra_probs], axis=0)
                all_tprobs = np.concatenate([t_probs_b, extra_tprobs], axis=0)
                weights = np.array([0.5] + [0.5 / len(extra_probs)] * len(extra_probs), dtype=np.float32)
                fused_probs = np.tensordot(weights, all_probs, axes=(0, 0))
                fused_tprobs = np.tensordot(weights, all_tprobs, axes=(0, 0))
                rec = self._decode_single(crop_bgr, fused_probs, fused_tprobs)
        return rec

    def rectify_one(self, image_bgr: np.ndarray, det: PlateDetection) -> np.ndarray | None:
        if self.rect_session is None:
            return None
        x1, y1, x2, y2 = det.bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if (bw / bh) < 0.60:
            return None
        ctx_crop, _ = extract_context_crop(image_bgr, det.bbox)
        if ctx_crop.shape[0] < 10 or ctx_crop.shape[1] < 20:
            return None
        rgb = cv2.cvtColor(ctx_crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.rect_w, self.rect_h), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        blob = np.transpose(arr, (2, 0, 1))[None, ...]
        preds = self.rect_session.run(None, {self.rect_input_name: blob})[0]
        corners_norm = preds[0].reshape(4, 2)
        return warp_plate_from_corners(ctx_crop, corners_norm)

    def run(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 960,
        filter_invalid: bool = True,
    ) -> tuple[np.ndarray, list[PlateResult]]:
        detections = self.detect(image_bgr, conf=conf, iou=iou, imgsz=imgsz)
        if not detections:
            return image_bgr.copy(), []

        results: list[PlateResult] = []
        for det in detections:
            raw_crop = det.crop
            warped = self.rectify_one(image_bgr, det)
            if warped is not None:
                rec = self.recognize_one(warped)
                if len(rec.text) not in (7, 8) or rec.confidence < 0.96:
                    raw_rec = self.recognize_one(raw_crop)
                    q_rect = rec.confidence + 0.08 * plate_grammar_bonus(rec.text, rec.plate_type)
                    q_raw = raw_rec.confidence + 0.08 * plate_grammar_bonus(raw_rec.text, raw_rec.plate_type)
                    if q_raw > q_rect + 0.02:
                        rec = raw_rec
                    else:
                        det.crop = warped
                else:
                    det.crop = warped
            else:
                rec = self.recognize_one(raw_crop)

            if filter_invalid and not is_valid_plate_result(rec.text, rec.confidence, det.confidence):
                continue
            results.append(PlateResult(detection=det, recognition=rec))

        if not results:
            return image_bgr.copy(), []

        valid_detections = [r.detection for r in results]
        labels = [
            f"{r.recognition.text} ({r.recognition.confidence:.2f})"
            if r.recognition.text
            else f"Plate #{i + 1} ({r.detection.confidence:.2f})"
            for i, r in enumerate(results)
        ]
        annotated = draw_plate_boxes(image_bgr, valid_detections, labels=labels)
        return annotated, results
