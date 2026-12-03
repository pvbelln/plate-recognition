from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .detector import DEFAULT_WEIGHTS_PATH, LicensePlateDetector, PlateDetection
from .postprocess import is_valid_plate_result, plate_grammar_bonus
from .recognizer import DEFAULT_RECOGNIZER_WEIGHTS, LicensePlateRecognizer, PlateRecognition
from .rectifier import DEFAULT_RECTIFIER_WEIGHTS, LicensePlateRectifier


@dataclass
class PlateResult:
    """Combined detection + recognition result for a single license plate."""

    detection: PlateDetection
    recognition: PlateRecognition

    def to_dict(self) -> dict:
        return {
            **self.detection.to_dict(),
            "plate_text": self.recognition.text,
            "rec_confidence": round(float(self.recognition.confidence), 4),
            "plate_type": self.recognition.plate_type,
            "type_confidence": round(float(self.recognition.type_confidence), 4),
        }


class LicensePlatePipeline:
    """End-to-end pipeline: detect plates -> 4-corner perspective rectify -> recognize plate numbers & types."""

    def __init__(
        self,
        det_weights: str | Path = DEFAULT_WEIGHTS_PATH,
        rec_weights: str | Path = DEFAULT_RECOGNIZER_WEIGHTS,
        rect_weights: str | Path | None = DEFAULT_RECTIFIER_WEIGHTS,
        device: str | None = None,
        use_rectifier: bool = True,
    ) -> None:
        self.detector = LicensePlateDetector(weights=det_weights, device=device)
        self.recognizer = LicensePlateRecognizer(weights=rec_weights, device=device)
        self.rectifier: LicensePlateRectifier | None = None
        if use_rectifier and rect_weights is not None and Path(rect_weights).exists():
            self.rectifier = LicensePlateRectifier(weights=rect_weights, device=device)

    @staticmethod
    def _rec_quality(rec: PlateRecognition) -> float:
        return rec.confidence + 0.08 * plate_grammar_bonus(rec.text, rec.plate_type)

    def run(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 960,
        filter_invalid: bool = True,
    ) -> tuple[np.ndarray, list[PlateResult]]:
        detections = self.detector.detect(
            image_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
        )
        if not detections:
            return image_bgr.copy(), []

        raw_crops = [d.crop for d in detections]
        if self.rectifier is not None:
            bboxes = [d.bbox for d in detections]
            rect_crops = self.rectifier.rectify_from_image(image_bgr, bboxes, raw_crops)
            recognitions = self.recognizer.recognize_batch(rect_crops)

            # Safety fallback: if a rectified plate has uncertain recognition, compare against raw crop
            fallback_indices = [
                i
                for i, r in enumerate(recognitions)
                if len(r.text) not in (7, 8) or r.confidence < 0.96
            ]
            if fallback_indices:
                raw_recs = self.recognizer.recognize_batch([raw_crops[i] for i in fallback_indices])
                for idx, raw_r in zip(fallback_indices, raw_recs):
                    if self._rec_quality(raw_r) > self._rec_quality(recognitions[idx]) + 0.02:
                        recognitions[idx] = raw_r
                    else:
                        detections[idx].crop = rect_crops[idx]
            for i in range(len(detections)):
                if i not in fallback_indices:
                    detections[i].crop = rect_crops[i]
        else:
            recognitions = self.recognizer.recognize_batch(raw_crops)

        results: list[PlateResult] = []
        for det, rec in zip(detections, recognitions):
            # Filter out obvious non-plate false positives (e.g. watermarks/signs)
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
        annotated = self.detector.draw_boxes(image_bgr, valid_detections, labels=labels)
        return annotated, results
