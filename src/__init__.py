"""License plate detection and recognition package (lazy imports to keep ONNX builds lightweight)."""

from __future__ import annotations

__all__ = [
    "LicensePlateDetector",
    "PlateDetection",
    "LicensePlateRecognizer",
    "PlateRecognition",
    "LicensePlatePipeline",
    "PlateResult",
    "OnnxLicensePlatePipeline",
]


def __getattr__(name: str):
    if name in ("LicensePlateDetector", "PlateDetection"):
        from . import detector

        return getattr(detector, name)
    if name in ("LicensePlateRecognizer", "PlateRecognition"):
        from . import recognizer

        return getattr(recognizer, name)
    if name in ("LicensePlatePipeline", "PlateResult"):
        from . import pipeline

        return getattr(pipeline, name)
    if name == "OnnxLicensePlatePipeline":
        from . import onnx_pipeline

        return onnx_pipeline.OnnxLicensePlatePipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
