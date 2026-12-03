from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from ultralytics import YOLO

from src.recognizer import (
    DEFAULT_PLATE_TYPES,
    DEFAULT_RECOGNIZER_WEIGHTS,
    IMG_HEIGHT,
    IMG_WIDTH,
    PlateCRNN,
)
from src.rectifier import (
    DEFAULT_RECTIFIER_WEIGHTS,
    RECT_IMG_HEIGHT,
    RECT_IMG_WIDTH,
    PlateCornerNet,
)


def export_detector() -> Path:
    pt_path = ROOT / "weights" / "license_plate_detector.pt"
    onnx_path = ROOT / "weights" / "license_plate_detector.onnx"
    print(f"Exporting detector: {pt_path} -> {onnx_path}")
    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=960,
        dynamic=True,
        simplify=False,
        opset=17,
    )
    exported_path = Path(exported)
    if exported_path.resolve() != onnx_path.resolve():
        exported_path.replace(onnx_path)
    print(f"Detector exported: {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    return onnx_path


def export_recognizer() -> Path:
    pt_path = DEFAULT_RECOGNIZER_WEIGHTS
    onnx_path = ROOT / "weights" / "plate_recognizer.onnx"
    meta_path = ROOT / "weights" / "plate_recognizer_meta.json"
    print(f"Exporting recognizer: {pt_path} -> {onnx_path}")

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    chars: str = ckpt["chars"]
    plate_types: list[str] = list(ckpt.get("plate_types", DEFAULT_PLATE_TYPES))
    img_h: int = int(ckpt.get("img_h", IMG_HEIGHT))
    img_w: int = int(ckpt.get("img_w", IMG_WIDTH))
    arch: str = str(ckpt.get("arch", "v1"))

    model = PlateCRNN(num_classes=len(chars) + 1, num_plate_types=len(plate_types), arch=arch)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, img_h, img_w, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["ctc_logits", "type_logits"],
        dynamic_axes={
            "images": {0: "batch"},
            "ctc_logits": {1: "batch"},
            "type_logits": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    meta_path.write_text(
        json.dumps(
            {
                "chars": chars,
                "plate_types": plate_types,
                "img_h": img_h,
                "img_w": img_w,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Recognizer exported: {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Recognizer metadata: {meta_path}")
    return onnx_path


def export_rectifier() -> Path:
    pt_path = DEFAULT_RECTIFIER_WEIGHTS
    onnx_path = ROOT / "weights" / "plate_rectifier.onnx"
    print(f"Exporting rectifier: {pt_path} -> {onnx_path}")

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    img_h: int = int(ckpt.get("img_h", RECT_IMG_HEIGHT))
    img_w: int = int(ckpt.get("img_w", RECT_IMG_WIDTH))

    model = PlateCornerNet(img_h=img_h, img_w=img_w)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, img_h, img_w, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["images"],
        output_names=["corners"],
        dynamic_axes={"images": {0: "batch"}, "corners": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Rectifier exported: {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    return onnx_path


if __name__ == "__main__":
    export_detector()
    export_recognizer()
    if DEFAULT_RECTIFIER_WEIGHTS.exists():
        export_rectifier()
