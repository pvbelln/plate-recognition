from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.detector import (
    DEFAULT_WEIGHTS_PATH,
    LicensePlateDetector,
    imread_unicode,
    imwrite_unicode,
    iter_image_paths,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect and draw bounding boxes around all license plates in images.")
    parser.add_argument("--source", type=str, required=True, help="Path to an image file or directory of images.")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(DEFAULT_WEIGHTS_PATH),
        help="Path to YOLOv8 license plate detector .pt weights.",
    )
    parser.add_argument("--output", type=str, default="outputs/detect", help="Directory to save annotated images.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size (default: 960).")
    parser.add_argument("--device", type=str, default=None, help="Device e.g. '0', 'cuda', or 'cpu'.")
    parser.add_argument("--save-crops", action="store_true", help="Save cropped license plate images.")
    parser.add_argument("--save-json", action="store_true", help="Save detection results to JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "crops"

    detector = LicensePlateDetector(weights=args.weights, device=args.device)
    image_paths = list(iter_image_paths(args.source))
    if not image_paths:
        print(f"No images found at: {args.source}")
        return

    all_results: list[dict] = []

    for img_path in image_paths:
        image = imread_unicode(img_path)
        detections = detector.detect(
            image,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
        )

        annotated = detector.draw_boxes(image, detections)
        out_img_path = output_dir / f"{img_path.stem}_boxed{img_path.suffix}"
        imwrite_unicode(out_img_path, annotated)

        crop_paths: list[str] = []
        if args.save_crops and detections:
            crops_dir.mkdir(parents=True, exist_ok=True)
            for idx, det in enumerate(detections, start=1):
                crop_path = crops_dir / f"{img_path.stem}_plate_{idx}.jpg"
                imwrite_unicode(crop_path, det.crop)
                crop_paths.append(str(crop_path))

        print(f"[{img_path.name}] detected {len(detections)} plate(s) -> {out_img_path}")
        for idx, det in enumerate(detections, start=1):
            print(f"  #{idx}: bbox={det.bbox}, conf={det.confidence:.3f}")

        record = {
            "image": str(img_path),
            "annotated_image": str(out_img_path),
            "num_plates": len(detections),
            "plates": [
                {
                    **det.to_dict(),
                    **({"crop": crop_paths[i]} if i < len(crop_paths) else {}),
                }
                for i, det in enumerate(detections)
            ],
        }
        all_results.append(record)

    if args.save_json:
        json_path = output_dir / "detections.json"
        json_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON summary to: {json_path}")


if __name__ == "__main__":
    main()
