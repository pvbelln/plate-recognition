from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.detector import (
    DEFAULT_WEIGHTS_PATH,
    imread_unicode,
    imwrite_unicode,
    iter_image_paths,
)
from src.pipeline import LicensePlatePipeline
from src.recognizer import DEFAULT_RECOGNIZER_WEIGHTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end license plate detection and number recognition."
    )
    parser.add_argument("--source", type=str, required=True, help="Path to an image file or directory of images.")
    parser.add_argument(
        "--det-weights",
        type=str,
        default=str(DEFAULT_WEIGHTS_PATH),
        help="Path to YOLOv8 license plate detector .pt weights.",
    )
    parser.add_argument(
        "--rec-weights",
        type=str,
        default=str(DEFAULT_RECOGNIZER_WEIGHTS),
        help="Path to trained PlateCRNN recognizer .pt weights.",
    )
    parser.add_argument("--output", type=str, default="outputs/recognize", help="Directory to save annotated images.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold (default: 0.25).")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    parser.add_argument("--imgsz", type=int, default=960, help="Detection inference size (default: 960).")
    parser.add_argument("--device", type=str, default=None, help="Device e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--save-crops", action="store_true", help="Save cropped license plate images.")
    parser.add_argument("--save-json", action="store_true", help="Save full recognition results to JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "crops"

    pipeline = LicensePlatePipeline(
        det_weights=args.det_weights,
        rec_weights=args.rec_weights,
        device=args.device,
    )
    image_paths = list(iter_image_paths(args.source))
    if not image_paths:
        print(f"No images found at: {args.source}")
        return

    all_records: list[dict] = []

    for img_path in image_paths:
        image = imread_unicode(img_path)
        annotated, results = pipeline.run(
            image,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
        )

        out_img_path = output_dir / f"{img_path.stem}_recognized{img_path.suffix}"
        imwrite_unicode(out_img_path, annotated)

        crop_paths: list[str] = []
        if args.save_crops and results:
            crops_dir.mkdir(parents=True, exist_ok=True)
            for idx, r in enumerate(results, start=1):
                safe_text = r.recognition.text or f"plate_{idx}"
                crop_path = crops_dir / f"{img_path.stem}_{idx}_{safe_text}.jpg"
                imwrite_unicode(crop_path, r.detection.crop)
                crop_paths.append(str(crop_path))

        print(f"[{img_path.name}] found {len(results)} plate(s) -> {out_img_path}")
        for idx, r in enumerate(results, start=1):
            print(
                f"  #{idx}: {r.recognition.text} "
                f"({r.recognition.plate_type}, rec={r.recognition.confidence:.3f}, "
                f"det={r.detection.confidence:.3f}, bbox={r.detection.bbox})"
            )

        record = {
            "image": str(img_path),
            "annotated_image": str(out_img_path),
            "num_plates": len(results),
            "plates": [
                {
                    **r.to_dict(),
                    **({"crop": crop_paths[i]} if i < len(crop_paths) else {}),
                }
                for i, r in enumerate(results)
            ],
        }
        all_records.append(record)

    if args.save_json:
        json_path = output_dir / "results.json"
        json_path.write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON summary to: {json_path}")


if __name__ == "__main__":
    main()
