from __future__ import annotations

from pathlib import Path
import requests


TARGET_PATH = Path(__file__).resolve().parent.parent / "weights" / "license_plate_detector.pt"

# Public YOLO11m license plate detector weights (primary + China mirror fallback)
CANDIDATE_URLS = [
    "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1m.pt",
    "https://hf-mirror.com/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1m.pt",
    "https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.pt",
    "https://hf-mirror.com/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.pt",
]


def download_weights(target: Path = TARGET_PATH) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"Weights already exist: {target} ({target.stat().st_size / 1e6:.2f} MB)")
        return target

    last_err: Exception | None = None
    for url in CANDIDATE_URLS:
        print(f"Trying: {url}")
        try:
            with requests.get(url, stream=True, timeout=30) as resp:
                resp.raise_for_status()
                tmp_path = target.with_suffix(".pt.part")
                total = 0
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
                if total < 1_000_000:
                    raise RuntimeError(f"Downloaded file too small ({total} bytes)")
                tmp_path.replace(target)
                print(f"Downloaded successfully: {target} ({total / 1e6:.2f} MB)")
                return target
        except Exception as exc:
            print(f"Failed ({exc}), trying next source...")
            last_err = exc

    raise RuntimeError(f"All download sources failed. Last error: {last_err}")


if __name__ == "__main__":
    download_weights()
