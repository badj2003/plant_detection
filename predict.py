from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO prediction and save results.")
    parser.add_argument(
        "--model",
        type=str,
        default="runs/detect/plantnet300K_detect/weights/best.pt",
        help="Path to trained model weights",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="image5.png",
        help="Image, folder, video, or webcam index (0)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use, e.g. 0, cpu",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Directory to save prediction results",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="predict",
        help="Subfolder name for this run",
    )
    parser.add_argument(
        "--save-txt",
        action="store_true",
        help="Save detection labels as .txt files",
    )
    parser.add_argument(
        "--save-conf",
        action="store_true",
        help="Save confidence values into .txt labels",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    model = YOLO(str(model_path))

    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=args.project,
        name=args.name,
        exist_ok=True,
        show=False,
    )

    print("Prediction finished.")
    print(f"Saved to: {Path(args.project) / args.name}")


if __name__ == "__main__":
    main()