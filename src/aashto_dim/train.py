"""Train a YOLO detector on the prepared AASHTO/RDD dataset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Optional, Sequence

from ultralytics import YOLO

from aashto_dim import PROJECT_ROOT


def default_data_yaml() -> Path:
    """Return default configs/data.yaml path.

    Returns:
        Path to data.yaml.
    """
    return PROJECT_ROOT / "configs" / "data.yaml"


def train_model(
    data_yaml: Optional[Path] = None,
    model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = -1,
    device: Optional[str] = None,
    project: Optional[Path] = None,
    name: str = "aashto_dim_us",
    copy_best_to: Optional[Path] = None,
    workers: int = 4,
    seed: int = 42,
) -> Path:
    """Fine-tune a YOLO model and optionally publish best.pt.

    Args:
        data_yaml: Ultralytics dataset YAML.
        model: Base weights or model name.
        epochs: Training epochs.
        imgsz: Training image size.
        batch: Batch size (-1 for Autobatch).
        device: Device string (e.g. 0, cpu); None lets Ultralytics choose.
        project: Runs project directory.
        name: Run name under project.
        copy_best_to: Optional destination for best.pt (default models/best.pt when True-ish path).
        workers: Dataloader workers.
        seed: Training seed.

    Returns:
        Path to best.pt from the training run.
    """
    yaml_path = (data_yaml or default_data_yaml()).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"data.yaml not found: {yaml_path}\n"
            "Run: python scripts/prepare_data.py --countries United_States"
        )

    project_dir = (project or (PROJECT_ROOT / "runs" / "detect")).resolve()
    detector = YOLO(model)
    train_kwargs = {
        "data": str(yaml_path),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "project": str(project_dir),
        "name": name,
        "exist_ok": True,
        "workers": workers,
        "seed": seed,
        "pretrained": True,
    }
    if device is not None:
        train_kwargs["device"] = device

    results = detector.train(**train_kwargs)
    save_dir = Path(results.save_dir)
    best_path = save_dir / "weights" / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Training finished but best.pt missing at {best_path}")

    publish_to = copy_best_to
    if publish_to is None:
        publish_to = PROJECT_ROOT / "models" / "best.pt"
    publish_to = publish_to.resolve()
    publish_to.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, publish_to)

    print(f"best.pt: {best_path}")
    print(f"copied to: {publish_to}")
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI for training.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 on prepared United_States RDD2022 YOLO data."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to data.yaml (default: configs/data.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLO weights (default: yolov8n.pt).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument(
        "--batch",
        type=int,
        default=-1,
        help="Batch size (-1 = Autobatch).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device, e.g. 0 or cpu (default: auto).",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Ultralytics project dir (default: runs/detect).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="aashto_dim_us",
        help="Run name (default: aashto_dim_us).",
    )
    parser.add_argument(
        "--copy-best-to",
        type=Path,
        default=None,
        help="Where to copy best.pt (default: models/best.pt).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Training seed.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for training.

    Args:
        argv: Optional argument list for testing.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train_model(
        data_yaml=args.data,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        copy_best_to=args.copy_best_to,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
