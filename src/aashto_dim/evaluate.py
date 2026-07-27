"""Evaluate a trained YOLO detector with AASHTO-named metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ultralytics import YOLO

from aashto_dim import PROJECT_ROOT
from aashto_dim.labels import class_id_to_aashto_name, class_id_to_rdd_code, load_classes


def default_weights() -> Path:
    """Return default models/best.pt path.

    Returns:
        Path to default weights.
    """
    return PROJECT_ROOT / "models" / "best.pt"


def default_data_yaml() -> Path:
    """Return default configs/data.yaml path.

    Returns:
        Path to data.yaml.
    """
    return PROJECT_ROOT / "configs" / "data.yaml"


def resolve_weights(weights: Optional[Path] = None) -> Path:
    """Resolve weights path with helpful errors.

    Args:
        weights: Optional override path.

    Returns:
        Absolute weights path.
    """
    path = (weights or default_weights()).resolve()
    if path.is_file():
        return path
    fallback = PROJECT_ROOT / "runs" / "detect" / "aashto_dim_us" / "weights" / "best.pt"
    if fallback.is_file():
        return fallback.resolve()
    raise FileNotFoundError(
        f"Weights not found: {path}\n"
        "Train first: python scripts/train.py --epochs 50\n"
        f"Also checked: {fallback}"
    )


def evaluate_model(
    weights: Optional[Path] = None,
    data_yaml: Optional[Path] = None,
    imgsz: int = 640,
    batch: int = 16,
    device: Optional[str] = None,
    split: str = "val",
    project: Optional[Path] = None,
    name: str = "aashto_dim_us_val",
) -> dict:
    """Run Ultralytics validation and print AASHTO-named metrics.

    Args:
        weights: Path to trained weights.
        data_yaml: Dataset YAML.
        imgsz: Eval image size.
        batch: Eval batch size.
        device: Device override.
        split: Dataset split to evaluate.
        project: Runs project directory.
        name: Run name.

    Returns:
        Summary metrics dict.
    """
    weights_path = resolve_weights(weights)
    yaml_path = (data_yaml or default_data_yaml()).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"data.yaml not found: {yaml_path}\n"
            "Run: python scripts/prepare_data.py --countries United_States"
        )

    project_dir = (project or (PROJECT_ROOT / "runs" / "detect")).resolve()
    model = YOLO(str(weights_path))
    val_kwargs = {
        "data": str(yaml_path),
        "imgsz": imgsz,
        "batch": batch,
        "split": split,
        "project": str(project_dir),
        "name": name,
        "exist_ok": True,
        "plots": True,
    }
    if device is not None:
        val_kwargs["device"] = device

    metrics = model.val(**val_kwargs)
    box = metrics.box
    id_to_name = class_id_to_aashto_name()
    id_to_rdd = class_id_to_rdd_code()

    summary = {
        "weights": str(weights_path),
        "data_yaml": str(yaml_path),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "per_class": {},
    }

    print("Evaluation summary (AASHTO DIM names):")
    print(f"  weights: {weights_path}")
    print(f"  mAP50:    {summary['map50']:.4f}")
    print(f"  mAP50-95: {summary['map50_95']:.4f}")
    print("  Per-class AP50:")

    maps = getattr(box, "maps", None)
    ap_class_index = getattr(box, "ap_class_index", None)
    if maps is not None and ap_class_index is not None:
        for class_id, ap in zip(ap_class_index, maps):
            class_id = int(class_id)
            aashto = id_to_name.get(class_id, f"class_{class_id}")
            rdd = id_to_rdd.get(class_id, "?")
            ap_val = float(ap)
            summary["per_class"][aashto] = {
                "rdd_code": rdd,
                "class_id": class_id,
                "ap50_95": ap_val,
            }
            print(f"    [{rdd}] {aashto}: AP50-95={ap_val:.4f}")
    else:
        for distress in load_classes():
            print(f"    [{distress.rdd_code}] {distress.aashto_name}: (see Ultralytics plots)")

    save_dir = Path(getattr(metrics, "save_dir", project_dir / name))
    print(f"  plots/results: {save_dir}")
    summary["save_dir"] = str(save_dir)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI for evaluation.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate trained weights on the prepared val set."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to best.pt (default: models/best.pt).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to data.yaml (default: configs/data.yaml).",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", type=str, default=None, help="Device, e.g. 0 or cpu.")
    parser.add_argument("--split", type=str, default="val", help="Dataset split.")
    parser.add_argument(
        "--name",
        type=str,
        default="aashto_dim_us_val",
        help="Ultralytics val run name.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for evaluation.

    Args:
        argv: Optional argument list for testing.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    evaluate_model(
        weights=args.weights,
        data_yaml=args.data,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        split=args.split,
        name=args.name,
    )


if __name__ == "__main__":
    main()
