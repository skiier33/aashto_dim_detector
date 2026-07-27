"""Run distress detection and return structured results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Optional, Union

import numpy as np
from ultralytics import YOLO

from aashto_dim import PROJECT_ROOT
from aashto_dim.labels import class_id_to_aashto_name, class_id_to_rdd_code, load_classes


@dataclass
class Detection:
    """One detected distress instance.

    Args:
        class_id: YOLO class index.
        rdd_code: RDD2022 code.
        aashto_name: AASHTO DIM display name.
        confidence: Detection confidence in [0, 1].
        xyxy: Absolute box [x1, y1, x2, y2] in pixels.
    """

    class_id: int
    rdd_code: str
    aashto_name: str
    confidence: float
    xyxy: List[float]

    def to_dict(self) -> dict:
        """Convert detection to a plain dictionary.

        Returns:
            Dict representation of the detection.
        """
        return asdict(self)


class DistressDetector:
    """Wrapper around a YOLO checkpoint for AASHTO-mapped inference.

    Args:
        weights: Path to trained weights.
        conf: Default confidence threshold.
        iou: Default NMS IoU threshold.
        device: Optional device override.
    """

    def __init__(
        self,
        weights: Optional[Union[str, Path]] = None,
        conf: float = 0.25,
        iou: float = 0.45,
        device: Optional[str] = None,
    ) -> None:
        self.weights = Path(weights) if weights is not None else PROJECT_ROOT / "models" / "best.pt"
        self.weights = self.weights.resolve()
        if not self.weights.is_file():
            fallback = PROJECT_ROOT / "runs" / "detect" / "aashto_dim_us" / "weights" / "best.pt"
            if fallback.is_file():
                self.weights = fallback.resolve()
            else:
                raise FileNotFoundError(
                    f"Weights not found: {self.weights}\n"
                    "Prepare data, train, then place best.pt at models/best.pt:\n"
                    "  python scripts/prepare_data.py --countries United_States\n"
                    "  python scripts/train.py --epochs 50\n"
                    f"Also checked: {fallback}"
                )
        self.conf = conf
        self.iou = iou
        self.device = device
        self.model = YOLO(str(self.weights))
        self.id_to_name = class_id_to_aashto_name()
        self.id_to_rdd = class_id_to_rdd_code()
        self.classes = load_classes()

    def predict(
        self,
        source: Union[str, Path, np.ndarray],
        conf: Optional[float] = None,
        iou: Optional[float] = None,
    ) -> tuple[Any, List[Detection]]:
        """Run detection on an image path or array.

        Args:
            source: Image path or BGR/RGB numpy array.
            conf: Optional confidence override.
            iou: Optional IoU override.

        Returns:
            Tuple of (ultralytics Result, list of Detection).
        """
        predict_kwargs = {
            "source": source,
            "conf": self.conf if conf is None else conf,
            "iou": self.iou if iou is None else iou,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device

        results = self.model.predict(**predict_kwargs)
        if not results:
            return None, []
        result = results[0]
        detections: List[Detection] = []
        if result.boxes is None or len(result.boxes) == 0:
            return result, detections

        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for box, score, class_id in zip(xyxy, confs, classes):
            detections.append(
                Detection(
                    class_id=int(class_id),
                    rdd_code=self.id_to_rdd.get(int(class_id), f"UNK_{class_id}"),
                    aashto_name=self.id_to_name.get(int(class_id), f"class_{class_id}"),
                    confidence=float(score),
                    xyxy=[float(v) for v in box.tolist()],
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return result, detections


def predict_image(
    source: Union[str, Path, np.ndarray],
    weights: Optional[Union[str, Path]] = None,
    conf: float = 0.25,
    iou: float = 0.45,
    device: Optional[str] = None,
) -> List[Detection]:
    """Convenience helper returning detections only.

    Args:
        source: Image path or array.
        weights: Optional weights path.
        conf: Confidence threshold.
        iou: NMS IoU threshold.
        device: Optional device.

    Returns:
        List of Detection objects.
    """
    detector = DistressDetector(weights=weights, conf=conf, iou=iou, device=device)
    _, detections = detector.predict(source, conf=conf, iou=iou)
    return detections
