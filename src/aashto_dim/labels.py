"""RDD2022 ↔ AASHTO DIM label mapping helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from aashto_dim import PROJECT_ROOT


@dataclass(frozen=True)
class DistressClass:
    """One CRDDC/RDD class mapped to an AASHTO DIM asphalt term.

    Args:
        id: YOLO class index.
        rdd_code: RDD2022 damage code (e.g. D00).
        aashto_name: AASHTO/FHWA DIM display name.
        description: Short distress description.
    """

    id: int
    rdd_code: str
    aashto_name: str
    description: str


def default_labels_path() -> Path:
    """Return path to configs/aashto_labels.yaml.

    Returns:
        Path to the label config file.
    """
    return PROJECT_ROOT / "configs" / "aashto_labels.yaml"


def load_label_config(path: Optional[Path] = None) -> Dict:
    """Load the AASHTO label YAML config.

    Args:
        path: Optional path to aashto_labels.yaml.

    Returns:
        Parsed YAML dictionary.
    """
    config_path = path or default_labels_path()
    if not config_path.is_file():
        raise FileNotFoundError(f"Label config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_classes(path: Optional[Path] = None) -> List[DistressClass]:
    """Load ordered distress classes from config.

    Args:
        path: Optional path to aashto_labels.yaml.

    Returns:
        List of DistressClass ordered by id.
    """
    config = load_label_config(path)
    classes = [
        DistressClass(
            id=int(item["id"]),
            rdd_code=str(item["rdd_code"]),
            aashto_name=str(item["aashto_name"]),
            description=str(item.get("description", "")).strip(),
        )
        for item in config["classes"]
    ]
    return sorted(classes, key=lambda c: c.id)


def rdd_to_class_id(path: Optional[Path] = None) -> Dict[str, int]:
    """Map RDD codes to YOLO class ids.

    Args:
        path: Optional path to aashto_labels.yaml.

    Returns:
        Dict of RDD code -> class id.
    """
    return {c.rdd_code: c.id for c in load_classes(path)}


def class_id_to_aashto_name(path: Optional[Path] = None) -> Dict[int, str]:
    """Map YOLO class ids to AASHTO display names.

    Args:
        path: Optional path to aashto_labels.yaml.

    Returns:
        Dict of class id -> AASHTO name.
    """
    return {c.id: c.aashto_name for c in load_classes(path)}


def class_id_to_rdd_code(path: Optional[Path] = None) -> Dict[int, str]:
    """Map YOLO class ids to RDD codes.

    Args:
        path: Optional path to aashto_labels.yaml.

    Returns:
        Dict of class id -> RDD code.
    """
    return {c.id: c.rdd_code for c in load_classes(path)}


def yolo_names_list(path: Optional[Path] = None) -> List[str]:
    """Return YOLO names list indexed by class id.

    Args:
        path: Optional path to aashto_labels.yaml.

    Returns:
        List of AASHTO names ordered by class id.
    """
    classes = load_classes(path)
    max_id = max(c.id for c in classes)
    names = [""] * (max_id + 1)
    for distress in classes:
        names[distress.id] = distress.aashto_name
    return names


def keep_rdd_codes(path: Optional[Path] = None) -> set[str]:
    """Return the set of RDD codes retained during preparation.

    Args:
        path: Optional path to aashto_labels.yaml.

    Returns:
        Set of RDD codes to keep.
    """
    config = load_label_config(path)
    return set(config.get("keep_rdd_codes", [c.rdd_code for c in load_classes(path)]))
