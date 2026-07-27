"""Convert Pascal VOC XML annotations to YOLO label lines."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _parse_float(text: Optional[str], default: float = 0.0) -> float:
    """Parse a float from XML text.

    Args:
        text: Raw XML text value.
        default: Fallback if text is missing.

    Returns:
        Parsed float value.
    """
    if text is None or text.strip() == "":
        return default
    return float(text)


def voc_box_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_width: float,
    img_height: float,
) -> Tuple[float, float, float, float]:
    """Convert VOC absolute box to YOLO normalized xywh.

    Args:
        xmin: Box left in pixels.
        ymin: Box top in pixels.
        xmax: Box right in pixels.
        ymax: Box bottom in pixels.
        img_width: Image width in pixels.
        img_height: Image height in pixels.

    Returns:
        Tuple of (x_center, y_center, width, height) normalized to [0, 1].
    """
    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Invalid image size: {img_width}x{img_height}")

    xmin = max(0.0, min(xmin, img_width))
    xmax = max(0.0, min(xmax, img_width))
    ymin = max(0.0, min(ymin, img_height))
    ymax = max(0.0, min(ymax, img_height))

    box_w = max(0.0, xmax - xmin)
    box_h = max(0.0, ymax - ymin)
    x_center = (xmin + xmax) / 2.0 / img_width
    y_center = (ymin + ymax) / 2.0 / img_height
    width = box_w / img_width
    height = box_h / img_height
    return x_center, y_center, width, height


def parse_voc_xml(
    xml_path: Path,
    rdd_to_id: Dict[str, int],
    keep_codes: Optional[set[str]] = None,
) -> Tuple[int, int, List[str]]:
    """Parse one VOC XML file into YOLO label lines.

    Args:
        xml_path: Path to Pascal VOC annotation XML.
        rdd_to_id: Mapping of RDD code to YOLO class id.
        keep_codes: Optional set of RDD codes to keep; defaults to rdd_to_id keys.

    Returns:
        Tuple of (image_width, image_height, yolo_label_lines).
    """
    allowed = keep_codes if keep_codes is not None else set(rdd_to_id.keys())
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    img_width = int(_parse_float(size.findtext("width")))
    img_height = int(_parse_float(size.findtext("height")))

    lines: List[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name not in allowed or name not in rdd_to_id:
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        xmin = _parse_float(bndbox.findtext("xmin"))
        ymin = _parse_float(bndbox.findtext("ymin"))
        xmax = _parse_float(bndbox.findtext("xmax"))
        ymax = _parse_float(bndbox.findtext("ymax"))
        if xmax <= xmin or ymax <= ymin:
            continue
        x_c, y_c, w, h = voc_box_to_yolo(xmin, ymin, xmax, ymax, img_width, img_height)
        if w <= 0 or h <= 0:
            continue
        class_id = rdd_to_id[name]
        lines.append(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}")

    return img_width, img_height, lines


def write_yolo_label(label_path: Path, lines: List[str]) -> None:
    """Write YOLO label lines to a .txt file.

    Args:
        label_path: Destination label path.
        lines: YOLO annotation lines.
    """
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
