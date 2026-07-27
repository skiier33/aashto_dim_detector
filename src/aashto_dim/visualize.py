"""Draw AASHTO-labeled bounding boxes on images."""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from aashto_dim.predict import Detection

# Distinct colors per class id (RGB)
CLASS_COLORS = {
    0: (220, 50, 50),    # Longitudinal — red
    1: (50, 120, 220),   # Transverse — blue
    2: (230, 160, 20),   # Alligator — amber
    3: (40, 160, 90),    # Potholes — green
}


def _as_pil(image: Union[Image.Image, np.ndarray]) -> Image.Image:
    """Convert an image input to RGB PIL Image.

    Args:
        image: PIL image or numpy array (RGB or BGR-like HxWxC).

    Returns:
        RGB PIL Image.
    """
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    # Assume RGB from Streamlit/Pillow; if values look like OpenCV BGR caller
    # should convert before calling. Streamlit uses RGB.
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    """Load a TrueType font if available, else default bitmap font.

    Args:
        size: Font size in pixels.

    Returns:
        PIL font instance.
    """
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_detections(
    image: Union[Image.Image, np.ndarray],
    detections: Sequence[Detection],
    line_width: int = 3,
    show_rdd_code: bool = True,
) -> Image.Image:
    """Overlay detections with AASHTO labels onto an image.

    Args:
        image: Source image (PIL or numpy RGB).
        detections: Detected distress instances.
        line_width: Box outline width.
        show_rdd_code: Include RDD code in the label text.

    Returns:
        Annotated RGB PIL Image.
    """
    canvas = _as_pil(image).copy()
    draw = ImageDraw.Draw(canvas)
    font = _load_font(16)

    for det in detections:
        color = CLASS_COLORS.get(det.class_id, (255, 255, 255))
        x1, y1, x2, y2 = det.xyxy
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        label = f"{det.aashto_name} {det.confidence:.2f}"
        if show_rdd_code:
            label = f"[{det.rdd_code}] {label}"
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad = 2
        top = max(0, y1 - text_h - 2 * pad)
        draw.rectangle(
            [x1, top, x1 + text_w + 2 * pad, top + text_h + 2 * pad],
            fill=color,
        )
        draw.text((x1 + pad, top + pad), label, fill=(255, 255, 255), font=font)
    return canvas


def legend_rows() -> List[Tuple[str, str, Tuple[int, int, int]]]:
    """Return legend rows for UI display.

    Returns:
        List of (rdd_code, aashto_name, rgb_color) tuples.
    """
    from aashto_dim.labels import load_classes

    rows: List[Tuple[str, str, Tuple[int, int, int]]] = []
    for distress in load_classes():
        color = CLASS_COLORS.get(distress.id, (200, 200, 200))
        rows.append((distress.rdd_code, distress.aashto_name, color))
    return rows
