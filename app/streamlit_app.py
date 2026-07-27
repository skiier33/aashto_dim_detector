"""Streamlit app: upload a pavement image and detect AASHTO-mapped distresses."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aashto_dim import PROJECT_ROOT
from aashto_dim.labels import load_classes
from aashto_dim.predict import DistressDetector
from aashto_dim.visualize import draw_detections, legend_rows


st.set_page_config(
    page_title="AASHTO DIM Detector",
    layout="wide",
)


def _default_weights() -> Path:
    primary = PROJECT_ROOT / "models" / "best.pt"
    if primary.is_file():
        return primary
    fallback = PROJECT_ROOT / "runs" / "detect" / "aashto_dim_us" / "weights" / "best.pt"
    return fallback if fallback.is_file() else primary


@st.cache_resource
def load_detector(weights_path: str, conf: float, iou: float) -> DistressDetector:
    """Cache the YOLO model across Streamlit reruns.

    Args:
        weights_path: Absolute path string to weights.
        conf: Confidence threshold baked into detector defaults.
        iou: IoU threshold baked into detector defaults.

    Returns:
        Loaded DistressDetector.
    """
    return DistressDetector(weights=weights_path, conf=conf, iou=iou)


def render_setup_help(weights_path: Path) -> None:
    """Show setup steps when weights are missing.

    Args:
        weights_path: Expected weights location.
    """
    st.error(f"Model weights not found: `{weights_path}`")
    st.markdown(
        """
### Setup steps

1. Confirm `data/RDD2022/RDD_SPLIT/train/images` exists (country in filenames, e.g. `United_States_*.jpg`).
2. Install dependencies: `pip install -r requirements.txt`
3. Prepare United States data:
   ```bash
   python scripts/prepare_data.py --countries United_States
   ```
4. Train:
   ```bash
   python scripts/train.py --epochs 50
   ```
5. Confirm `models/best.pt` exists (copied automatically after training).
6. Rerun this app: `streamlit run app/streamlit_app.py`
"""
    )


def main() -> None:
    """Run the Streamlit UI."""
    st.title("AASHTO DIM Detector")
    st.caption(
        "Detects a subset of asphalt distresses from the AASHTO / FHWA LTPP "
        "Distress Identification Manual, trained on RDD2022 United_States images. "
        "Severity is not predicted."
    )

    with st.sidebar:
        st.header("Model")
        default_w = _default_weights()
        weights_input = st.text_input(
            "Weights path",
            value=str(default_w),
            help="Path to YOLO best.pt",
        )
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("NMS IoU threshold", 0.1, 0.95, 0.45, 0.05)
        st.divider()
        st.subheader("Class legend")
        for rdd_code, aashto_name, color in legend_rows():
            st.markdown(
                f"<span style='display:inline-block;width:12px;height:12px;"
                f"background:rgb{color};margin-right:8px;'></span>"
                f"**[{rdd_code}]** {aashto_name}",
                unsafe_allow_html=True,
            )
        st.divider()
        with st.expander("Covered AASHTO distresses"):
            for distress in load_classes():
                st.markdown(f"**[{distress.rdd_code}] {distress.aashto_name}**  \n{distress.description}")

    weights_path = Path(weights_input)
    if not weights_path.is_file():
        render_setup_help(weights_path)
        return

    uploaded = st.file_uploader(
        "Upload a pavement image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded is None:
        st.info("Upload a road surface image to run detection.")
        return

    image = Image.open(uploaded).convert("RGB")
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Input")
        st.image(image, use_container_width=True)

    try:
        detector = load_detector(str(weights_path.resolve()), conf, iou)
        _, detections = detector.predict(image, conf=conf, iou=iou)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # ultralytics / torch runtime issues
        st.error(f"Inference failed: {exc}")
        return

    annotated = draw_detections(image, detections)
    with col_right:
        st.subheader("Detections")
        st.image(annotated, use_container_width=True)

    st.subheader("Detection table")
    if not detections:
        st.warning("No distresses detected above the confidence threshold.")
    else:
        rows = [
            {
                "AASHTO name": d.aashto_name,
                "RDD code": d.rdd_code,
                "Confidence": round(d.confidence, 4),
                "x1": round(d.xyxy[0], 1),
                "y1": round(d.xyxy[1], 1),
                "x2": round(d.xyxy[2], 1),
                "y2": round(d.xyxy[3], 1),
            }
            for d in detections
        ]
        st.dataframe(rows, use_container_width=True)
        st.caption(f"{len(detections)} detection(s) · weights `{weights_path.name}`")


if __name__ == "__main__":
    main()
