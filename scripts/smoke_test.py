"""Lightweight checks for VOC→YOLO conversion and label config."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from aashto_dim.convert_voc_to_yolo import parse_voc_xml, voc_box_to_yolo
from aashto_dim.labels import load_classes, rdd_to_class_id, yolo_names_list
from aashto_dim.prepare_dataset import (
    filename_matches_country,
    filter_yolo_label_lines,
)


def test_labels() -> None:
    classes = load_classes()
    assert [c.rdd_code for c in classes] == ["D00", "D10", "D20", "D40"]
    assert yolo_names_list()[2] == "Fatigue (alligator) cracking"
    assert rdd_to_class_id()["D40"] == 3


def test_voc_box() -> None:
    x, y, w, h = voc_box_to_yolo(0, 0, 100, 50, 200, 100)
    assert abs(x - 0.25) < 1e-6
    assert abs(y - 0.25) < 1e-6
    assert abs(w - 0.5) < 1e-6
    assert abs(h - 0.5) < 1e-6


def test_parse_voc_filters_classes() -> None:
    xml = """<?xml version="1.0"?>
    <annotation>
      <size><width>200</width><height>100</height><depth>3</depth></size>
      <object><name>D00</name><bndbox>
        <xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>40</ymax>
      </bndbox></object>
      <object><name>D43</name><bndbox>
        <xmin>60</xmin><ymin>10</ymin><xmax>90</xmax><ymax>40</ymax>
      </bndbox></object>
      <object><name>D40</name><bndbox>
        <xmin>100</xmin><ymin>20</ymin><xmax>140</xmax><ymax>60</ymax>
      </bndbox></object>
    </annotation>
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.xml"
        path.write_text(xml, encoding="utf-8")
        _, _, lines = parse_voc_xml(path, rdd_to_class_id(), {"D00", "D10", "D20", "D40"})
    assert len(lines) == 2
    assert lines[0].startswith("0 ")
    assert lines[1].startswith("3 ")


def test_flat_yolo_filters() -> None:
    assert filename_matches_country("United_States_000123", ["United_States"])
    assert not filename_matches_country("Japan_000123", ["United_States"])
    kept = filter_yolo_label_lines(
        [
            "0 0.1 0.2 0.3 0.4",
            "4 0.5 0.5 0.1 0.1",
            "3 0.2 0.2 0.1 0.1",
            "bad",
        ]
    )
    assert len(kept) == 2
    assert kept[0].startswith("0 ")
    assert kept[1].startswith("3 ")


if __name__ == "__main__":
    test_labels()
    test_voc_box()
    test_parse_voc_filters_classes()
    test_flat_yolo_filters()
    print("All smoke tests passed.")
