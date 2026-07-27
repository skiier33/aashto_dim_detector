"""Prepare RDD2022 exports into a YOLO train/val dataset.

Supports two layouts:

1. Flat YOLO split (this project's raw export):
   data/RDD2022/RDD_SPLIT/{train,val,test}/{images,labels}/
   Country is encoded in filenames (e.g. United_States_000123.jpg).

2. Official VOC country folders:
   data/RDD2022/United_States/train/images + annotations/xmls
"""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import yaml
from tqdm import tqdm

from aashto_dim import PROJECT_ROOT
from aashto_dim.convert_voc_to_yolo import parse_voc_xml, write_yolo_label
from aashto_dim.labels import keep_rdd_codes, load_classes, rdd_to_class_id, yolo_names_list


DEFAULT_COUNTRIES = ("United_States",)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
# CRDDC challenge ids in common 5-class YOLO exports (0-3 kept, 4=Repair dropped).
KEEP_CLASS_IDS = frozenset({0, 1, 2, 3})
KNOWN_COUNTRY_PREFIXES = (
    "United_States",
    "China_MotorBike",
    "China_Drone",
    "Czech",
    "India",
    "Japan",
    "Norway",
)


@dataclass
class SampleRecord:
    """One image/label pair ready for YOLO export.

    Args:
        image_path: Source image path.
        label_lines: YOLO label lines for kept objects.
        source_label: Optional source label/XML path (for debugging).
    """

    image_path: Path
    label_lines: List[str]
    source_label: Optional[Path] = None


def resolve_data_root(data_root: Optional[Path] = None) -> Path:
    """Resolve RDD2022 root directory.

    Args:
        data_root: Optional override path.

    Returns:
        Absolute path to RDD2022 root.
    """
    root = (data_root or (PROJECT_ROOT / "data" / "RDD2022")).resolve()
    if not root.is_dir():
        raise FileNotFoundError(
            f"RDD2022 data root not found: {root}\n"
            "Expected either:\n"
            "  data/RDD2022/RDD_SPLIT/train/images  (flat YOLO export)\n"
            "  data/RDD2022/United_States/train/... (official VOC folders)\n"
            "Or pass --data-root."
        )
    children = [p for p in root.iterdir() if p.is_dir() or p.is_file()]
    if not any(p.is_dir() for p in children):
        raise FileNotFoundError(
            f"RDD2022 root exists but is empty: {root}\n"
            "Place your export under this folder (e.g. RDD_SPLIT/), or pass --data-root."
        )
    return root


def find_yolo_split_root(data_root: Path) -> Optional[Path]:
    """Locate a flat YOLO train/val(/test) root if present.

    Args:
        data_root: RDD2022 root.

    Returns:
        Path containing train/images + train/labels, or None.
    """
    candidates = [data_root, data_root / "RDD_SPLIT"]
    for candidate in candidates:
        train_images = candidate / "train" / "images"
        train_labels = candidate / "train" / "labels"
        if train_images.is_dir() and train_labels.is_dir():
            return candidate
    # Search one level for RDD_SPLIT-like folders.
    for child in sorted(data_root.iterdir()):
        if not child.is_dir():
            continue
        train_images = child / "train" / "images"
        train_labels = child / "train" / "labels"
        if train_images.is_dir() and train_labels.is_dir():
            return child
    return None


def detect_layout(data_root: Path) -> str:
    """Detect whether the export is flat YOLO or VOC country folders.

    Args:
        data_root: RDD2022 root.

    Returns:
        'yolo_split' or 'voc_countries'.
    """
    if find_yolo_split_root(data_root) is not None:
        return "yolo_split"
    for country in DEFAULT_COUNTRIES:
        if (data_root / country / "train").is_dir():
            return "voc_countries"
    country_like = [
        p.name
        for p in data_root.iterdir()
        if p.is_dir() and p.name in KNOWN_COUNTRY_PREFIXES
    ]
    if country_like:
        return "voc_countries"
    raise FileNotFoundError(
        f"Could not detect RDD2022 layout under {data_root}.\n"
        "Expected flat YOLO:\n"
        "  .../RDD_SPLIT/train/images and .../RDD_SPLIT/train/labels\n"
        "Or official VOC:\n"
        "  .../United_States/train/images and .../annotations/xmls"
    )


def filename_matches_country(stem: str, countries: Sequence[str]) -> bool:
    """Return True if an image stem belongs to one of the selected countries.

    Args:
        stem: Filename without extension.
        countries: Country name prefixes (e.g. United_States).

    Returns:
        Whether the stem matches a selected country prefix.
    """
    for country in countries:
        if stem == country or stem.startswith(f"{country}_"):
            return True
    return False


def filter_yolo_label_lines(
    lines: Sequence[str],
    keep_ids: frozenset[int] = KEEP_CLASS_IDS,
) -> List[str]:
    """Keep only CRDDC class ids and drop extras (e.g. Repair=4).

    Args:
        lines: Raw YOLO label lines.
        keep_ids: Class ids to retain.

    Returns:
        Filtered YOLO label lines.
    """
    kept: List[str] = []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        parts = text.split()
        try:
            class_id = int(float(parts[0]))
        except (ValueError, IndexError):
            continue
        if class_id in keep_ids:
            kept.append(text)
    return kept


def collect_yolo_split_samples(
    split_root: Path,
    split_name: str,
    countries: Sequence[str],
    skip_empty: bool = True,
) -> List[SampleRecord]:
    """Collect samples from one YOLO split filtered by country filename prefix.

    Args:
        split_root: Root containing train/val/test.
        split_name: Split folder name.
        countries: Country prefixes to keep.
        skip_empty: Skip images with no kept objects.

    Returns:
        List of SampleRecord for the split.
    """
    images_dir = split_root / split_name / "images"
    labels_dir = split_root / split_name / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        return []

    samples: List[SampleRecord] = []
    image_files = sorted(
        p for p in images_dir.iterdir() if p.suffix in IMAGE_EXTENSIONS and p.is_file()
    )
    for image_path in tqdm(
        image_files, desc=f"Scanning {split_name} ({','.join(countries)})", unit="img"
    ):
        if not filename_matches_country(image_path.stem, countries):
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        try:
            raw_lines = label_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        lines = filter_yolo_label_lines(raw_lines)
        if skip_empty and not lines:
            continue
        samples.append(
            SampleRecord(
                image_path=image_path,
                label_lines=lines,
                source_label=label_path,
            )
        )
    return samples


def find_train_dirs(country_dir: Path) -> Tuple[Path, Path]:
    """Locate train images and XML annotation directories for a VOC country folder.

    Args:
        country_dir: Path to a country folder (e.g. United_States).

    Returns:
        Tuple of (images_dir, xmls_dir).
    """
    train_dir = country_dir / "train"
    if not train_dir.is_dir():
        raise FileNotFoundError(
            f"Missing train/ under {country_dir}. "
            "Expected RDD2022 layout: Country/train/images and "
            "Country/train/annotations/xmls."
        )

    images_dir = train_dir / "images"
    xmls_dir = train_dir / "annotations" / "xmls"
    if not images_dir.is_dir():
        candidates = list(train_dir.rglob("images"))
        images_dir = next((p for p in candidates if p.is_dir()), images_dir)
    if not xmls_dir.is_dir():
        candidates = list(train_dir.rglob("xmls"))
        xmls_dir = next((p for p in candidates if p.is_dir()), xmls_dir)

    if not images_dir.is_dir() or not xmls_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find images/ and annotations/xmls under {train_dir}.\n"
            f"  images: {images_dir} (exists={images_dir.is_dir()})\n"
            f"  xmls:   {xmls_dir} (exists={xmls_dir.is_dir()})"
        )
    return images_dir, xmls_dir


def collect_voc_samples(
    data_root: Path,
    countries: Sequence[str],
    rdd_to_id: dict[str, int],
    keep_codes: set[str],
    skip_empty: bool = True,
) -> List[SampleRecord]:
    """Collect convertible VOC samples for selected country folders.

    Args:
        data_root: RDD2022 root directory.
        countries: Country folder names to include.
        rdd_to_id: RDD code to class id map.
        keep_codes: RDD codes to retain.
        skip_empty: If True, skip images with no kept objects.

    Returns:
        List of SampleRecord instances.
    """
    samples: List[SampleRecord] = []
    for country in countries:
        country_dir = data_root / country
        if not country_dir.is_dir():
            raise FileNotFoundError(
                f"Country folder not found: {country_dir}\n"
                f"Available under {data_root}: "
                f"{[p.name for p in data_root.iterdir() if p.is_dir()]}"
            )
        images_dir, xmls_dir = find_train_dirs(country_dir)
        image_files = sorted(
            p for p in images_dir.iterdir() if p.suffix in IMAGE_EXTENSIONS and p.is_file()
        )
        for image_path in tqdm(image_files, desc=f"Scanning VOC {country}", unit="img"):
            xml_path = xmls_dir / f"{image_path.stem}.xml"
            if not xml_path.is_file():
                continue
            try:
                _, _, lines = parse_voc_xml(xml_path, rdd_to_id, keep_codes)
            except (ET.ParseError, ValueError, OSError):
                continue
            if skip_empty and not lines:
                continue
            samples.append(
                SampleRecord(
                    image_path=image_path,
                    label_lines=lines,
                    source_label=xml_path,
                )
            )
    return samples


def _split_samples(
    samples: Sequence[SampleRecord],
    val_ratio: float,
    seed: int,
) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    """Split samples into train and val lists.

    Args:
        samples: All samples.
        val_ratio: Fraction for validation.
        seed: RNG seed.

    Returns:
        Tuple of (train_samples, val_samples).
    """
    ordered = list(samples)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    if not ordered:
        return [], []
    n_val = max(1, int(round(len(ordered) * val_ratio))) if len(ordered) > 1 else 0
    val = ordered[:n_val]
    train = ordered[n_val:]
    if not train and val:
        train = [val.pop()]
    return train, val


def _link_or_copy(src: Path, dest: Path, copy_images: bool) -> None:
    """Create dest as hardlink, symlink, or copy of src.

    Args:
        src: Source file.
        dest: Destination path.
        copy_images: Force copy instead of link.
    """
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    if copy_images:
        shutil.copy2(src, dest)
        return
    try:
        dest.hardlink_to(src)
    except OSError:
        try:
            dest.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dest)


def _export_split(
    split_name: str,
    records: Iterable[SampleRecord],
    output_root: Path,
    copy_images: bool,
) -> int:
    """Write images and labels for one split.

    Args:
        split_name: train or val.
        records: Samples for this split.
        output_root: YOLO dataset root.
        copy_images: If True copy files; else hardlink/symlink when possible.

    Returns:
        Number of exported samples.
    """
    images_out = output_root / split_name / "images"
    labels_out = output_root / split_name / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    count = 0
    for record in tqdm(list(records), desc=f"Writing {split_name}", unit="img"):
        dest_img = images_out / record.image_path.name
        dest_lbl = labels_out / f"{record.image_path.stem}.txt"
        _link_or_copy(record.image_path, dest_img, copy_images=copy_images)
        write_yolo_label(dest_lbl, record.label_lines)
        count += 1
    return count


def write_data_yaml(
    output_yaml: Path,
    yolo_root: Path,
    names: List[str],
) -> None:
    """Write Ultralytics data.yaml for the prepared dataset.

    Args:
        output_yaml: Destination YAML path.
        yolo_root: Prepared YOLO dataset root.
        names: Class names ordered by id.
    """
    payload = {
        "path": str(yolo_root.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": {i: name for i, name in enumerate(names)},
    }
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with output_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)


def prepare_dataset(
    data_root: Optional[Path] = None,
    countries: Sequence[str] = DEFAULT_COUNTRIES,
    output_dir: Optional[Path] = None,
    data_yaml: Optional[Path] = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    skip_empty: bool = True,
    copy_images: bool = False,
    clean: bool = True,
) -> dict:
    """Prepare a YOLO dataset from an RDD2022 export.

    Args:
        data_root: RDD2022 root (default data/RDD2022).
        countries: Country names to include (default United_States).
            For flat YOLO exports these match filename prefixes.
        output_dir: YOLO output root (default data/yolo).
        data_yaml: Path for generated data.yaml (default configs/data.yaml).
        val_ratio: Validation fraction (VOC layout only; YOLO splits are reused).
        seed: Split RNG seed (VOC layout only).
        skip_empty: Skip images with no kept labels.
        copy_images: Copy images instead of hardlink/symlink.
        clean: Remove existing output_dir contents first.

    Returns:
        Summary dict with counts and paths.
    """
    root = resolve_data_root(data_root)
    layout = detect_layout(root)
    yolo_root = (output_dir or (PROJECT_ROOT / "data" / "yolo")).resolve()
    yaml_path = (data_yaml or (PROJECT_ROOT / "configs" / "data.yaml")).resolve()
    names = yolo_names_list()

    if layout == "yolo_split":
        split_root = find_yolo_split_root(root)
        assert split_root is not None
        train_samples = collect_yolo_split_samples(
            split_root, "train", countries, skip_empty=skip_empty
        )
        val_samples = collect_yolo_split_samples(
            split_root, "val", countries, skip_empty=skip_empty
        )
        if not val_samples and train_samples:
            train_samples, val_samples = _split_samples(
                train_samples, val_ratio=val_ratio, seed=seed
            )
        source_desc = str(split_root)
    else:
        rdd_to_id = rdd_to_class_id()
        codes = keep_rdd_codes()
        all_samples = collect_voc_samples(
            root, countries, rdd_to_id, codes, skip_empty=skip_empty
        )
        train_samples, val_samples = _split_samples(
            all_samples, val_ratio=val_ratio, seed=seed
        )
        source_desc = str(root)

    if not train_samples:
        class_ids = ", ".join(str(c.id) for c in load_classes())
        raise RuntimeError(
            f"No labeled samples found for countries={list(countries)} "
            f"under {source_desc} (layout={layout}). "
            f"Kept class ids: [{class_ids}]. "
            "For flat YOLO exports, filenames must start with the country "
            "prefix (e.g. United_States_000001.jpg)."
        )

    if clean and yolo_root.exists():
        shutil.rmtree(yolo_root)
    yolo_root.mkdir(parents=True, exist_ok=True)

    n_train = _export_split("train", train_samples, yolo_root, copy_images=copy_images)
    n_val = _export_split("val", val_samples, yolo_root, copy_images=copy_images)
    write_data_yaml(yaml_path, yolo_root, names)

    return {
        "layout": layout,
        "data_root": str(root),
        "source": source_desc,
        "countries": list(countries),
        "yolo_root": str(yolo_root),
        "data_yaml": str(yaml_path),
        "train": n_train,
        "val": n_val,
        "classes": names,
        "kept_class_ids": sorted(KEEP_CLASS_IDS),
        "dropped_note": "Class id 4 (Repair) and other non-CRDDC ids are dropped.",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for dataset preparation.

    Returns:
        Configured ArgumentParser.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Prepare RDD2022 (default: United_States) as a YOLO detection dataset. "
            "Supports flat YOLO RDD_SPLIT exports (country in filename) and "
            "official VOC country folders."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Path to RDD2022 root (default: data/RDD2022).",
    )
    parser.add_argument(
        "--countries",
        nargs="+",
        default=list(DEFAULT_COUNTRIES),
        help=(
            "Country names to include (default: United_States). "
            "For flat YOLO exports these match filename prefixes."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="YOLO dataset output directory (default: data/yolo).",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        help="Where to write Ultralytics data.yaml (default: configs/data.yaml).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation fraction when a val split is missing (VOC or train-only).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Train/val split seed.")
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep images that have no D00/D10/D20/D40 objects after filtering.",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images instead of hardlinking/symlinking.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not delete existing data/yolo before writing.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point for dataset preparation.

    Args:
        argv: Optional argument list for testing.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = prepare_dataset(
        data_root=args.data_root,
        countries=args.countries,
        output_dir=args.output_dir,
        data_yaml=args.data_yaml,
        val_ratio=args.val_ratio,
        seed=args.seed,
        skip_empty=not args.keep_empty,
        copy_images=args.copy_images,
        clean=not args.no_clean,
    )
    print("Dataset preparation complete:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
