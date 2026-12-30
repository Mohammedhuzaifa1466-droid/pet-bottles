from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def _class_names(value: Any) -> list[str]:
    if isinstance(value, list):
        names = value
    elif isinstance(value, dict):
        try:
            names = [value[key] for key in sorted(value, key=lambda item: int(item))]
        except (TypeError, ValueError) as exc:
            raise ValueError("Dataset class-name keys must be integer class IDs.") from exc
    else:
        raise ValueError("Dataset YAML must define 'names' as a list or class-ID mapping.")

    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Dataset 'names' must contain non-empty class names.")
    return [name.strip() for name in names]


def _read_label_file(path: Path, image_path: Path) -> None:
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(
                f"{path}:{line_number}: expected class_id x_center y_center width height "
                f"for image {image_path.name}."
            )
        try:
            class_id, x_center, y_center, width, height = map(float, fields)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: label values must be numeric.") from exc
        values = (class_id, x_center, y_center, width, height)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{path}:{line_number}: label values must be finite.")
        if class_id != 0:
            raise ValueError(
                f"{path}:{line_number}: found class ID {class_id:g}; only target class ID 0 is allowed."
            )
        if not all(0 <= value <= 1 for value in (x_center, y_center, width, height)):
            raise ValueError(f"{path}:{line_number}: box values must be normalized to [0, 1].")
        if width == 0 or height == 0:
            raise ValueError(f"{path}:{line_number}: box width and height must be greater than zero.")


def validate_dataset(dataset_yaml: Path, target_class: str) -> tuple[dict[str, Any], dict[str, int]]:
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

    with dataset_yaml.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Dataset YAML must be a mapping: {dataset_yaml}")

    names = _class_names(raw.get("names"))
    if names != [target_class]:
        raise ValueError(
            f"Dataset must contain only the configured class '{target_class}'. "
            f"Found classes: {names}. Filter/remap annotations to class ID 0 first."
        )
    if raw.get("nc", 1) != 1:
        raise ValueError("Dataset 'nc' must be 1 for PET-bottle-only detection.")

    root_value = raw.get("path", ".")
    if not isinstance(root_value, str) or not root_value.strip():
        raise ValueError("Dataset 'path' must be a non-empty directory path.")
    root = Path(root_value)
    if not root.is_absolute():
        root = (dataset_yaml.parent / root).resolve()

    normalized = dict(raw)
    normalized["path"] = str(root)
    normalized["names"] = {0: target_class}
    normalized["nc"] = 1
    counts: dict[str, int] = {}

    for split in ("train", "val", "test"):
        split_value = raw.get(split)
        if split_value is None and split == "test":
            continue
        if not isinstance(split_value, str) or not split_value.strip():
            raise ValueError(f"Dataset YAML must define a non-empty '{split}' image path.")

        image_dir = Path(split_value)
        if not image_dir.is_absolute():
            image_dir = root / image_dir
        image_dir = image_dir.resolve()
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Dataset {split} image directory not found: {image_dir}")

        try:
            relative_image_dir = image_dir.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Dataset {split} images must be located under dataset path: {root}") from exc
        relative_parts = list(relative_image_dir.parts)
        if not relative_parts or relative_parts[0].lower() != "images":
            raise ValueError(
                f"Dataset {split} path must use the conventional images/<split> layout: {image_dir}"
            )
        relative_parts[0] = "labels"
        label_dir = root.joinpath(*relative_parts)

        images = sorted(
            path for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise ValueError(f"Dataset {split} image directory contains no supported images: {image_dir}")

        missing_labels: list[Path] = []
        for image_path in images:
            label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
            if not label_path.is_file():
                missing_labels.append(label_path)
                continue
            _read_label_file(label_path, image_path)
        if missing_labels:
            sample = ", ".join(str(path) for path in missing_labels[:3])
            extra = f" (and {len(missing_labels) - 3} more)" if len(missing_labels) > 3 else ""
            raise FileNotFoundError(
                f"{len(missing_labels)} {split} image(s) are missing YOLO label files: {sample}{extra}"
            )

        normalized[split] = str(image_dir)
        counts[split] = len(images)

    return normalized, counts
