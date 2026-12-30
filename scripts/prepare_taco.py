from __future__ import annotations

import argparse
import csv
from io import BytesIO
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageOps
import yaml


TACO_ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/pedropro/TACO/"
    "70479ad9adc3da971a8ae75ac97eb1026910eec7/data/annotations.json"
)
TACO_SOURCE = "https://github.com/pedropro/TACO"
TACO_RECORD = "https://doi.org/10.5281/zenodo.3587843"
DATASET_LICENSE = "CC BY 4.0"
POSITIVE_CATEGORIES = {"Clear plastic bottle", "Other plastic bottle"}
HARD_NEGATIVE_CATEGORIES = {"Glass bottle"}


def _download(url: str, destination: Path) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pet-bottle-detector/0.1"})
    with urllib.request.urlopen(request, timeout=40) as response:
        payload = response.read()
    if not payload:
        raise ValueError(f"Download returned an empty response: {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(payload)
    temporary.replace(destination)
    return payload


def _source_image_path(file_name: str) -> PurePosixPath:
    path = PurePosixPath(file_name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe image path in TACO annotations: {file_name}")
    return path


def _save_training_image(payload: bytes, destination: Path) -> None:
    with Image.open(BytesIO(payload)) as source_image:
        image = ImageOps.exif_transpose(source_image).convert("RGB")
        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
        temporary = destination.with_suffix(destination.suffix + ".part")
        image.save(temporary, format="JPEG", quality=90, optimize=True)
    temporary.replace(destination)


def _resize_existing_image(path: Path) -> None:
    with Image.open(path) as source_image:
        image = ImageOps.exif_transpose(source_image).convert("RGB")
        if max(image.size) <= 640:
            return
        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
        temporary = path.with_suffix(path.suffix + ".part")
        image.save(temporary, format="JPEG", quality=90, optimize=True)
    temporary.replace(path)


def _make_split(image_ids: list[int], rng: random.Random, val_fraction: float) -> dict[int, str]:
    shuffled = list(image_ids)
    rng.shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * val_fraction))
    if validation_count >= len(shuffled):
        validation_count = len(shuffled) - 1
    if validation_count < 1:
        raise ValueError("Not enough examples to create both train and validation splits.")
    return {
        image_id: "val" if index < validation_count else "train"
        for index, image_id in enumerate(shuffled)
    }


def prepare_dataset(output: Path, seed: int = 42, val_fraction: float = 0.2) -> dict[str, int]:
    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")

    output = output.resolve()
    source_dir = output / "source"
    annotation_path = source_dir / "annotations.json"
    if not annotation_path.is_file():
        _download(TACO_ANNOTATIONS_URL, annotation_path)

    with annotation_path.open(encoding="utf-8") as stream:
        dataset = json.load(stream)

    categories = {category["id"]: category["name"] for category in dataset["categories"]}
    positive_ids = {
        category_id
        for category_id, name in categories.items()
        if name in POSITIVE_CATEGORIES
    }
    negative_ids = {
        category_id
        for category_id, name in categories.items()
        if name in HARD_NEGATIVE_CATEGORIES
    }
    if not positive_ids or not negative_ids:
        raise ValueError("TACO annotations do not contain the expected bottle categories.")

    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    categories_by_image: dict[int, set[str]] = defaultdict(set)
    positive_images: set[int] = set()
    negative_images: set[int] = set()
    for annotation in dataset["annotations"]:
        category_id = annotation["category_id"]
        image_id = annotation["image_id"]
        if category_id in positive_ids:
            annotations_by_image[image_id].append(annotation)
            categories_by_image[image_id].add(categories[category_id])
            positive_images.add(image_id)
        elif category_id in negative_ids:
            categories_by_image[image_id].add(categories[category_id])
            negative_images.add(image_id)

    negative_images.difference_update(positive_images)
    if not positive_images or not negative_images:
        raise ValueError("TACO subset must contain both positive and hard-negative images.")

    rng = random.Random(seed)
    split_by_id: dict[int, str] = {}
    split_by_id.update(_make_split(sorted(positive_images), rng, val_fraction))
    split_by_id.update(_make_split(sorted(negative_images), rng, val_fraction))
    images_by_id = {image["id"]: image for image in dataset["images"]}
    counts = {"train": 0, "val": 0, "positive_images": len(positive_images), "negative_images": len(negative_images)}
    manifest_path = source_dir / "manifest.csv"

    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_stream:
        writer = csv.DictWriter(
            manifest_stream,
            fieldnames=(
                "image_id",
                "source_file",
                "source_url",
                "source_url_640",
                "categories",
                "split",
                "source_license",
                "dataset_record_license",
            ),
        )
        writer.writeheader()

        for image_id in sorted(split_by_id):
            image = images_by_id[image_id]
            source_image = _source_image_path(image["file_name"])
            split = split_by_id[image_id]
            filename = f"taco_{image_id:06d}.jpg"
            image_path = output / "images" / split / filename
            label_path = output / "labels" / split / f"taco_{image_id:06d}.txt"

            image_url = image.get("flickr_640_url") or image.get("flickr_url")
            if not isinstance(image_url, str) or not image_url.startswith(("https://", "http://")):
                raise ValueError(f"TACO image {image_id} has no valid download URL.")
            if image_path.is_file() and image_path.stat().st_size > 0:
                _resize_existing_image(image_path)
            else:
                payload = _download(image_url, image_path)
                _save_training_image(payload, image_path)

            width = float(image["width"])
            height = float(image["height"])
            rows: list[str] = []
            for annotation in annotations_by_image[image_id]:
                x, y, box_width, box_height = map(float, annotation["bbox"])
                x1 = max(0.0, x)
                y1 = max(0.0, y)
                x2 = min(width, x + box_width)
                y2 = min(height, y + box_height)
                if x2 <= x1 or y2 <= y1:
                    continue
                center_x = ((x1 + x2) / 2) / width
                center_y = ((y1 + y2) / 2) / height
                normalized_width = (x2 - x1) / width
                normalized_height = (y2 - y1) / height
                rows.append(
                    f"0 {center_x:.6f} {center_y:.6f} "
                    f"{normalized_width:.6f} {normalized_height:.6f}"
                )
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(rows), encoding="utf-8")
            counts[split] += 1

            source_url = image.get("flickr_url") or ""
            writer.writerow(
                {
                    "image_id": image_id,
                    "source_file": str(source_image),
                    "source_url": source_url,
                    "source_url_640": image_url,
                    "categories": "|".join(sorted(categories_by_image[image_id])),
                    "split": split,
                    "source_license": image.get("license") or "not specified in source annotations",
                    "dataset_record_license": DATASET_LICENSE,
                }
            )

    data_yaml = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "plastic_bottle"},
    }
    (output / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (source_dir / "ATTRIBUTION.md").write_text(
        "# Dataset attribution\n\n"
        "This starter dataset is derived from TACO (Trash Annotations in Context), "
        f"by Pedro F. Proen\u00e7a and Pedro Sim\u00f5es: {TACO_SOURCE}.\n\n"
        f"Dataset record: {TACO_RECORD}\n\n"
        f"Dataset record license: {DATASET_LICENSE}. Source image URLs, original "
        "per-image license notes, and split/category metadata are listed in `manifest.csv`. "
        "The source annotation's license field is preserved as-is; `not specified` "
        "means no image-level license was recorded there.\n\n"
        "TACO categories `Clear plastic bottle` and `Other plastic bottle` are merged "
        "as `plastic_bottle`; `Glass bottle`-only images are included as negatives. "
        "TACO does not verify PET resin composition, so this is not PET-specific "
        "ground truth. The TACO toolkit source code has its own license; this file "
        "documents the dataset license, which is separate.\n",
        encoding="utf-8",
    )
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and convert TACO bottle examples to YOLO format.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/pet_bottles"),
        help="Dataset output directory (default: data/pet_bottles).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic train/validation split seed.")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Validation fraction per class.")
    args = parser.parse_args()

    counts = prepare_dataset(args.output, args.seed, args.val_fraction)
    print(
        "TACO subset prepared: "
        f"train={counts['train']}, val={counts['val']}, "
        f"positive_images={counts['positive_images']}, "
        f"glass_negative_images={counts['negative_images']}"
    )
    print("Reminder: source labels plastic bottles, not PET resin specifically.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
