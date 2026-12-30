from pathlib import Path

import pytest
import yaml

from pet_bottle_detector.dataset import validate_dataset


def _write_dataset(root: Path, names: object = {0: "pet_bottle"}) -> Path:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        (root / "images" / split / "bottle.jpg").write_bytes(b"image-placeholder")
        (root / "labels" / split / "bottle.txt").write_text(
            "0 0.5 0.5 0.25 0.5\n", encoding="utf-8"
        )

    dataset_yaml = root / "data.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "names": names,
            }
        ),
        encoding="utf-8",
    )
    return dataset_yaml


def test_validates_one_class_dataset_and_normalizes_paths(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path)

    data, counts = validate_dataset(dataset_yaml, "pet_bottle")

    assert counts == {"train": 1, "val": 1}
    assert data["names"] == {0: "pet_bottle"}
    assert data["train"] == str((tmp_path / "images" / "train").resolve())


def test_rejects_dataset_with_other_classes(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path, {0: "pet_bottle", 1: "can"})

    with pytest.raises(ValueError, match="only the configured class"):
        validate_dataset(dataset_yaml, "pet_bottle")


def test_rejects_nonzero_label_class_id(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path)
    (tmp_path / "labels" / "train" / "bottle.txt").write_text(
        "1 0.5 0.5 0.25 0.5\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="only target class ID 0"):
        validate_dataset(dataset_yaml, "pet_bottle")


def test_rejects_missing_label_file(tmp_path: Path) -> None:
    dataset_yaml = _write_dataset(tmp_path)
    (tmp_path / "labels" / "val" / "bottle.txt").unlink()

    with pytest.raises(FileNotFoundError, match="missing YOLO label files"):
        validate_dataset(dataset_yaml, "pet_bottle")
