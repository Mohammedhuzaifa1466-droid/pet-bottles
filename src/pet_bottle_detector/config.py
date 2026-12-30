from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    dataset_yaml: Path
    target_class: str
    training: dict[str, Any]
    inference: dict[str, Any]


def load_config(path: Path) -> ProjectConfig:
    config_path = path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")

    dataset = raw.get("dataset")
    training = raw.get("training")
    inference = raw.get("inference", {})
    if not isinstance(dataset, dict):
        raise ValueError("Configuration must contain a 'dataset' mapping.")
    if not isinstance(training, dict):
        raise ValueError("Configuration must contain a 'training' mapping.")
    if not isinstance(inference, dict):
        raise ValueError("Configuration field 'inference' must be a mapping.")

    dataset_yaml_value = dataset.get("yaml")
    target_class = dataset.get("target_class")
    if not isinstance(dataset_yaml_value, str) or not dataset_yaml_value.strip():
        raise ValueError("Configuration field 'dataset.yaml' must be a non-empty path.")
    if not isinstance(target_class, str) or not target_class.strip():
        raise ValueError("Configuration field 'dataset.target_class' must be a non-empty name.")

    dataset_yaml = Path(dataset_yaml_value)
    if not dataset_yaml.is_absolute():
        dataset_yaml = (config_path.parent / dataset_yaml).resolve()

    resolved_training = dict(training)
    resolved_inference = dict(inference)
    for section in (resolved_training, resolved_inference):
        output_dir = section.get("project")
        if isinstance(output_dir, str):
            path_value = Path(output_dir)
            if not path_value.is_absolute():
                section["project"] = str((config_path.parent / path_value).resolve())
    weights = resolved_inference.get("weights")
    if isinstance(weights, str) and weights.strip():
        weights_path = Path(weights)
        if not weights_path.is_absolute():
            resolved_inference["weights"] = str((config_path.parent / weights_path).resolve())

    return ProjectConfig(
        dataset_yaml=dataset_yaml,
        target_class=target_class.strip(),
        training=resolved_training,
        inference=resolved_inference,
    )
