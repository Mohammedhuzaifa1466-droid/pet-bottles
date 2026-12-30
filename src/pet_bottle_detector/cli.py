from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from .config import ProjectConfig, load_config
from .dataset import validate_dataset


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Project YAML configuration (default: configs/default.yaml).",
    )


def _load_validated(config: ProjectConfig) -> dict[str, int]:
    _, counts = validate_dataset(config.dataset_yaml, config.target_class)
    return counts


def _print_dataset_summary(counts: dict[str, int], target_class: str) -> None:
    summary = ", ".join(f"{split}={count}" for split, count in counts.items())
    print(f"Dataset valid: class={target_class}; {summary}")


def _run_train(
    config: ProjectConfig,
    counts: dict[str, int],
    model_override: str | None,
    epochs_override: int | None,
    imgsz_override: int | None,
    batch_override: int | None,
    device_override: str | None,
) -> None:
    from ultralytics import YOLO

    options = dict(config.training)
    model_name = model_override or options.pop("model", "yolo11n.pt")
    options.pop("data", None)
    if epochs_override is not None:
        options["epochs"] = epochs_override
    if imgsz_override is not None:
        options["imgsz"] = imgsz_override
    if batch_override is not None:
        options["batch"] = batch_override
    if device_override is not None:
        options["device"] = device_override

    _print_dataset_summary(counts, config.target_class)
    print(f"Starting fine-tuning with model: {model_name}")
    YOLO(model_name).train(data=str(config.dataset_yaml), **options)


def _resolve_weights(config: ProjectConfig, override: str | None) -> str:
    if override:
        weights = Path(override)
        if not weights.is_absolute():
            weights = weights.resolve()
    else:
        configured = config.inference.get("weights")
        if isinstance(configured, str) and configured.strip():
            weights = Path(configured)
        else:
            project = config.training.get("project")
            run_name = config.training.get("name", "train")
            if not isinstance(project, str) or not isinstance(run_name, str):
                raise ValueError("Set inference.weights or training.project and training.name in the config.")
            project_path = Path(project)
            run_dirs = []
            if project_path.is_dir():
                run_dirs = [
                    path
                    for path in project_path.iterdir()
                    if path.is_dir() and (path.name == run_name or path.name.startswith(f"{run_name}-"))
                ]
            checkpoints = [
                run_dir / "weights" / "best.pt"
                for run_dir in run_dirs
                if (run_dir / "weights" / "best.pt").is_file()
            ]
            weights = (
                max(checkpoints, key=lambda path: path.stat().st_mtime)
                if checkpoints
                else project_path / run_name / "weights" / "best.pt"
            )

    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    return str(weights)


def _run_evaluate(
    config: ProjectConfig,
    counts: dict[str, int],
    weights_override: str | None,
) -> None:
    from ultralytics import YOLO

    weights = _resolve_weights(config, weights_override)
    _print_dataset_summary(counts, config.target_class)
    YOLO(weights).val(data=str(config.dataset_yaml))


def _run_predict(
    config: ProjectConfig,
    source: str,
    weights_override: str | None,
) -> None:
    from ultralytics import YOLO

    weights = _resolve_weights(config, weights_override)
    source_path = Path(source)
    if source_path.exists():
        source = str(source_path.resolve())
    elif "://" not in source and not source.isdecimal():
        raise FileNotFoundError(f"Prediction source not found: {source_path.resolve()}")

    options = dict(config.inference)
    options.pop("weights", None)
    YOLO(weights).predict(source=source, **options)


def _run_web(config: ProjectConfig, weights_override: str | None, host: str, port: int) -> None:
    from .web import serve

    weights = _resolve_weights(config, weights_override)
    confidence = config.inference.get("conf", 0.25)
    iou = config.inference.get("iou", 0.45)
    image_size = config.training.get("imgsz", 640)
    serve(weights, host, port, confidence, iou, image_size)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pet-bottles",
        description="Fine-tune and run a single-class bottle detector.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate_parser = commands.add_parser("validate", help="Check the one-class YOLO dataset.")
    _add_config_argument(validate_parser)

    train_parser = commands.add_parser("train", help="Fine-tune the configured YOLO model.")
    _add_config_argument(train_parser)
    train_parser.add_argument("--model", help="Override the base model or weights path.")
    train_parser.add_argument("--epochs", type=int, help="Override training epochs.")
    train_parser.add_argument("--imgsz", type=int, help="Override training image size.")
    train_parser.add_argument("--batch", type=int, help="Override batch size.")
    train_parser.add_argument("--device", help="Override device, e.g. 0, cpu, or mps.")

    evaluate_parser = commands.add_parser("evaluate", help="Evaluate trained weights on the dataset.")
    _add_config_argument(evaluate_parser)
    evaluate_parser.add_argument("--weights", help="Override trained weights path.")

    predict_parser = commands.add_parser("predict", help="Run inference on an image, folder, video, or stream.")
    _add_config_argument(predict_parser)
    predict_parser.add_argument("--source", required=True, help="Image, folder, video, URL, or camera index.")
    predict_parser.add_argument("--weights", help="Override trained weights path.")

    web_parser = commands.add_parser("web", help="Open the local browser-based detector.")
    _add_config_argument(web_parser)
    web_parser.add_argument("--weights", help="Override trained weights path.")
    web_parser.add_argument("--host", default="127.0.0.1", help="Local server address (default: 127.0.0.1).")
    web_parser.add_argument("--port", type=int, default=8000, help="Local server port (default: 8000).")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "predict":
            _run_predict(config, args.source, args.weights)
            return 0
        if args.command == "web":
            _run_web(config, args.weights, args.host, args.port)
            return 0

        counts = _load_validated(config)
        if args.command == "validate":
            _print_dataset_summary(counts, config.target_class)
        elif args.command == "train":
            _run_train(
                config,
                counts,
                args.model,
                args.epochs,
                args.imgsz,
                args.batch,
                args.device,
            )
        elif args.command == "evaluate":
            _run_evaluate(config, counts, args.weights)
        return 0
    except (FileNotFoundError, ValueError, yaml.YAMLError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
