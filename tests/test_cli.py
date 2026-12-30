from pathlib import Path

from pet_bottle_detector.cli import _resolve_weights
from pet_bottle_detector.config import ProjectConfig


def test_resolves_latest_checkpoint_from_incremented_run_dirs(tmp_path: Path) -> None:
    project = tmp_path / "runs"
    older = project / "train" / "weights" / "best.pt"
    newer = project / "train-2" / "weights" / "best.pt"
    older.parent.mkdir(parents=True)
    newer.parent.mkdir(parents=True)
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")

    config = ProjectConfig(
        dataset_yaml=tmp_path / "data.yaml",
        target_class="plastic_bottle",
        training={"project": str(project), "name": "train"},
        inference={},
    )

    assert _resolve_weights(config, None) == str(newer)
