from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Union

from core.config import build_experiment_name


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def resolve_path(path: Union[str, Path]) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class RunPaths:
    run_root: Path
    run_dir: Path
    log_file: Path
    checkpoint: Path
    metrics_file: Path
    result_file: Path

    def create(self) -> None:
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)


def checkpoint_root(args) -> Path:
    root = args.checkpoint_dir or os.environ.get("CASCE_CHECKPOINT_DIR")
    if root:
        return resolve_path(root)
    return resolve_path("checkpoints")


def build_run_paths(args) -> RunPaths:
    dataset_key = f"{args.data}_t{args.observation_time}"
    experiment_name = build_experiment_name(args)
    run_root = resolve_path(args.experiment_dir) / dataset_key / experiment_name
    run_dir = run_root / args.experiment_id
    checkpoint_dir = checkpoint_root(args) / dataset_key / experiment_name / args.experiment_id
    return RunPaths(
        run_root=run_root,
        run_dir=run_dir,
        log_file=run_dir / "run.log",
        checkpoint=checkpoint_dir / "best_model.pth",
        metrics_file=run_dir / "metrics.json",
        result_file=run_dir / "result.txt",
    )
