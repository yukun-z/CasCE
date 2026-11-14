from __future__ import annotations

import json
import pickle
from pathlib import Path

from preprocess.config import DatasetRules, PreprocessConfig


FORMAT_VERSION = 3


def split_filename(split: str, config: PreprocessConfig) -> str:
    return (
        f"{split}_o{config.observation_time}"
        f"_p{config.prediction_time}"
        f"_s{config.maximum_observed_nodes}.pkl"
    )


def save_split(
    output_directory: Path,
    split: str,
    samples: list[dict],
    config: PreprocessConfig,
) -> Path:
    path = output_directory / split_filename(split, config)
    payload = {
        "format_version": FORMAT_VERSION,
        "config": config.to_dict(),
        "samples": samples,
    }
    with path.open("wb") as output:
        pickle.dump(payload, output, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def save_manifest(
    output_directory: Path,
    config: PreprocessConfig,
    rules: DatasetRules,
    statistics: dict,
    split_sizes: dict[str, int],
) -> Path:
    path = output_directory / (
        f"manifest_o{config.observation_time}"
        f"_p{config.prediction_time}"
        f"_s{config.maximum_observed_nodes}.json"
    )
    payload = {
        "format_version": FORMAT_VERSION,
        "preprocess_config": config.to_dict(),
        "dataset_rules": rules.__dict__,
        "statistics": statistics,
        "split_sizes": split_sizes,
        "feature_semantics": {
            "local_structure_features": (
                "GraphWave on the bounded model graph after parent remapping"
            ),
            "global_structure_features": "SMF (ProNE pre-factorization only)",
            "global_graph_scope": config.global_graph_scope,
            "community_partition_scope": "complete observation-window graph",
            "global_structure_scope": "complete observation-window graphs",
            "local_structure_scope": (
                "bounded model graph capped by maximum_observed_nodes"
            ),
            "model_graph_projection": (
                "primary root plus earliest observed nodes, capped by "
                "maximum_observed_nodes"
            ),
            "missing_parent_policy": "nearest retained ancestor, otherwise no parent",
            "future_supervision": "event timestamps only; segmented at load time",
            "tail_community_supervision": (
                "observation-window nodes omitted by the bounded model graph; "
                "community IDs come from the same complete-observation Louvain "
                "partition as the retained nodes and are used as training targets only"
            ),
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
