from __future__ import annotations

import numpy as np

from preprocess.config import PreprocessConfig
from preprocess.temporal import count_events_by_segment


def validate_samples(
    split_samples: dict[str, list[dict]],
    config: PreprocessConfig,
) -> None:
    split_ids = {
        split: {sample["cascade_id"] for sample in samples}
        for split, samples in split_samples.items()
    }
    if split_ids["train"] & split_ids["val"]:
        raise ValueError("train and val cascade IDs overlap")
    if split_ids["train"] & split_ids["test"]:
        raise ValueError("train and test cascade IDs overlap")
    if split_ids["val"] & split_ids["test"]:
        raise ValueError("val and test cascade IDs overlap")

    for split, samples in split_samples.items():
        for sample in samples:
            node_count = len(sample["node_ids"])
            if node_count == 0:
                raise ValueError(f"{split}:{sample['cascade_id']} has no nodes")
            if node_count > config.maximum_observed_nodes:
                raise ValueError(
                    f"{split}:{sample['cascade_id']} has {node_count} model nodes, "
                    f"limit is {config.maximum_observed_nodes}"
                )
            if sample["full_observation_node_count"] < node_count:
                raise ValueError("full observation node count is smaller than model input")
            if len(sample["parent_indices"]) != node_count:
                raise ValueError("parent index count does not match model node count")
            if np.any(sample["parent_indices"] >= node_count):
                raise ValueError("parent index points outside the model input graph")
            if sample["edge_index"].shape[0] != 2:
                raise ValueError("edge_index must have shape [2, edge_count]")
            if sample["edge_index"].shape[1] != len(sample["edge_time_deltas"]):
                raise ValueError("edge count and edge time delta count differ")
            if sample["edge_index"].size and (
                np.min(sample["edge_index"]) < 0
                or np.max(sample["edge_index"]) >= node_count
            ):
                raise ValueError("model edge points outside the retained node set")
            if np.max(sample["event_times"]) >= config.observation_time:
                raise ValueError(f"{split}:{sample['cascade_id']} leaks future nodes")
            if np.any(sample["future_event_times"] < config.observation_time):
                raise ValueError(f"{split}:{sample['cascade_id']} has invalid future time")
            if np.any(sample["future_event_times"] >= config.prediction_time):
                raise ValueError(f"{split}:{sample['cascade_id']} exceeds prediction time")
            tail_times = np.asarray(
                sample.get("tail_event_times", ()),
                dtype=np.float64,
            )
            tail_community_ids = np.asarray(
                sample.get("tail_community_ids", ()),
                dtype=np.int64,
            )
            tail_is_new = np.asarray(
                sample.get("tail_is_new_community", ()),
                dtype=np.bool_,
            )
            if not (
                len(tail_times)
                == len(tail_community_ids)
                == len(tail_is_new)
            ):
                raise ValueError("tail community target lengths differ")
            if len(tail_times) != sample["full_observation_node_count"] - node_count:
                raise ValueError("tail node count does not match the observation projection")
            if np.any(tail_times < 0) or np.any(tail_times >= config.observation_time):
                raise ValueError(f"{split}:{sample['cascade_id']} has invalid tail time")
            tail_cross_edge_times = np.asarray(
                sample.get("tail_cross_edge_times", ()),
                dtype=np.float64,
            )
            if (
                np.any(tail_cross_edge_times < 0)
                or np.any(tail_cross_edge_times >= config.observation_time)
            ):
                raise ValueError(
                    f"{split}:{sample['cascade_id']} has invalid tail cross-edge time"
                )
            if sample["local_structure_features"].shape != (
                node_count,
                config.local_structure_dimension,
            ):
                raise ValueError("local structure feature shape mismatch")
            if sample["global_structure_features"].shape != (
                node_count,
                config.global_structure_dimension,
            ):
                raise ValueError("global structure feature shape mismatch")
            if not np.isfinite(sample["local_structure_features"]).all():
                raise ValueError("local structure features contain NaN or Inf")
            if not np.isfinite(sample["global_structure_features"]).all():
                raise ValueError("global structure features contain NaN or Inf")
            for segments in (4, 8, 16):
                labels = count_events_by_segment(
                    sample["future_event_times"],
                    config.observation_time,
                    config.prediction_time,
                    segments,
                )
                if abs(sum(labels) - sample["total_label"]) > 1e-5:
                    raise ValueError("dynamic future labels do not sum to total label")
