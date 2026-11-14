from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DatasetRules:
    name: str
    minimum_observed_events: int = 10
    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    twitter_last_day: int = 10
    weibo_start_hour: int = 8
    weibo_end_hour: int = 18
    aps_latest_publish_time: str = "1997"

    def validate(self) -> None:
        ratio_sum = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-8:
            raise ValueError(f"Split ratios must sum to 1, got {ratio_sum}")


@dataclass(frozen=True)
class PreprocessConfig:
    dataset: str
    observation_time: int
    prediction_time: int
    maximum_observed_nodes: int = 100
    local_structure_dimension: int = 40
    global_structure_dimension: int = 40
    graphwave_scales: int = 2
    split_seed: int = 0
    community_seed: int = 0
    global_graph_scope: str = "all_splits_observation_only"
    global_embedding_method: str = "smf"

    def validate(self) -> None:
        if self.observation_time <= 0:
            raise ValueError("observation_time must be positive")
        if self.prediction_time <= self.observation_time:
            raise ValueError("prediction_time must be greater than observation_time")
        if self.maximum_observed_nodes <= 0:
            raise ValueError("maximum_observed_nodes must be positive")
        if self.local_structure_dimension <= 0:
            raise ValueError("local_structure_dimension must be positive")
        if self.global_structure_dimension <= 0:
            raise ValueError("global_structure_dimension must be positive")
        if self.global_graph_scope != "all_splits_observation_only":
            raise ValueError(
                "Only all_splits_observation_only is supported to preserve "
                "the baseline preprocessing convention"
            )
        if self.global_embedding_method != "smf":
            raise ValueError(
                "The current preprocessing implements SMF only; full ProNE "
                "spectral propagation is not enabled"
            )

    def to_dict(self) -> dict:
        return asdict(self)


def canonical_dataset_name(dataset: str) -> str:
    return dataset.lower()


def default_rules(dataset: str) -> DatasetRules:
    normalized = canonical_dataset_name(dataset)
    if normalized not in {"twitter", "weibo", "aps"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    rules = DatasetRules(name=normalized)
    rules.validate()
    return rules
