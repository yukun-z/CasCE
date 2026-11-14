from __future__ import annotations

from dataclasses import dataclass
import random
import time
from pathlib import Path

from preprocess.config import DatasetRules, PreprocessConfig


@dataclass(frozen=True)
class CascadeEvent:
    path: tuple[str, ...]
    timestamp: int


@dataclass(frozen=True)
class CascadeRecord:
    cascade_id: str
    source_id: str
    publish_time: str
    observed_events: tuple[CascadeEvent, ...]
    future_event_times: tuple[int, ...]

    @property
    def total_label(self) -> int:
        return len(self.future_event_times)


def parse_event(token: str) -> CascadeEvent:
    path_text, timestamp_text = token.rsplit(":", 1)
    path = tuple(node for node in path_text.split("/") if node)
    if not path:
        raise ValueError(f"Event path is empty: {token!r}")
    return CascadeEvent(path=path, timestamp=int(timestamp_text))


def _passes_publish_filter(
    parts: list[str],
    rules: DatasetRules,
    config: PreprocessConfig,
) -> bool:
    publish_time = parts[2]
    if rules.name == "twitter":
        parsed = time.localtime(float(publish_time))
        return not (parsed.tm_mon == 4 and parsed.tm_mday > rules.twitter_last_day)
    if rules.name == "weibo":
        hour = (time.gmtime(float(publish_time)).tm_hour + 8) % 24
        end_hour = (
            19
            if config.observation_time in {3600, 7200, 10800}
            else rules.weibo_end_hour
        )
        return rules.weibo_start_hour <= hour < end_hour
    if rules.name == "aps":
        return publish_time <= rules.aps_latest_publish_time
    return True


def parse_raw_line(
    line: str,
    config: PreprocessConfig,
    rules: DatasetRules,
) -> CascadeRecord | None:
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 5 or not _passes_publish_filter(parts, rules, config):
        return None

    events = sorted(
        (parse_event(token) for token in parts[4].strip().split() if token),
        key=lambda event: event.timestamp,
    )
    observed = tuple(
        event for event in events if 0 <= event.timestamp < config.observation_time
    )
    if len(observed) < rules.minimum_observed_events:
        return None

    future_times = tuple(
        event.timestamp
        for event in events
        if config.observation_time <= event.timestamp < config.prediction_time
    )
    return CascadeRecord(
        cascade_id=str(parts[0]),
        source_id=str(parts[1]),
        publish_time=str(parts[2]),
        observed_events=observed,
        future_event_times=future_times,
    )


def load_filtered_records(
    raw_file: Path,
    config: PreprocessConfig,
    rules: DatasetRules,
) -> tuple[list[CascadeRecord], dict[str, int]]:
    records = []
    statistics = {"raw_lines": 0, "accepted": 0, "filtered": 0, "invalid": 0}
    with raw_file.open("r", encoding="utf-8") as source:
        for line in source:
            statistics["raw_lines"] += 1
            try:
                record = parse_raw_line(line, config, rules)
            except (IndexError, TypeError, ValueError):
                statistics["invalid"] += 1
                continue
            if record is None:
                statistics["filtered"] += 1
                continue
            records.append(record)
            statistics["accepted"] += 1
    return records, statistics


def split_records(
    records: list[CascadeRecord],
    rules: DatasetRules,
    seed: int,
) -> dict[str, list[CascadeRecord]]:
    """Reproduce the seeded sequential shuffle used by the original baseline."""
    shuffled_ids = [record.cascade_id for record in records]
    random.Random(seed).shuffle(shuffled_ids)
    train_end = len(shuffled_ids) * rules.train_ratio
    validation_end = len(shuffled_ids) * (
        rules.train_ratio + rules.validation_ratio
    )
    split_by_id = {}
    for index, cascade_id in enumerate(shuffled_ids):
        if index < train_end:
            split_by_id[cascade_id] = "train"
        elif index < validation_end:
            split_by_id[cascade_id] = "val"
        else:
            split_by_id[cascade_id] = "test"

    splits = {"train": [], "val": [], "test": []}
    for record in records:
        splits[split_by_id[record.cascade_id]].append(record)

    # The original code shuffled the training records a second time before
    # writing them, while validation and test retained raw-file order.
    random.Random(seed).shuffle(splits["train"])
    return splits
