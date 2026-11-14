import math

import torch


def _complete_interval_growth(sample):
    """Sum all real and virtual community growth in each observation interval."""
    full_growth = sample["full_community_growth"]
    return [
        sum(float(value) for value in full_growth[time_step].values())
        for time_step in sorted(full_growth)
    ]


def _cascade_scale_features(sample):
    full_growth = sample["full_community_growth"]
    interval_growth = [
        sum(float(value) for value in full_growth[time_step].values())
        for time_step in sorted(full_growth)
    ]
    total_growth = sum(interval_growth)
    mean_growth = total_growth / max(len(interval_growth), 1)
    max_growth = max(interval_growth, default=0.0)
    last_growth = interval_growth[-1] if interval_growth else 0.0
    late_growth = sum(interval_growth[len(interval_growth) // 2:])
    virtual_growth = sum(
        float(full_growth[time_step].get(-1, 0.0))
        for time_step in sorted(full_growth)
    )
    denominator = max(total_growth, 1.0)
    return [
        math.log1p(total_growth),
        math.log1p(mean_growth),
        math.log1p(max_growth),
        math.log1p(last_growth),
        late_growth / denominator,
        virtual_growth / denominator,
        float(total_growth > 100.0),
    ]


def _active_community_scale_feature(sample):
    active_communities = {
        int(community_id)
        for time_growth in sample["full_community_growth"].values()
        for community_id, value in time_growth.items()
        if float(value) > 0.0
    }
    return [math.log1p(len(active_communities))]


def custom_collate_fn(batch):
    return {
        'community_events_batch': [sample['community_events'] for sample in batch],
        'community_growth_batch': [sample['full_community_growth'] for sample in batch],
        'community_control_stats_batch': [sample.get('community_control_stats') for sample in batch],
        'cascade_growth_targets': torch.tensor(
            [
                _complete_interval_growth(sample)
                for sample in batch
            ],
            dtype=torch.float32,
        ),
        'labels': torch.cat([sample['label'] for sample in batch], dim=0),
        'cascade_ids': [sample['cascade_id'] for sample in batch],
        'future_stage_labels': torch.stack(
            [sample['future_stage_labels'] for sample in batch],
            dim=0,
        ),
        'virtual_community_active_mask': torch.stack(
            [sample['virtual_community_active_mask'] for sample in batch],
            dim=0,
        ),
        'observation_time_bins': torch.stack(
            [sample['observation_time_bins'] for sample in batch],
            dim=0,
        ),
        'macro_community_features_batch': [
            sample['macro_community_features'] for sample in batch
        ],
        'macro_community_ids_batch': [
            sample['macro_community_ids'] for sample in batch
        ],
        'cascade_scale_features': torch.tensor(
            [_cascade_scale_features(sample) for sample in batch],
            dtype=torch.float32,
        ),
        'active_community_scale_features': torch.tensor(
            [_active_community_scale_feature(sample) for sample in batch],
            dtype=torch.float32,
        ),
    }
