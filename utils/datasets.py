from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from preprocess.temporal import count_events_by_segment, make_uniform_boundaries
from utils.extract_utils import extract_community_events_by_time


class CascadeDataset(Dataset):
    def __init__(
        self,
        args,
        samples: list,
    ):
        self.args = args
        self.future_steps = int(getattr(args, "future_steps", 8))
        self.time_bins = get_time_bins(args, device=torch.device("cpu"))
        self.preprocessed_data = []

        for sample in samples:
            self.preprocessed_data.append(self._process_structured_sample(sample))

    def _process_structured_sample(self, sample: dict) -> dict:
        data = Data(
            edge_index=torch.as_tensor(sample["edge_index"], dtype=torch.long),
        )
        data.num_nodes = len(sample["node_ids"])
        data.local_structure_features = torch.as_tensor(
            sample["local_structure_features"],
            dtype=torch.float32,
        )
        data.global_structure_features = torch.as_tensor(
            sample["global_structure_features"],
            dtype=torch.float32,
        )
        data.node_time = torch.as_tensor(sample["event_times"], dtype=torch.float32)
        data.parent_index = torch.as_tensor(sample["parent_indices"], dtype=torch.long)
        data.node_depth = torch.as_tensor(
            sample["propagation_depths"],
            dtype=torch.float32,
        )
        data.com_id = torch.as_tensor(sample["community_ids"], dtype=torch.long)
        data.edge_time_delta = torch.as_tensor(
            sample["edge_time_deltas"],
            dtype=torch.float32,
        )

        future_times = np.asarray(sample["future_event_times"], dtype=np.float64)
        future = count_events_by_segment(
            future_times,
            float(self.args.observation_time),
            float(self.args.prediction_time),
            self.future_steps,
        )
        label = float(sample.get("total_label", len(future_times)))
        if abs(sum(future) - label) > 1e-5:
            raise ValueError(
                f"Cascade {sample['cascade_id']} dynamic stage labels sum to "
                f"{sum(future)}, expected {label}"
            )
        has_tail_metadata = all(
            key in sample
            for key in (
                "tail_event_times",
                "tail_community_ids",
                "tail_is_new_community",
                "tail_cross_edge_times",
            )
        )
        if not has_tail_metadata:
            raise ValueError(
                "Structured sample is missing observation-tail community targets. "
                "Re-run preprocess.pipeline to generate format_version=3 data, "
                "and include observation-tail community supervision."
            )
        tail_metadata = (
            {
                "event_times": sample["tail_event_times"],
                "community_ids": sample["tail_community_ids"],
                "is_new_community": sample["tail_is_new_community"],
                "cross_edge_times": sample["tail_cross_edge_times"],
            }
            if has_tail_metadata
            else None
        )
        return self._build_processed_sample(
            data,
            label,
            sample["cascade_id"],
            future,
            tail_metadata=tail_metadata,
        )

    def _build_overflow_controls(
        self,
        overflow_metadata,
        time_bins,
        prefix_community_ids,
    ):
        time_steps = len(time_bins) - 1
        prefix_communities = sorted(
            {int(community_id) for community_id in prefix_community_ids}
        )
        known_growth = {
            time_step: {
                community_id: 0.0
                for community_id in prefix_communities
            }
            for time_step in range(time_steps)
        }
        new_growth = torch.zeros(time_steps, dtype=torch.float32)
        cross_edges = torch.zeros(time_steps, dtype=torch.float32)
        active_mask = torch.zeros(time_steps, dtype=torch.bool)

        if not overflow_metadata:
            return (
                known_growth,
                new_growth,
                cross_edges,
                active_mask,
            )

        boundaries = time_bins.detach().cpu().numpy().astype(np.float64)
        event_times = np.asarray(
            overflow_metadata.get("event_times", ()),
            dtype=np.float64,
        )
        community_ids = np.asarray(
            overflow_metadata.get("community_ids", ()),
            dtype=np.int64,
        )
        is_new = np.asarray(
            overflow_metadata.get("is_new_community", ()),
            dtype=np.bool_,
        )
        if not (len(event_times) == len(community_ids) == len(is_new)):
            raise ValueError("Tail supervision arrays must have equal lengths")

        event_steps = np.searchsorted(
            boundaries,
            event_times,
            side="right",
        ) - 1
        valid_events = (event_steps >= 0) & (event_steps < time_steps)
        event_steps = event_steps[valid_events].astype(np.int64, copy=False)
        valid_community_ids = community_ids[valid_events]
        valid_is_new = is_new[valid_events]
        if event_steps.size:
            active_mask[int(event_steps.min()) :] = True
            new_steps = event_steps[valid_is_new]
            if new_steps.size:
                new_growth = torch.from_numpy(
                    np.bincount(new_steps, minlength=time_steps).astype(np.float32)
                )

            known_mask = ~valid_is_new
            if known_mask.any():
                known_pairs = np.stack(
                    (
                        event_steps[known_mask],
                        valid_community_ids[known_mask],
                    ),
                    axis=1,
                )
                unique_pairs, counts = np.unique(
                    known_pairs,
                    axis=0,
                    return_counts=True,
                )
                for (time_step, community_id), count in zip(
                    unique_pairs.tolist(),
                    counts.tolist(),
                ):
                    known_growth[int(time_step)][int(community_id)] = float(count)

        cross_edge_times = np.asarray(
            overflow_metadata.get("cross_edge_times", ()),
            dtype=np.float64,
        )
        cross_steps = np.searchsorted(
            boundaries,
            cross_edge_times,
            side="right",
        ) - 1
        valid_cross = cross_steps[(cross_steps >= 0) & (cross_steps < time_steps)]
        if valid_cross.size:
            cross_edges = torch.from_numpy(
                np.bincount(
                    valid_cross.astype(np.int64, copy=False),
                    minlength=time_steps,
                ).astype(np.float32)
            )

        return (
            known_growth,
            new_growth,
            cross_edges,
            active_mask,
        )

    @staticmethod
    def _build_macro_community_features(
        node_counts,
        tail_metadata,
        time_bins,
        prefix_community_ids,
    ):
        """Build full-observation community trajectories without tail node features."""
        time_steps = len(time_bins) - 1
        prefix_communities = {
            int(community_id) for community_id in prefix_community_ids
        }
        counts_by_community = {
            community_id: np.zeros(time_steps, dtype=np.float32)
            for community_id in prefix_communities
        }
        for time_step in range(time_steps):
            for community_id, value in node_counts.get(time_step, {}).items():
                community_id = int(community_id)
                counts_by_community.setdefault(
                    community_id,
                    np.zeros(time_steps, dtype=np.float32),
                )[time_step] += float(value)

        if tail_metadata:
            boundaries = time_bins.detach().cpu().numpy().astype(np.float64)
            event_times = np.asarray(
                tail_metadata.get("event_times", ()),
                dtype=np.float64,
            )
            community_ids = np.asarray(
                tail_metadata.get("community_ids", ()),
                dtype=np.int64,
            )
            if len(event_times) != len(community_ids):
                raise ValueError(
                    "Tail event times and community ids must have equal lengths"
                )
            event_steps = np.searchsorted(
                boundaries,
                event_times,
                side="right",
            ) - 1
            valid = (event_steps >= 0) & (event_steps < time_steps)
            for time_step, community_id in zip(
                event_steps[valid].tolist(),
                community_ids[valid].tolist(),
            ):
                counts_by_community.setdefault(
                    int(community_id),
                    np.zeros(time_steps, dtype=np.float32),
                )[int(time_step)] += 1.0

        community_ids = sorted(counts_by_community)
        if not community_ids:
            return (
                torch.empty((0, time_steps, 9), dtype=torch.float32),
                torch.empty(0, dtype=torch.long),
            )

        growth = np.stack(
            [counts_by_community[community_id] for community_id in community_ids],
            axis=0,
        )
        cumulative = np.cumsum(growth, axis=1)
        previous = np.concatenate(
            [np.zeros((growth.shape[0], 1), dtype=np.float32), growth[:, :-1]],
            axis=1,
        )
        interval_total = growth.sum(axis=0, keepdims=True)
        cumulative_total = cumulative.sum(axis=0, keepdims=True)
        relative_change = np.tanh(
            (growth - previous) / np.sqrt(previous + 1.0)
        )
        interval_share = growth / np.maximum(interval_total, 1.0)
        cumulative_share = cumulative / np.maximum(cumulative_total, 1.0)
        active = (growth > 0.0).astype(np.float32)
        prefix_seen = np.asarray(
            [community_id in prefix_communities for community_id in community_ids],
            dtype=np.float32,
        )[:, None]
        prefix_seen = np.repeat(prefix_seen, time_steps, axis=1)
        tail_only = 1.0 - prefix_seen
        normalized_time = np.broadcast_to(
            np.arange(1, time_steps + 1, dtype=np.float32)[None, :]
            / max(time_steps, 1),
            growth.shape,
        )
        features = np.stack(
            [
                np.log1p(growth),
                np.log1p(cumulative),
                relative_change,
                interval_share,
                cumulative_share,
                active,
                prefix_seen,
                tail_only,
                normalized_time,
            ],
            axis=-1,
        ).astype(np.float32, copy=False)
        return (
            torch.from_numpy(features),
            torch.tensor(community_ids, dtype=torch.long),
        )

    @staticmethod
    def _build_community_controls(
        node_counts,
        community_control_stats,
        tail_known_growth,
        virtual_growth,
        virtual_cross_edges,
        virtual_active_mask,
    ):
        """Build one shared seven-field control schema for real and virtual states."""
        time_steps = len(node_counts)
        full_growth = {}
        full_stats = {}
        cumulative = {}
        virtual_cumulative = 0.0
        virtual_cumulative_edges = 0.0
        virtual_last_edge_step = None

        for time_step in range(time_steps):
            retained = node_counts.get(time_step, {})
            tail_known = tail_known_growth.get(time_step, {})
            active_communities = set(retained)
            active_communities.update(
                community_id
                for community_id, value in tail_known.items()
                if float(value) > 0
            )
            growth_t = {}
            stats_t = {}
            source_stats = community_control_stats.get(time_step, {})

            for community_id in sorted(active_communities):
                growth = float(retained.get(community_id, 0.0)) + float(
                    tail_known.get(community_id, 0.0)
                )
                cumulative[community_id] = cumulative.get(community_id, 0.0) + growth
                growth_t[community_id] = growth
                source = list(source_stats.get(community_id, ()))
                if len(source) < 7:
                    source.extend([0.0] * (7 - len(source)))
                stats_t[community_id] = [
                    growth,
                    cumulative[community_id],
                    float(source[2]) + float(source[3]),
                    float(source[4]) + float(source[5]),
                    float(source[6]),
                    float(growth > 0),
                    0.0,  # real-community type
                ]

            if bool(virtual_active_mask[time_step]):
                growth = float(virtual_growth[time_step])
                delta_edges = float(virtual_cross_edges[time_step])
                virtual_cumulative += growth
                virtual_cumulative_edges += delta_edges
                if delta_edges > 0:
                    virtual_last_edge_step = time_step
                virtual_recency = (
                    float(np.exp(-(time_step - virtual_last_edge_step)))
                    if virtual_last_edge_step is not None
                    else 0.0
                )
                growth_t[-1] = growth
                stats_t[-1] = [
                    growth,
                    virtual_cumulative,
                    delta_edges,
                    virtual_cumulative_edges,
                    virtual_recency,
                    float(growth > 0),
                    1.0,  # virtual-community type
                ]

            full_growth[time_step] = growth_t
            full_stats[time_step] = stats_t

        return full_growth, full_stats

    def _build_processed_sample(
        self,
        data: Data,
        label: float,
        cascade_id,
        future,
        tail_metadata,
    ) -> dict:
        time_bins = get_time_bins(self.args, device=torch.device("cpu"))
        (
            community_events,
            node_counts,
            cascade_growth,
            community_control_stats,
        ) = extract_community_events_by_time(
            data,
            time_bins,
        )
        (
            tail_known_growth,
            tail_new_growth,
            tail_cross_edges,
            virtual_active_mask,
        ) = self._build_overflow_controls(
            tail_metadata,
            time_bins,
            data.com_id.detach().cpu().tolist(),
        )
        (
            full_community_growth,
            full_community_control_stats,
        ) = self._build_community_controls(
            node_counts,
            community_control_stats,
            tail_known_growth,
            tail_new_growth,
            tail_cross_edges,
            virtual_active_mask,
        )
        (
            macro_community_features,
            macro_community_ids,
        ) = self._build_macro_community_features(
            node_counts,
            tail_metadata,
            time_bins,
            data.com_id.detach().cpu().tolist(),
        )

        return {
            "community_events": community_events,
            "full_community_growth": full_community_growth,
            "community_control_stats": full_community_control_stats,
            "cascade_growth": cascade_growth,
            "label": torch.tensor([label], dtype=torch.float32),
            "cascade_id": cascade_id,
            "future_stage_labels": torch.tensor(future, dtype=torch.float32),
            "virtual_community_active_mask": virtual_active_mask,
            "observation_time_bins": time_bins,
            "macro_community_features": macro_community_features,
            "macro_community_ids": macro_community_ids,
            "observation_length": torch.tensor(
                int(data.node_time.numel()),
                dtype=torch.long,
            ),
        }

    def __len__(self):
        return len(self.preprocessed_data)

    def __getitem__(self, index):
        return self.preprocessed_data[index]


def get_time_bins(args, device):
    boundaries = make_uniform_boundaries(
        0.0,
        float(args.observation_time),
        int(args.interval_num),
    )
    return torch.tensor(boundaries, dtype=torch.float32, device=device)
