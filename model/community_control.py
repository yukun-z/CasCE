from __future__ import annotations

import math

import torch
import torch.nn as nn


class CommunityControlGenerator(nn.Module):
    """Generate CDE controls from community statistics and event summaries."""

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        stats_dim: int = 7,
        hidden_dim: int = 32,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.count_stats_dim = min(4, stats_dim)
        self.stats_encoder = nn.Sequential(
            nn.Linear(stats_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.event_control_gate = nn.Sequential(
            nn.LayerNorm(state_dim * 2),
            nn.Linear(state_dim * 2, state_dim),
            nn.Sigmoid(),
        )
        self.control_encoder = nn.Sequential(
            nn.LayerNorm(state_dim * 3 + 3),
            nn.Linear(state_dim * 3 + 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, control_dim),
            nn.Tanh(),
        )
        self.control_scale = nn.Parameter(
            torch.tensor(math.log(math.expm1(0.1)))
        )

    def forward(
        self,
        states: torch.Tensor,
        stats: torch.Tensor,
        normalized_time: torch.Tensor,
        event_summary: torch.Tensor | None = None,
        dt: float = 1.0,
    ) -> torch.Tensor:
        # Keep the zero graph slots: removing them changes LayerNorm and the
        # trained projection even though graph-message control is disabled.
        graph_message = states.new_zeros(states.shape)
        graph_activity = states.new_zeros(states.size(0), 1)
        count_stats = torch.log1p(
            stats[:, : self.count_stats_dim].clamp_min(0.0)
        )
        bounded_stats = stats[:, self.count_stats_dim :].clamp(0.0, 1.0)
        stats_embedding = self.stats_encoder(
            torch.cat([count_stats, bounded_stats], dim=-1)
        )
        if event_summary is not None:
            gate = self.event_control_gate(
                torch.cat([states, stats_embedding], dim=-1)
            )
            stats_embedding = stats_embedding + gate * event_summary

        time_features = torch.cat(
            [normalized_time, torch.sin(normalized_time * math.pi)],
            dim=-1,
        )
        velocity = self.control_encoder(
            torch.cat(
                [
                    states,
                    graph_message,
                    stats_embedding,
                    graph_activity,
                    time_features,
                ],
                dim=-1,
            )
        )
        return velocity * torch.nn.functional.softplus(
            self.control_scale
        ) * float(dt)
