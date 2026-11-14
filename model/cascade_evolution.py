from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint as odeint_direct
from torch_geometric.utils import softmax as pyg_softmax

from model.community_control import CommunityControlGenerator
from model.future_dynamics import StableFutureDynamicsForecaster


@dataclass
class ModelOutput:
    prediction: torch.Tensor
    interval_prediction: torch.Tensor
    future_stage_prediction: torch.Tensor | None = None
    next_community_growth_prediction: torch.Tensor | None = None
    next_community_growth_index: list | None = None
    next_community_growth_target: torch.Tensor | None = None
    next_community_growth_virtual_mask: torch.Tensor | None = None
    community_growth_conservation_prediction: torch.Tensor | None = None
    community_growth_conservation_index: list | None = None


class MacroCommunityTrajectoryEncoder(nn.Module):
    """Encode full-observation community aggregates without tail node features."""

    input_dim = 9
    evidence_dim = 5

    def __init__(self, hidden_dim, output_dim, dropout=0.0):
        super().__init__()
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.gru = nn.GRU(
            input_size=self.input_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pool_score = nn.Sequential(
            nn.LayerNorm(output_dim),
            nn.Linear(output_dim, 1),
        )
        self.output_dim = int(output_dim)

    @staticmethod
    def build_batched_evidence_features(features_batch, time_steps, device):
        batch_size = len(features_batch)
        max_communities = max(
            (features.size(0) for features in features_batch),
            default=0,
        )
        if max_communities == 0:
            return torch.zeros(
                batch_size,
                time_steps,
                MacroCommunityTrajectoryEncoder.evidence_dim,
                device=device,
            )
        padded = torch.zeros(
            batch_size,
            max_communities,
            time_steps,
            MacroCommunityTrajectoryEncoder.input_dim,
            device=device,
        )
        valid = torch.zeros(
            batch_size,
            max_communities,
            1,
            dtype=torch.bool,
            device=device,
        )
        for sample_idx, features in enumerate(features_batch):
            count = features.size(0)
            if count:
                padded[sample_idx, :count] = features
                valid[sample_idx, :count] = True
        growth = torch.expm1(padded[..., 0]).clamp_min(0.0)
        growth = growth * valid
        interval_growth = growth.sum(dim=1)
        cumulative_growth = torch.cumsum(interval_growth, dim=1)
        tail_mask = padded[..., 7].clamp(0.0, 1.0)
        cumulative_tail = torch.cumsum(
            (growth * tail_mask).sum(dim=1),
            dim=1,
        )
        active_communities = (
            torch.cumsum(growth, dim=2) > 0.0
        ).to(growth.dtype).sum(dim=1)
        previous_growth = torch.cat(
            [
                interval_growth.new_zeros(batch_size, 1),
                interval_growth[:, :-1],
            ],
            dim=1,
        )
        size_evidence = (
            torch.log1p(cumulative_growth) / math.log1p(100.0)
        ).clamp(0.0, 2.0)
        tail_ratio = (
            cumulative_tail / cumulative_growth.clamp_min(1.0)
        ).clamp(0.0, 1.0)
        current_share = (
            interval_growth / cumulative_growth.clamp_min(1.0)
        ).clamp(0.0, 1.0)
        diversity = (
            torch.log1p(active_communities) / math.log1p(10.0)
        ).clamp(0.0, 2.0)
        acceleration = torch.tanh(
            (interval_growth - previous_growth)
            / torch.sqrt(previous_growth + 1.0)
        )
        return torch.stack(
            [
                size_evidence,
                tail_ratio,
                current_share,
                diversity,
                acceleration,
            ],
            dim=-1,
        )

    def forward(
        self,
        features_batch,
        time_steps,
        device,
    ):
        if features_batch is None:
            raise ValueError(
                "macro_community_features_batch is required"
            )
        prepared = []
        for features in features_batch:
            if torch.is_tensor(features):
                features = features.to(
                    device=device,
                    dtype=torch.float32,
                    non_blocking=True,
                )
            else:
                features = torch.as_tensor(
                    features,
                    dtype=torch.float32,
                    device=device,
                )
            if features.ndim != 3 or features.size(-1) != self.input_dim:
                raise ValueError(
                    "Macro-community features must have shape "
                    f"[communities, time_steps, {self.input_dim}]"
                )
            if features.size(1) != time_steps:
                raise ValueError(
                    "Macro-community time dimension does not match interval_num"
                )
            prepared.append(features)

        evidence_sequences = self.build_batched_evidence_features(
            prepared,
            time_steps,
            device,
        )

        output_dropout = self.output_proj[-1]
        use_batched_path = not (
            self.training and output_dropout.p > 0.0
        )
        pooled_sequences = []
        if use_batched_path:
            lengths = [features.size(0) for features in prepared]
            nonempty = [features for features in prepared if features.size(0) > 0]
            if nonempty:
                merged = torch.cat(nonempty, dim=0)
                encoded, _ = self.gru(self.input_norm(merged))
                encoded = self.output_proj(encoded)
                offset = 0
                for length in lengths:
                    if length == 0:
                        pooled_sequences.append(
                            torch.zeros(time_steps, self.output_dim, device=device)
                        )
                        continue
                    local_encoded = encoded[offset:offset + length]
                    weights = torch.softmax(
                        self.pool_score(local_encoded).squeeze(-1),
                        dim=0,
                    ).unsqueeze(-1)
                    pooled_sequences.append(
                        (local_encoded * weights).sum(dim=0)
                    )
                    offset += length
            else:
                pooled_sequences = [
                    torch.zeros(time_steps, self.output_dim, device=device)
                    for _ in prepared
                ]
        else:
            for features in prepared:
                if features.size(0) == 0:
                    pooled_sequences.append(
                        torch.zeros(time_steps, self.output_dim, device=device)
                    )
                    continue
                encoded, _ = self.gru(self.input_norm(features))
                encoded = self.output_proj(encoded)
                weights = torch.softmax(
                    self.pool_score(encoded).squeeze(-1),
                    dim=0,
                ).unsqueeze(-1)
                pooled_sequences.append((encoded * weights).sum(dim=0))
        pooled = torch.stack(pooled_sequences, dim=0)
        return pooled, evidence_sequences


class MultiHeadAttentionPooling(nn.Module):
    """Pool variable-size community embeddings into one cascade-time embedding."""

    def __init__(self, in_dim, head_dim, num_heads, dropout=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.total_head_dim = head_dim * num_heads

        self.q_proj = nn.Linear(in_dim, self.total_head_dim)
        self.k_proj = nn.Linear(in_dim, self.total_head_dim)
        self.v_proj = nn.Linear(in_dim, self.total_head_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(self.total_head_dim, in_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(in_dim)

    def forward(self, community_embeddings):
        if community_embeddings.size(0) == 0:
            return torch.zeros(self.in_dim, device=community_embeddings.device)

        query = self.q_proj(community_embeddings).view(
            -1,
            self.num_heads,
            self.head_dim,
        )
        key = self.k_proj(community_embeddings).view(
            -1,
            self.num_heads,
            self.head_dim,
        )
        value = self.v_proj(community_embeddings).view(
            -1,
            self.num_heads,
            self.head_dim,
        )

        scores = torch.einsum("nhd,mhd->hnm", query, key) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.einsum("hnm,mhd->nhd", attn_weights, value).mean(dim=0)
        fused = self.fusion_mlp(attn_output.flatten())

        return self.norm(fused + community_embeddings.mean(dim=0))

class TemporalAttentionPooling(nn.Module):
    """Pool cascade hidden states across observation intervals."""

    def __init__(self, in_dim, dropout=0.1):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 1),
        )

    def forward(self, sequence_embeddings):
        attn_scores = self.score(sequence_embeddings).squeeze(-1)
        attn_weights = F.softmax(attn_scores, dim=1).unsqueeze(-1)
        return torch.sum(sequence_embeddings * attn_weights, dim=1)


class GatedNodeFeatureEncoder(nn.Module):
    """Preserve local/global structure with independent feature-wise gates."""

    def __init__(
        self,
        local_dim,
        global_dim,
    ):
        super().__init__()
        self.output_dim = local_dim + global_dim
        self.local_norm = nn.LayerNorm(local_dim)
        self.global_norm = nn.LayerNorm(global_dim)
        self.local_gate = nn.Sequential(
            nn.Linear(local_dim, local_dim),
            nn.Sigmoid(),
        )
        self.global_gate = nn.Sequential(
            nn.Linear(global_dim, global_dim),
            nn.Sigmoid(),
        )
        self.output_norm = nn.LayerNorm(self.output_dim)

    def forward(
        self,
        local_structure_features,
        global_structure_features,
    ):
        local_state = self.local_norm(local_structure_features)
        global_state = self.global_norm(global_structure_features)
        structural_state = torch.cat(
            [
                self.local_gate(local_state) * local_state,
                self.global_gate(global_state) * global_state,
            ],
            dim=-1,
        )
        return self.output_norm(structural_state)


class CountRegressionHead(nn.Module):
    """Predict non-negative counts through log2(count + 1)."""

    def __init__(
        self,
        in_dim,
        hidden_dims,
        dropout=0.0,
        output_dim=1,
    ):
        super().__init__()

        layers = []
        prev_dim = in_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self.softplus = nn.Softplus()

    def forward(self, x):
        out = self.softplus(self.net(x))
        return torch.expm1(out * math.log(2.0))


class LogResidualCorrectionHead(nn.Module):
    """Apply a small trainable correction in log2(count + 1) space."""

    def __init__(
        self,
        in_dim,
        hidden_dim=64,
        dropout=0.0,
        max_delta=1.0,
    ):
        super().__init__()
        self.max_delta = float(max_delta)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        final_layer = self.net[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

    def forward(self, base_prediction, features):
        base_log = torch.log1p(base_prediction.clamp_min(0.0)) / math.log(2.0)
        residual = torch.tanh(self.net(features)).squeeze(-1) * self.max_delta
        corrected_log = (base_log + residual).clamp_min(0.0)
        return torch.expm1(corrected_log * math.log(2.0))


class CommunityControlledCDE(nn.Module):
    """Evolve community states with piecewise-linear control increments."""

    def __init__(
        self,
        state_dim,
        control_dim,
        ode_steps=1,
        ode_solver="dopri5",
        ode_tol=1e-4,
        dropout=0.0,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.control_dim = control_dim
        self.ode_steps = max(1, ode_steps)
        self.ode_solver = ode_solver
        self.ode_tol = ode_tol

        output_layer = nn.Linear(state_dim * 2, state_dim * control_dim)
        nn.init.xavier_uniform_(output_layer.weight, gain=0.01)
        nn.init.zeros_(output_layer.bias)
        self.vector_field = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, state_dim * 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            output_layer,
        )

    def cde_func(self, h, control_derivative):
        batch_size = h.size(0)
        vector_field = self.vector_field(h).view(
            batch_size,
            self.state_dim,
            self.control_dim,
        )
        return torch.bmm(vector_field, control_derivative.unsqueeze(-1)).squeeze(-1)

    def forward(self, states, dt, control_delta):
        if self.ode_solver != "manual_rk4":
            return self._forward_torchdiffeq(states, dt, control_delta)
        return self._forward_manual_rk4(states, dt, control_delta)

    def _forward_manual_rk4(self, states, dt, control_delta):
        step = dt / self.ode_steps
        control_derivative = control_delta / dt
        h = states
        for _ in range(self.ode_steps):
            k1 = self.cde_func(h, control_derivative)
            k2 = self.cde_func(h + 0.5 * step * k1, control_derivative)
            k3 = self.cde_func(h + 0.5 * step * k2, control_derivative)
            k4 = self.cde_func(h + step * k3, control_derivative)
            h = h + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return h

    def _forward_torchdiffeq(self, states, dt, control_delta):
        dt_value = float(dt.item()) if torch.is_tensor(dt) else float(dt)
        if dt_value <= 0.0:
            return states
        control_derivative = control_delta / dt_value
        time_grid = states.new_tensor([0.0, 1.0])
        func = _CommunityCDEFunc(self, dt_value)
        kwargs = {
            "rtol": self.ode_tol,
            "atol": self.ode_tol,
            "method": self.ode_solver,
        }
        solution = odeint_direct(
            func,
            (states, control_derivative),
            time_grid,
            **kwargs,
        )
        return solution[0][-1]


class _CommunityCDEFunc(nn.Module):
    def __init__(self, cde: CommunityControlledCDE, dt: float):
        super().__init__()
        self.cde = cde
        self.dt = dt

    def forward(self, t, state):
        h, control_derivative = state
        dh = self.cde.cde_func(h, control_derivative) * self.dt
        return dh, torch.zeros_like(control_derivative)


class CasCEModel(nn.Module):
    def __init__(
        self,
        args,
        num_time_steps,
        device,
    ):
        super().__init__()

        self.args = args
        self.num_time_steps = num_time_steps
        self.device = device
        self.cascade_gru_hidden_dim = args.cascade_gru_hidden_dim
        self.attn_heads_num = 4
        self.event_embedding_dim = args.event_embedding_dim
        self.community_state_dim = args.community_state_dim
        self.embedding_dim = self.community_state_dim
        self.community_dt = 1.0 / max(num_time_steps, 1)
        self.learned_control_stats_dim = 7
        self.community_control_dim = getattr(args, "cde_control_dim", 16)
        self.event_control_micro_bins = max(
            1,
            int(getattr(args, "event_control_micro_bins", 3)),
        )
        self.future_steps = getattr(args, "future_steps", 8)
        self.head_dropout = getattr(args, "head_dropout", 0.0)

        self.node_feature_encoder = GatedNodeFeatureEncoder(
            local_dim=getattr(args, "local_structure_dim", 40),
            global_dim=getattr(args, "global_structure_dim", 40),
        )
        if self.node_feature_encoder.output_dim != self.event_embedding_dim:
            raise ValueError(
                "Structural node encoder output does not match event_embedding_dim"
            )
        self.multihead_attn_pool = MultiHeadAttentionPooling(
            in_dim=self.embedding_dim,
            head_dim=16,
            num_heads=self.attn_heads_num,
        )
        self.next_community_growth_head = CountRegressionHead(
            self.community_state_dim,
            [max(self.community_state_dim, 32)],
            dropout=self.head_dropout,
        )
        cascade_input_dim = self.embedding_dim
        temporal_feature_dim = self.cascade_gru_hidden_dim * 2
        self.cascade_gru = nn.GRU(
            input_size=cascade_input_dim,
            hidden_size=temporal_feature_dim,
            batch_first=True,
        )
        self.temporal_attn_pool = TemporalAttentionPooling(temporal_feature_dim)
        self.cascade_scale_feature_dim = int(
            getattr(args, "cascade_scale_feature_dim", 32)
        )
        self.cascade_scale_encoder = nn.Sequential(
            nn.Linear(7, self.cascade_scale_feature_dim),
            nn.GELU(),
            nn.LayerNorm(self.cascade_scale_feature_dim),
        )
        base_final_feature_dim = (
            self.cascade_gru_hidden_dim * 2
            + self.cascade_scale_feature_dim
        )
        final_feature_dim = base_final_feature_dim + 11
        self.prediction_norm = nn.LayerNorm(final_feature_dim)
        self.cascade_output_layer = CountRegressionHead(
            final_feature_dim,
            [128, 64],
            dropout=self.head_dropout,
        )
        self.interval_output_layer = CountRegressionHead(
            self.cascade_gru_hidden_dim * 2,
            [128, 64],
            dropout=self.head_dropout,
        )
        self.community_state_ode = CommunityControlledCDE(
            self.community_state_dim,
            self.community_control_dim,
            ode_steps=getattr(args, "community_ode_steps", 1),
            ode_solver=getattr(args, "community_ode_solver", "dopri5"),
            ode_tol=getattr(args, "community_ode_tol", 1e-4),
            dropout=getattr(args, "community_ode_dropout", 0.0),
        )
        self.community_control = CommunityControlGenerator(
            state_dim=self.community_state_dim,
            control_dim=self.community_control_dim,
            stats_dim=self.learned_control_stats_dim,
            hidden_dim=getattr(args, "cde_control_hidden_dim", 32),
            dropout=getattr(args, "cde_control_dropout", 0.0),
        )
        koopman_feature_dim = getattr(args, "koopman_feature_dim", 32)
        self.koopman_future_encoder = nn.Sequential(
            nn.LayerNorm(self.future_steps),
            nn.Linear(self.future_steps, max(koopman_feature_dim * 2, 1)),
            nn.ReLU(),
            nn.Dropout(self.head_dropout),
            nn.Linear(max(koopman_feature_dim * 2, 1), koopman_feature_dim),
            nn.ReLU(),
        )
        self.koopman_feature_proj = nn.Linear(
            koopman_feature_dim,
            base_final_feature_dim,
        )
        self.koopman_fusion_gate = nn.Sequential(
            nn.LayerNorm(base_final_feature_dim + koopman_feature_dim),
            nn.Linear(
                base_final_feature_dim + koopman_feature_dim,
                base_final_feature_dim,
            ),
            nn.Sigmoid(),
        )
        self.future_dynamics = StableFutureDynamicsForecaster(
            state_dim=self.cascade_gru_hidden_dim * 2,
            latent_dim=getattr(args, "koopman_latent_dim", 64),
            context_dim=self.cascade_gru_hidden_dim * 2,
            future_steps=self.future_steps,
            num_operators=getattr(args, "koopman_num_operators", 4),
            hidden_dim=getattr(args, "koopman_hidden_dim", 128),
            dropout=getattr(args, "koopman_dropout", 0.0),
        )
        event_relation_dim = self.event_embedding_dim * 3 + 3
        event_hidden_dim = getattr(args, "event_hidden_dim", 64)
        self.event_control_encoder = nn.Sequential(
            nn.LayerNorm(event_relation_dim),
            nn.Linear(event_relation_dim, event_hidden_dim),
            nn.GELU(),
            nn.Dropout(getattr(args, "event_dropout", 0.0)),
            nn.Linear(event_hidden_dim, self.community_state_dim),
            nn.GELU(),
        )
        self.event_control_score = nn.Sequential(
            nn.LayerNorm(self.community_state_dim),
            nn.Linear(self.community_state_dim, 1),
        )
        self.residual_correction_head = LogResidualCorrectionHead(
            12 + final_feature_dim,
            hidden_dim=getattr(args, "residual_correction_hidden_dim", 64),
            dropout=self.head_dropout,
            max_delta=getattr(args, "residual_correction_max_delta", 1.0),
        )
        self.macro_community_encoder = MacroCommunityTrajectoryEncoder(
                hidden_dim=int(
                    getattr(args, "macro_community_hidden_dim", 64)
                ),
                output_dim=self.embedding_dim,
                dropout=float(
                    getattr(args, "macro_community_dropout", 0.0)
                ),
            )
        self.macro_community_fusion_gate = nn.Sequential(
                nn.LayerNorm(self.embedding_dim * 2),
                nn.Linear(self.embedding_dim * 2, self.embedding_dim),
                nn.Sigmoid(),
            )
        self.macro_community_adapter = nn.Linear(
                self.embedding_dim,
                self.embedding_dim,
            )
        nn.init.zeros_(self.macro_community_adapter.weight)
        nn.init.zeros_(self.macro_community_adapter.bias)
        evidence_hidden_dim = 16
        self.macro_community_evidence_gate = nn.Sequential(
                    nn.LayerNorm(
                        MacroCommunityTrajectoryEncoder.evidence_dim
                    ),
                    nn.Linear(
                        MacroCommunityTrajectoryEncoder.evidence_dim,
                        evidence_hidden_dim,
                    ),
                    nn.GELU(),
                    nn.Linear(evidence_hidden_dim, 1),
                    nn.Sigmoid(),
                )
        evidence_output = self.macro_community_evidence_gate[-2]
        with torch.no_grad():
            nn.init.zeros_(evidence_output.weight)
            evidence_output.bias.fill_(math.log(0.1 / 0.9))
        self.active_community_scale_adapter = nn.Linear(
            1,
            self.cascade_scale_feature_dim,
            bias=False,
        )
        nn.init.zeros_(self.active_community_scale_adapter.weight)

    def encode_event_features(self, event, parent=False):
        prefix = "parent_" if parent else ""
        local = event[f"{prefix}local_structure_features"].to(self.device)
        global_features = event[f"{prefix}global_structure_features"].to(self.device)
        return self.node_feature_encoder(
            local,
            global_features,
        )

    def move_event_batch_to_device(self, community_events_batch):
        if community_events_batch is None:
            return None
        moved_batch = []
        for sample_events in community_events_batch:
            moved_steps = {}
            for time_step, community_events in sample_events.items():
                moved_steps[time_step] = {
                    community_id: {
                        key: (
                            value.to(self.device, non_blocking=True)
                            if torch.is_tensor(value)
                            else value
                        )
                        for key, value in event.items()
                    }
                    for community_id, event in community_events.items()
                }
            moved_batch.append(moved_steps)
        return moved_batch

    def encode_event_control_summary(self, event):
        local = event["local_structure_features"]
        if local.numel() == 0:
            return torch.zeros(self.community_state_dim, device=self.device)
        child_features = self.encode_event_features(event)
        parent_features = self.encode_event_features(event, parent=True)
        edge_dt = event.get(
            "edge_dt",
            torch.zeros(local.size(0), 1, device=self.device),
        ).to(self.device)
        depth = event.get(
            "depth",
            torch.zeros(local.size(0), 1, device=self.device),
        ).to(self.device)
        event_time = event.get(
            "event_time",
            torch.zeros(local.size(0), 1, device=self.device),
        ).to(self.device)
        time_scale = max(float(self.args.observation_time), 1.0)
        scalars = torch.cat(
            [
                torch.log1p(edge_dt.clamp_min(0.0))
                / torch.log(edge_dt.new_tensor(time_scale + 1.0)),
                torch.log1p(depth.clamp_min(0.0)),
                event_time / time_scale,
            ],
            dim=-1,
        )
        relation = torch.cat(
            [
                child_features,
                parent_features,
                child_features - parent_features,
                scalars,
            ],
            dim=-1,
        )
        embeddings = self.event_control_encoder(relation)
        weights = torch.softmax(
            self.event_control_score(embeddings).squeeze(-1),
            dim=0,
        )
        return torch.sum(embeddings * weights.unsqueeze(-1), dim=0)

    def encode_event_control_summaries(self, events):
        """Encode one micro-bin's communities with shared dense kernels."""
        if not events:
            return []
        event_dropout = self.event_control_encoder[3]
        if self.training and event_dropout.p > 0.0:
            return [
                self.encode_event_control_summary(event)
                if event is not None
                else torch.zeros(self.community_state_dim, device=self.device)
                for event in events
            ]

        lengths = [
            0 if event is None else event["local_structure_features"].size(0)
            for event in events
        ]
        nonempty = [event for event, length in zip(events, lengths) if length > 0]
        if not nonempty:
            return [
                torch.zeros(self.community_state_dim, device=self.device)
                for _ in events
            ]

        def merged(key):
            return torch.cat([event[key] for event in nonempty], dim=0)

        child_features = self.node_feature_encoder(
            merged("local_structure_features"),
            merged("global_structure_features"),
        )
        parent_features = self.node_feature_encoder(
            merged("parent_local_structure_features"),
            merged("parent_global_structure_features"),
        )
        edge_dt = merged("edge_dt")
        depth = merged("depth")
        event_time = merged("event_time")
        time_scale = max(float(self.args.observation_time), 1.0)
        scalars = torch.cat(
            [
                torch.log1p(edge_dt.clamp_min(0.0))
                / torch.log(edge_dt.new_tensor(time_scale + 1.0)),
                torch.log1p(depth.clamp_min(0.0)),
                event_time / time_scale,
            ],
            dim=-1,
        )
        relation = torch.cat(
            [
                child_features,
                parent_features,
                child_features - parent_features,
                scalars,
            ],
            dim=-1,
        )
        embeddings = self.event_control_encoder(relation)
        scores = self.event_control_score(embeddings).squeeze(-1)
        nonempty_group_ids = [
            group_id
            for group_id, length in enumerate(lengths)
            if length > 0
        ]
        group_index = torch.repeat_interleave(
            torch.tensor(
                nonempty_group_ids,
                dtype=torch.long,
                device=self.device,
            ),
            torch.tensor(
                [length for length in lengths if length > 0],
                dtype=torch.long,
                device=self.device,
            ),
        )
        weights = pyg_softmax(
            scores,
            group_index,
            num_nodes=len(events),
        )
        pooled = embeddings.new_zeros(
            len(events),
            self.community_state_dim,
        )
        pooled.index_add_(
            0,
            group_index,
            embeddings * weights.unsqueeze(-1),
        )
        return list(pooled.unbind(dim=0))

    def build_micro_event_control_summaries(
        self,
        sample_meta,
        community_events_batch,
        time_step,
        observation_time_bins,
        micro_bins,
    ):
        if community_events_batch is None:
            return [None] * micro_bins
        events_by_micro = [[] for _ in range(micro_bins)]
        for meta in sample_meta:
            sample_idx = meta["sample_idx"]
            events_t = community_events_batch[sample_idx].get(time_step, {})
            interval_start = observation_time_bins[sample_idx, time_step]
            interval_end = observation_time_bins[sample_idx, time_step + 1]
            width = (interval_end - interval_start) / float(micro_bins)
            starts = interval_start + torch.arange(
                micro_bins,
                device=self.device,
                dtype=torch.float32,
            ) * width
            ends = starts + width
            for cid in meta["comm_ids"]:
                event = events_t.get(cid)
                if event is None or event["local_structure_features"].numel() == 0:
                    for micro_events in events_by_micro:
                        micro_events.append(None)
                    continue
                local = event["local_structure_features"]
                event_time = event.get(
                    "event_time",
                    torch.zeros(local.size(0), 1, device=self.device),
                ).squeeze(-1)
                masks = (
                    (event_time[:, None] >= starts[None, :])
                    & (event_time[:, None] < ends[None, :])
                )
                for micro_bin, micro_events in enumerate(events_by_micro):
                    mask = masks[:, micro_bin]
                    sliced = {
                        key: (
                            value[mask]
                            if torch.is_tensor(value)
                            and value.size(0) == local.size(0)
                            else value
                        )
                        for key, value in event.items()
                    }
                    micro_events.append(sliced)
        return [
            (
                torch.stack(
                    self.encode_event_control_summaries(events),
                    dim=0,
                )
                if events
                else None
            )
            for events in events_by_micro
        ]

    def build_batched_control_stats(
        self,
        sample_meta,
        community_control_stats,
        community_growth,
        time_step,
    ):
        values = []
        for meta in sample_meta:
            sample_idx = meta["sample_idx"]
            stats_t = (
                community_control_stats[sample_idx].get(time_step, {})
                if community_control_stats is not None
                else {}
            )
            growth_t = (
                community_growth[sample_idx].get(time_step, {})
                if community_growth is not None
                else {}
            )
            for cid in meta["comm_ids"]:
                stats = list(stats_t.get(cid, ()))
                if not stats:
                    growth = float(growth_t.get(cid, 0.0))
                    stats = [
                        growth,
                        growth,
                        0.0,
                        0.0,
                        0.0,
                        float(growth > 0),
                        float(cid == -1),
                    ]
                if len(stats) < self.learned_control_stats_dim:
                    stats.extend(
                        [0.0] * (self.learned_control_stats_dim - len(stats))
                    )
                current_growth = float(stats[0])
                stats[0] = 0.0
                if len(stats) > 1:
                    stats[1] = max(0.0, float(stats[1]) - current_growth)
                if len(stats) > 5:
                    stats[5] = 0.0
                values.append(stats[:self.learned_control_stats_dim])
        if not values:
            return None
        return torch.tensor(values, dtype=torch.float32, device=self.device)

    def build_batched_normalized_time(
        self,
        sample_meta,
        observation_time_bins,
        time_step,
        micro_bin=None,
        micro_bins=1,
    ):
        horizon = max(float(self.args.observation_time), 1.0)
        centers = []
        counts = []
        for meta in sample_meta:
            if observation_time_bins is None:
                center = (float(time_step) + 0.5) * self.community_dt
            else:
                sample_idx = meta["sample_idx"]
                start = observation_time_bins[sample_idx, time_step]
                end = observation_time_bins[sample_idx, time_step + 1]
                if micro_bin is not None:
                    width = (end - start) / float(micro_bins)
                    start = start + float(micro_bin) * width
                    end = start + width
                center = ((start + end) * 0.5 / horizon).clamp(0.0, 1.0)
            centers.append(center)
            counts.append(len(meta["comm_ids"]))
        if not centers or sum(counts) == 0:
            return None
        centers = torch.stack(
            [torch.as_tensor(value, dtype=torch.float32, device=self.device) for value in centers]
        )
        repeats = torch.tensor(counts, dtype=torch.long, device=self.device)
        return torch.repeat_interleave(centers, repeats).view(-1, 1)

    def evolve_community_states(
        self,
        community_states,
        community_growth=None,
        time_step=None,
        community_control_stats=None,
        community_events_batch=None,
        observation_time_bins=None,
    ):
        state_tensor, sample_meta = self.collect_active_community_states(community_states)
        if state_tensor is None:
            return None, sample_meta
        stats = self.build_batched_control_stats(
            sample_meta,
            community_control_stats,
            community_growth,
            time_step,
        )
        evolved_states = state_tensor
        micro_dt = self.community_dt / float(self.event_control_micro_bins)
        micro_event_summaries = self.build_micro_event_control_summaries(
            sample_meta,
            community_events_batch,
            time_step,
            observation_time_bins,
            self.event_control_micro_bins,
        )
        for micro_bin in range(self.event_control_micro_bins):
            event_summary = micro_event_summaries[micro_bin]
            normalized_time = self.build_batched_normalized_time(
                sample_meta,
                observation_time_bins,
                time_step,
                micro_bin=micro_bin,
                micro_bins=self.event_control_micro_bins,
            )
            control_delta = self.community_control(
                evolved_states,
                stats,
                normalized_time,
                event_summary=event_summary,
                dt=micro_dt,
            )
            evolved_states = self.community_state_ode(
                evolved_states,
                micro_dt,
                control_delta,
            )
        for meta in sample_meta:
            sample_idx = meta["sample_idx"]
            for local_idx, cid in enumerate(meta["comm_ids"]):
                community_states[sample_idx][cid] = evolved_states[meta["start"] + local_idx]
        return evolved_states, sample_meta

    def collect_active_community_states(self, community_states):
        sample_meta = []
        state_tensors = []
        offset = 0

        for sample_idx, states in enumerate(community_states):
            comm_ids = sorted(states.keys())
            num_comms = len(comm_ids)
            if num_comms > 0:
                state_tensors.append(
                    torch.stack([states[cid] for cid in comm_ids], dim=0)
                )
            sample_meta.append(
                {
                    "sample_idx": sample_idx,
                    "comm_ids": comm_ids,
                    "start": offset,
                    "end": offset + num_comms,
                }
            )
            offset += num_comms

        if not state_tensors:
            return None, sample_meta

        return torch.cat(state_tensors, dim=0), sample_meta

    def normalize_observation_time_bins(self, observation_time_bins, batch_size):
        horizon = max(float(self.args.observation_time), 1.0)
        if observation_time_bins is None:
            bins = torch.linspace(
                0.0,
                horizon,
                steps=self.num_time_steps + 1,
                device=self.device,
            )
            return bins.unsqueeze(0).expand(batch_size, -1)

        bins = observation_time_bins.to(
            device=self.device,
            dtype=torch.float32,
            non_blocking=True,
        )
        if bins.ndim == 1:
            bins = bins.unsqueeze(0).expand(batch_size, -1)
        expected_shape = (batch_size, self.num_time_steps + 1)
        if tuple(bins.shape) != expected_shape:
            raise ValueError(
                "observation_time_bins must have shape "
                f"{expected_shape}, got {tuple(bins.shape)}"
            )
        return bins

    def build_temporal_summary(self, cascade_out, hidden):
        return self.temporal_attn_pool(cascade_out)

    def build_cascade_scale_features(self, community_growth):
        values = []
        for sample_growth in community_growth:
            interval_growth = [
                sum(float(value) for value in sample_growth[t].values())
                for t in range(self.num_time_steps)
            ]
            total_growth = sum(interval_growth)
            mean_growth = total_growth / max(self.num_time_steps, 1)
            max_growth = max(interval_growth, default=0.0)
            last_growth = interval_growth[-1] if interval_growth else 0.0
            late_growth = sum(
                interval_growth[self.num_time_steps // 2:]
            )
            virtual_growth = sum(
                float(sample_growth[t].get(-1, 0.0))
                for t in range(self.num_time_steps)
            )
            denominator = max(total_growth, 1.0)
            values.append(
                [
                    math.log1p(total_growth),
                    math.log1p(mean_growth),
                    math.log1p(max_growth),
                    math.log1p(last_growth),
                    late_growth / denominator,
                    virtual_growth / denominator,
                    float(total_growth > 100.0),
                ]
            )
        return torch.tensor(values, dtype=torch.float32, device=self.device)

    def build_active_community_scale_feature(self, community_growth):
        values = []
        for sample_growth in community_growth:
            active_communities = {
                int(community_id)
                for time_growth in sample_growth.values()
                for community_id, value in time_growth.items()
                if float(value) > 0.0
            }
            values.append([math.log1p(len(active_communities))])
        return torch.tensor(values, dtype=torch.float32, device=self.device)

    def build_future_stage_summary(self, stage_predictions, batch_size):
        if stage_predictions is None:
            return torch.zeros(batch_size, 4, device=self.device)
        stage = stage_predictions.clamp_min(0.0)
        return torch.stack(
            [
                torch.log1p(stage.sum(dim=1)),
                torch.log1p(stage.mean(dim=1)),
                torch.log1p(stage.max(dim=1).values),
                torch.log1p(stage[:, -1]),
            ],
            dim=-1,
        )

    def build_observed_growth_summary(self, scale_raw_features):
        return scale_raw_features

    def apply_residual_correction(
        self,
        base_prediction,
        final_features,
        stage_predictions,
        scale_raw_features,
    ):
        batch_size = base_prediction.size(0)
        base_log = (
            torch.log1p(base_prediction.clamp_min(0.0)) / math.log(2.0)
        ).unsqueeze(-1)
        pieces = [
            base_log,
            self.build_future_stage_summary(stage_predictions, batch_size),
            scale_raw_features,
        ]
        pieces.insert(0, final_features)
        residual_features = torch.cat(pieces, dim=-1)
        return self.residual_correction_head(base_prediction, residual_features)

    def forward(
        self,
        community_events_batch,
        community_growth,
        community_control_stats=None,
        observation_time_bins=None,
        virtual_community_active_mask=None,
        macro_community_features_batch=None,
        cascade_scale_features=None,
        active_community_scale_features=None,
    ):
        batch_size = len(community_events_batch)
        community_events_batch = self.move_event_batch_to_device(
            community_events_batch
        )
        if virtual_community_active_mask is None:
            virtual_community_active_mask = torch.zeros(
                batch_size,
                self.num_time_steps,
                dtype=torch.bool,
            )
        else:
            virtual_community_active_mask = virtual_community_active_mask.to(
                device="cpu",
                dtype=torch.bool,
            )
        cascade_embeds_over_time = [[] for _ in range(batch_size)]
        community_states = [dict() for _ in range(batch_size)]
        next_growth_predictions = []
        next_growth_index = []
        next_growth_targets = []
        next_growth_virtual_mask = []
        normalized_observation_bins = self.normalize_observation_time_bins(
            observation_time_bins,
            batch_size,
        )

        for time_step in range(self.num_time_steps):
            for sample_idx in range(batch_size):
                growth_t = community_growth[sample_idx].get(time_step, {})
                for community_id in growth_t:
                    if community_id == -1 and not bool(
                        virtual_community_active_mask[sample_idx, time_step]
                    ):
                        continue
                    if community_id not in community_states[sample_idx]:
                        community_states[sample_idx][community_id] = torch.zeros(
                            self.community_state_dim,
                            device=self.device,
                        )

            # Events enter as within-interval controls for continuous evolution.
            state_tensor, sample_meta = self.evolve_community_states(
                community_states,
                community_growth=community_growth,
                time_step=time_step,
                community_control_stats=community_control_stats,
                community_events_batch=community_events_batch,
                observation_time_bins=normalized_observation_bins,
            )

            if state_tensor is not None:
                predicted_current = self.next_community_growth_head(
                    state_tensor
                ).squeeze(-1)
                next_growth_predictions.append(predicted_current)
                for meta in sample_meta:
                    for community_id in meta["comm_ids"]:
                        sample_idx = meta["sample_idx"]
                        next_growth_index.append(
                            (sample_idx, time_step, int(community_id))
                        )
                        next_growth_targets.append(
                            float(
                                community_growth[sample_idx]
                                .get(time_step, {})
                                .get(community_id, 0.0)
                            )
                        )
                        next_growth_virtual_mask.append(community_id == -1)

            if state_tensor is None:
                for sample_idx in range(batch_size):
                    cascade_embeds_over_time[sample_idx].append(
                        torch.zeros(self.embedding_dim, device=self.device)
                    )
                continue

            h_comm = state_tensor

            for meta in sample_meta:
                sample_idx = meta["sample_idx"]
                comm_ids = meta["comm_ids"]
                start, end = meta["start"], meta["end"]
                if not comm_ids:
                    cascade_embeds_over_time[sample_idx].append(
                        torch.zeros(self.embedding_dim, device=self.device)
                    )
                    continue

                h_comm_sample = h_comm[start:end]
                cascade_embeds_over_time[sample_idx].append(
                    self.multihead_attn_pool(h_comm_sample)
                )

        next_community_growth_prediction = (
            torch.cat(next_growth_predictions)
            if next_growth_predictions
            else torch.empty(0, device=self.device)
        )
        next_community_growth_target = next_community_growth_prediction.new_tensor(
            next_growth_targets
        )
        next_community_growth_virtual_mask = torch.tensor(
            next_growth_virtual_mask,
            dtype=torch.bool,
            device=self.device,
        )

        cascade_embeds = torch.stack(
            [torch.stack(seq, dim=0) for seq in cascade_embeds_over_time],
            dim=0,
        )
        macro_sequence, macro_evidence = self.macro_community_encoder(
            macro_community_features_batch,
            self.num_time_steps,
            self.device,
        )
        macro_community_fusion_gate = self.macro_community_fusion_gate(
            torch.cat([cascade_embeds, macro_sequence], dim=-1)
        )
        macro_community_evidence_gate = self.macro_community_evidence_gate(
            macro_evidence
        )
        macro_community_fusion_gate = (
            macro_community_fusion_gate * macro_community_evidence_gate
        )
        cascade_embeds = cascade_embeds + (
            macro_community_fusion_gate
            * self.macro_community_adapter(macro_sequence)
        )
        cascade_out, hidden = self.cascade_gru(cascade_embeds)
        koopman_observed_states = cascade_out
        interval_prediction = self.interval_output_layer(cascade_out).squeeze(-1)
        temporal_summary = self.build_temporal_summary(cascade_out, hidden)
        observation_dt = self.community_dt
        observation_horizon = max(float(self.args.observation_time), 1.0)
        prediction_time = float(
            getattr(self.args, "prediction_time", observation_horizon)
        )
        prediction_horizon = max(
            prediction_time - observation_horizon,
            0.0,
        )
        prediction_dt = (
            prediction_horizon / observation_horizon / max(self.future_steps, 1)
        )
        stage_predictions = self.future_dynamics(
            koopman_observed_states,
            temporal_summary,
            observation_dt=observation_dt,
            prediction_dt=prediction_dt,
        )

        if cascade_scale_features is None:
            scale_raw_features = self.build_cascade_scale_features(community_growth)
        else:
            scale_raw_features = cascade_scale_features.to(
                device=self.device,
                dtype=torch.float32,
                non_blocking=True,
            )
        scale_features = self.cascade_scale_encoder(scale_raw_features)
        if active_community_scale_features is None:
            active_community_feature = self.build_active_community_scale_feature(
                community_growth
            )
        else:
            active_community_feature = active_community_scale_features.to(
                device=self.device,
                dtype=torch.float32,
                non_blocking=True,
            )
        scale_features = scale_features + self.active_community_scale_adapter(
            active_community_feature
        )
        final_out = torch.cat([temporal_summary, scale_features], dim=-1)
        detached_stage_predictions = stage_predictions.detach()
        stage_features = torch.log1p(detached_stage_predictions.clamp_min(0.0))
        future_feature = self.koopman_future_encoder(stage_features)
        future_delta = self.koopman_feature_proj(future_feature)
        fusion_gate = self.koopman_fusion_gate(
            torch.cat([final_out, future_feature], dim=-1)
        )
        final_out = final_out + fusion_gate * future_delta
        stage_summary = self.build_future_stage_summary(
            detached_stage_predictions,
            batch_size,
        )
        growth_summary = self.build_observed_growth_summary(scale_raw_features)
        final_out = torch.cat(
            [final_out, growth_summary, stage_summary],
            dim=-1,
        )
        final_out = self.prediction_norm(final_out)
        base_prediction = self.cascade_output_layer(final_out).squeeze(-1)
        direct_prediction = self.apply_residual_correction(
            base_prediction,
            final_out,
            stage_predictions,
            scale_raw_features,
        )

        return ModelOutput(
            prediction=direct_prediction,
            interval_prediction=interval_prediction,
            future_stage_prediction=stage_predictions,
            next_community_growth_prediction=next_community_growth_prediction,
            next_community_growth_index=next_growth_index,
            next_community_growth_target=next_community_growth_target,
            next_community_growth_virtual_mask=(
                next_community_growth_virtual_mask
            ),
            community_growth_conservation_prediction=next_community_growth_prediction,
            community_growth_conservation_index=next_growth_index,
        )
