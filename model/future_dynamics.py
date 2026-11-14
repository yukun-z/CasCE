from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class StableFutureDynamicsForecaster(nn.Module):
    """Cascade-specific stable Koopman rollout from a learned operator basis."""

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        context_dim: int,
        future_steps: int,
        num_operators: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.future_steps = future_steps
        self.num_operators = num_operators

        self.state_encoder = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        # Retain the parameter layout and initialization order of the model
        # used for the reported experiments. This decoder has no loss/output.
        self.state_decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.operator_selector = nn.Sequential(
            nn.LayerNorm(context_dim),
            nn.Linear(context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_operators),
        )
        self.operator_raw = nn.Parameter(
            torch.randn(num_operators, latent_dim, latent_dim) / math.sqrt(latent_dim)
        )
        self.operator_decay = nn.Parameter(torch.zeros(num_operators, latent_dim))
        self.stage_decoder = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def stable_generators(self) -> torch.Tensor:
        skew = self.operator_raw - self.operator_raw.transpose(-1, -2)
        decay = torch.diag_embed(F.softplus(self.operator_decay) + 1e-4)
        return skew - decay

    def compose_operator(
        self,
        context: torch.Tensor,
        dt: float | torch.Tensor,
        max_step: float | None = None,
    ) -> torch.Tensor:
        weights = F.softmax(self.operator_selector(context), dim=-1)
        generators = self.stable_generators()
        generator = torch.einsum("bm,mij->bij", weights, generators)
        identity = torch.eye(
            self.latent_dim,
            dtype=generator.dtype,
            device=generator.device,
        ).unsqueeze(0).expand(generator.size(0), -1, -1)

        if torch.is_tensor(dt):
            dt_tensor = dt.to(device=generator.device, dtype=generator.dtype)
        else:
            dt_tensor = torch.tensor(dt, dtype=generator.dtype, device=generator.device)
        if torch.is_tensor(max_step):
            max_step_value = float(max_step.detach().abs().max().item())
        else:
            max_step_value = max_step

        if dt_tensor.ndim == 0:
            duration = abs(float(dt_tensor.item()))
            if max_step_value is None or max_step_value <= 0:
                num_substeps = 1
            else:
                num_substeps = max(1, math.ceil(duration / float(max_step_value)))
            substep = dt_tensor / num_substeps
        else:
            if dt_tensor.ndim != 1 or dt_tensor.size(0) != generator.size(0):
                raise ValueError(
                    "Tensor dt must have shape [batch_size] for compose_operator"
                )
            duration = float(dt_tensor.abs().max().item())
            if max_step_value is None or max_step_value <= 0:
                num_substeps = 1
            else:
                num_substeps = max(1, math.ceil(duration / float(max_step_value)))
            substep = (dt_tensor / num_substeps).view(-1, 1, 1)

        if max_step_value is None or max_step_value <= 0:
            num_substeps = 1

        # Compose short Cayley steps instead of applying one very large step.
        # This keeps observation and forecast discretization on the same scale.
        half_step = 0.5 * substep * generator
        sub_transition = torch.linalg.solve(
            identity - half_step,
            identity + half_step,
        )
        transition = identity
        for _ in range(num_substeps):
            transition = torch.bmm(sub_transition, transition)
        return transition

    def decode_counts(self, latent_states: torch.Tensor) -> torch.Tensor:
        output = F.softplus(self.stage_decoder(latent_states)).squeeze(-1)
        return torch.expm1(output * math.log(2.0))

    def consume_observation_selector_dropout(
        self,
        context: torch.Tensor,
        num_calls: int,
    ) -> None:
        """Preserve the training RNG stream of the observation transitions."""
        selector_dropout = self.operator_selector[3]
        if not self.training or selector_dropout.p <= 0.0:
            return
        scratch = context.new_empty(
            context.size(0),
            self.operator_selector[1].out_features,
        )
        for _ in range(num_calls):
            selector_dropout(scratch)

    def forward(
        self,
        observed_states: torch.Tensor,
        context: torch.Tensor,
        observation_dt: float | torch.Tensor,
        prediction_dt: float,
    ) -> torch.Tensor:
        latent_observed = self.state_encoder(observed_states)
        if torch.is_tensor(observation_dt):
            observation_dt = observation_dt.to(
                device=latent_observed.device,
                dtype=latent_observed.dtype,
            )
            if observation_dt.ndim == 1:
                observation_dt = observation_dt.unsqueeze(0).expand(
                    latent_observed.size(0),
                    -1,
                )
            if observation_dt.shape != latent_observed[:, 1:, 0].shape:
                raise ValueError(
                    "observation_dt tensor must have shape [batch_size, time_steps - 1]"
                )
            observation_selector_calls = observation_dt.size(1)
        else:
            observation_selector_calls = 1

        self.consume_observation_selector_dropout(
            context,
            observation_selector_calls,
        )

        transition_future = self.compose_operator(
            context,
            prediction_dt,
            max_step=observation_dt,
        )
        latent = latent_observed[:, -1]
        future_latents = []
        for _ in range(self.future_steps):
            latent = torch.bmm(transition_future, latent.unsqueeze(-1)).squeeze(-1)
            future_latents.append(latent)
        future_latents = torch.stack(future_latents, dim=1)
        stage_predictions = self.decode_counts(future_latents)

        return stage_predictions
