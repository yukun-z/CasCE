from __future__ import annotations

import argparse
import time
from typing import Optional


def build_parser(description: Optional[str] = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)

    data = parser.add_argument_group("data")
    data.add_argument("--data", choices=["twitter", "weibo", "aps"], default="twitter")
    data.add_argument("--observation_time", default="86400")
    data.add_argument("--prediction_time", default=None)
    data.add_argument("--interval_num", type=int, default=12)
    data.add_argument("--future_steps", type=int, default=8)
    data.add_argument("--max_seq", default="100")

    architecture = parser.add_argument_group("architecture")
    architecture.add_argument("--local_structure_dim", type=int, default=40)
    architecture.add_argument("--global_structure_dim", type=int, default=40)
    architecture.add_argument("--community_state_dim", type=int, default=None)
    architecture.add_argument("--cascade_gru_hidden_dim", type=int, default=128)
    architecture.add_argument("--event_hidden_dim", type=int, default=64)
    architecture.add_argument("--event_dropout", type=float, default=0.0)
    architecture.add_argument("--macro_community_hidden_dim", type=int, default=64)
    architecture.add_argument("--macro_community_dropout", type=float, default=0.0)
    architecture.add_argument("--event_control_micro_bins", type=int, default=3)
    architecture.add_argument("--cde_control_hidden_dim", type=int, default=32)
    architecture.add_argument("--cde_control_dim", type=int, default=16)
    architecture.add_argument("--cde_control_dropout", type=float, default=0.0)
    architecture.add_argument("--community_ode_steps", type=int, default=1)
    architecture.add_argument(
        "--community_ode_solver",
        choices=["dopri5", "manual_rk4"],
        default="dopri5",
    )
    architecture.add_argument("--community_ode_tol", type=float, default=1e-4)
    architecture.add_argument("--community_ode_dropout", type=float, default=0.0)
    architecture.add_argument("--cascade_scale_feature_dim", type=int, default=32)
    architecture.add_argument("--koopman_latent_dim", type=int, default=64)
    architecture.add_argument("--koopman_hidden_dim", type=int, default=128)
    architecture.add_argument("--koopman_feature_dim", type=int, default=32)
    architecture.add_argument("--koopman_num_operators", type=int, default=3)
    architecture.add_argument("--koopman_dropout", type=float, default=0.05)
    architecture.add_argument("--residual_correction_hidden_dim", type=int, default=64)
    architecture.add_argument("--residual_correction_max_delta", type=float, default=1.0)
    architecture.add_argument("--head_dropout", type=float, default=0.05)

    objective = parser.add_argument_group("objective")
    objective.add_argument("--aux_loss_weight", type=float, default=0.02)
    objective.add_argument("--future_stage_loss_weight", type=float, default=0.10)
    objective.add_argument("--future_cumulative_loss_weight", type=float, default=0.20)
    objective.add_argument("--community_growth_pack_weight", type=float, default=0.05)
    objective.add_argument(
        "--community_growth_pack_virtual_ratio", type=float, default=0.4
    )
    objective.add_argument(
        "--community_growth_pack_conservation_ratio", type=float, default=0.4
    )
    objective.add_argument(
        "--virtual_community_growth_positive_weight", type=float, default=2.0
    )

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--patience", type=int, default=10)
    training.add_argument("--batch_size", type=int, default=64)
    training.add_argument("--lr", type=float, default=1e-3)
    training.add_argument("--weight_decay", type=float, default=1e-4)
    training.add_argument("--grad_clip", type=float, default=5.0)
    training.add_argument(
        "--lr_scheduler", action=argparse.BooleanOptionalAction, default=True
    )
    training.add_argument("--lr_decay_factor", type=float, default=0.5)
    training.add_argument("--lr_scheduler_patience", type=int, default=3)
    training.add_argument("--min_lr", type=float, default=1e-5)
    training.add_argument("--seed", type=int, default=2025)
    training.add_argument("--cuda", default="cuda:0")
    training.add_argument("--no_progress", action="store_true")

    output = parser.add_argument_group("output")
    output.add_argument("--experiment_dir", default="runs")
    output.add_argument("--checkpoint_dir", default=None)
    output.add_argument("--experiment_id", default=None)
    output.add_argument("--resume", default=None)
    output.add_argument("--checkpoint", default=None)
    return parser


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.experiment_id is None:
        args.experiment_id = time.strftime("%m%d_%H%M%S")

    if args.prediction_time is None:
        args.prediction_time = {
            "twitter": "1296000",
            "weibo": "86400",
            "aps": "7305",
        }.get(args.data)
    if args.prediction_time is None:
        raise ValueError("--prediction_time is required for custom datasets")

    structural_dim = args.local_structure_dim + args.global_structure_dim
    args.event_embedding_dim = structural_dim
    if args.community_state_dim is None:
        args.community_state_dim = structural_dim
    if args.future_steps <= 0 or args.event_control_micro_bins <= 0:
        raise ValueError("future_steps and event_control_micro_bins must be positive")
    if float(args.prediction_time) <= float(args.observation_time):
        raise ValueError("--prediction_time must be greater than --observation_time")
    if args.macro_community_hidden_dim <= 0:
        raise ValueError("--macro_community_hidden_dim must be positive")
    if not 0.0 <= args.macro_community_dropout <= 1.0:
        raise ValueError("--macro_community_dropout must be in [0, 1]")

    weight = args.community_growth_pack_weight
    args.real_community_growth_weight = weight
    args.virtual_community_growth_weight = (
        weight * args.community_growth_pack_virtual_ratio
    )
    args.community_growth_conservation_weight = (
        weight * args.community_growth_pack_conservation_ratio
    )
    return args


def parse_args(description: Optional[str] = None) -> argparse.Namespace:
    return normalize_args(build_parser(description).parse_args())


def build_experiment_name(args: argparse.Namespace) -> str:
    return f"casce_interval{args.interval_num}"
