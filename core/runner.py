from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from setproctitle import setproctitle
from tqdm import tqdm

from core.data import build_data_bundle
from core.paths import build_run_paths, resolve_path
from model.builder import build_model
from model.early_stopping import EarlyStopping
from utils.util1 import MSLELoss, get_logger, mape, msle, set_seed


MSLE_LOSS = MSLELoss()


@dataclass(frozen=True)
class Metrics:
    msle: float
    mape: float

    @property
    def result_name(self) -> str:
        return f"MSLE:{self.msle:.4f}_MAPE:{self.mape:.4f}"


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    main: torch.Tensor
    interval: torch.Tensor
    future_stage: torch.Tensor
    future_cumulative: torch.Tensor
    community_growth_pack: torch.Tensor


def select_device(args) -> torch.device:
    return torch.device(args.cuda if torch.cuda.is_available() else "cpu")


def forward_batch(model, batch, device):
    labels = batch["labels"].to(device, non_blocking=True)
    output = model(
        batch["community_events_batch"],
        batch["community_growth_batch"],
        community_control_stats=batch.get("community_control_stats_batch"),
        observation_time_bins=batch.get("observation_time_bins"),
        virtual_community_active_mask=batch.get(
            "virtual_community_active_mask"
        ),
        macro_community_features_batch=batch.get(
            "macro_community_features_batch"
        ),
        cascade_scale_features=batch.get("cascade_scale_features"),
        active_community_scale_features=batch.get(
            "active_community_scale_features"
        ),
    )
    future_stage_labels = batch["future_stage_labels"].to(
        device,
        non_blocking=True,
    )
    return labels, output, future_stage_labels


def next_community_growth_objectives(
    args,
    output,
    community_growth,
    zero,
):
    predictions = output.next_community_growth_prediction
    prediction_index = output.next_community_growth_index
    if (
        predictions is None
        or prediction_index is None
        or predictions.numel() == 0
    ):
        return zero, zero
    targets = output.next_community_growth_target
    virtual_mask = output.next_community_growth_virtual_mask
    if targets is None or virtual_mask is None:
        targets = predictions.new_tensor(
            [
                float(
                    community_growth[sample_idx]
                    .get(time_step, {})
                    .get(community_id, 0.0)
                )
                for sample_idx, time_step, community_id in prediction_index
            ]
        )
        virtual_mask = predictions.new_tensor(
            [
                community_id == -1
                for _, _, community_id in prediction_index
            ],
            dtype=torch.bool,
        )
    real_mask = ~virtual_mask
    real_loss = (
        MSLE_LOSS(predictions[real_mask], targets[real_mask])
        if real_mask.any()
        else zero
    )
    if virtual_mask.any():
        virtual_predictions = predictions[virtual_mask]
        virtual_targets = targets[virtual_mask]
        errors = (
            torch.log2(virtual_predictions + 1.0)
            - torch.log2(virtual_targets + 1.0)
        ).pow(2)
        positive_weight = float(
            getattr(
                args,
                "virtual_community_growth_positive_weight",
                3.0,
            )
        )
        weights = torch.where(
            virtual_targets > 0,
            errors.new_full(errors.shape, positive_weight),
            errors.new_ones(errors.shape),
        )
        virtual_loss = (errors * weights).sum() / weights.sum().clamp_min(1.0)
    else:
        virtual_loss = zero
    return real_loss, virtual_loss


def community_growth_conservation_objective(
    output,
    interval_growth_targets,
    zero,
):
    predictions = output.community_growth_conservation_prediction
    prediction_index = output.community_growth_conservation_index
    if (
        predictions is None
        or prediction_index is None
        or predictions.numel() == 0
    ):
        return zero
    sums = {}
    for pred_idx, (sample_idx, time_step, _community_id) in enumerate(prediction_index):
        key = (int(sample_idx), int(time_step))
        sums[key] = sums.get(key, predictions.new_zeros(())) + predictions[pred_idx]
    pred_values = []
    target_values = []
    for (sample_idx, time_step), value in sorted(sums.items()):
        pred_values.append(value)
        target_values.append(interval_growth_targets[sample_idx, time_step])
    if not pred_values:
        return zero
    return MSLE_LOSS(
        torch.stack(pred_values, dim=0),
        torch.stack(target_values, dim=0),
    )


def main_msle_objective(args, predictions, labels):
    return MSLE_LOSS(predictions, labels)


def compute_joint_loss(
    args,
    output,
    labels,
    community_nodes,
    interval_growth,
    future_stage_labels,
) -> LossBreakdown:
    main_loss = main_msle_objective(args, output.prediction, labels)
    zero = main_loss.new_zeros(())
    interval_loss = zero
    future_stage_loss = zero
    future_cumulative_loss = zero
    batch_size, time_steps = output.interval_prediction.shape
    if torch.is_tensor(interval_growth):
        inter_growth = interval_growth.to(
            device=output.interval_prediction.device,
            dtype=output.interval_prediction.dtype,
        )
    else:
        inter_growth = output.interval_prediction.new_tensor(
            [
                [interval_growth[b][t] for t in range(time_steps)]
                for b in range(batch_size)
            ]
        )
    if (
        getattr(args, "real_community_growth_weight", 0.0) > 0.0
        or getattr(args, "virtual_community_growth_weight", 0.0) > 0.0
    ):
        (
            real_community_growth_loss,
            virtual_community_growth_loss,
        ) = next_community_growth_objectives(
            args,
            output,
            community_nodes,
            zero,
        )
    else:
        real_community_growth_loss = zero
        virtual_community_growth_loss = zero
    if getattr(args, "community_growth_conservation_weight", 0.0) > 0.0:
        community_growth_conservation_loss = community_growth_conservation_objective(
            output,
            inter_growth,
            zero,
        )
    else:
        community_growth_conservation_loss = zero

    if getattr(args, "aux_loss_weight", 0.0) > 0.0:
        interval_loss = MSLE_LOSS(output.interval_prediction, inter_growth)

    if output.future_stage_prediction is not None:
        if getattr(args, "future_stage_loss_weight", 0.0) > 0.0:
            future_stage_loss = MSLE_LOSS(
                output.future_stage_prediction,
                future_stage_labels,
            )
        if getattr(args, "future_cumulative_loss_weight", 0.0) > 0.0:
            future_cumulative_loss = MSLE_LOSS(
                torch.cumsum(
                    output.future_stage_prediction, dim=1
                ),
                torch.cumsum(future_stage_labels, dim=1),
            )
    community_growth_pack_loss = (
        real_community_growth_loss
        + float(getattr(args, "community_growth_pack_virtual_ratio", 0.4))
        * virtual_community_growth_loss
        + float(getattr(args, "community_growth_pack_conservation_ratio", 0.4))
        * community_growth_conservation_loss
    )
    total_loss = (
        main_loss
        + args.aux_loss_weight * interval_loss
        + args.future_stage_loss_weight * future_stage_loss
        + args.future_cumulative_loss_weight * future_cumulative_loss
        + getattr(args, "real_community_growth_weight", 0.0)
        * real_community_growth_loss
        + getattr(args, "virtual_community_growth_weight", 0.0)
        * virtual_community_growth_loss
        + getattr(args, "community_growth_conservation_weight", 0.0)
        * community_growth_conservation_loss
    )
    return LossBreakdown(
        total=total_loss,
        main=main_loss,
        interval=interval_loss,
        future_stage=future_stage_loss,
        future_cumulative=future_cumulative_loss,
        community_growth_pack=community_growth_pack_loss,
    )


def evaluate_metrics(model, loader, device) -> Metrics:
    model.eval()
    pred_values = []
    label_values = []

    with torch.inference_mode():
        for batch in loader:
            labels, output, _ = forward_batch(model, batch, device)
            pred_values.extend(output.prediction.detach().cpu().reshape(-1).tolist())
            label_values.extend(labels.detach().cpu().reshape(-1).tolist())

    pred_array = np.array(pred_values).reshape(-1, 1)
    label_array = np.array(label_values).reshape(-1, 1)
    return Metrics(
        msle=float(msle(pred_array, label_array)),
        mape=float(mape(pred_array, label_array)),
    )


def close_logger(logger) -> None:
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def write_run_summary(paths, args, metrics: Metrics, mode: str, checkpoint_path: Path | None = None) -> None:
    checkpoint = checkpoint_path if checkpoint_path is not None else paths.checkpoint
    payload = {
        "mode": mode,
        "experiment_id": args.experiment_id,
        "result_name": metrics.result_name,
        "metrics": {
            "msle": metrics.msle,
            "mape": metrics.mape,
        },
        "checkpoint": str(checkpoint),
        "log_file": str(paths.log_file),
        "args": vars(args),
    }
    paths.metrics_file.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    paths.result_file.write_text(
        "\n".join(
            [
                f"mode: {mode}",
                f"experiment_id: {args.experiment_id}",
                f"result: {metrics.result_name}",
                f"msle: {metrics.msle:.6f}",
                f"mape: {metrics.mape:.6f}",
                f"checkpoint: {checkpoint}",
                f"log_file: {paths.log_file}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def finalize_run(logger, paths, args, metrics: Metrics, mode: str, checkpoint_path: Path | None = None) -> None:
    write_run_summary(paths, args, metrics, mode, checkpoint_path=checkpoint_path)
    close_logger(logger)


def load_checkpoint(
    model,
    checkpoint_path: Path,
    device: torch.device,
) -> None:
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict, strict=True)


def _atomic_torch_save(payload, path: Path) -> None:
    """Write a checkpoint atomically so a power loss cannot corrupt the last one."""
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _save_training_state(
    path: Path,
    *,
    epoch: int,
    model,
    optimizer,
    scheduler,
    early_stopping,
) -> None:
    payload = {
        "format_version": 1,
        "next_epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "early_stopping": {
            "counter": early_stopping.counter,
            "best_score": early_stopping.best_score,
            "early_stop": early_stopping.early_stop,
            "val_loss_min": early_stopping.val_loss_min,
        },
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    _atomic_torch_save(payload, path)


def _restore_training_state(
    path: Path,
    *,
    model,
    optimizer,
    scheduler,
    early_stopping,
    device: torch.device,
) -> int:
    payload = torch.load(path, map_location=device)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError(f"Unsupported training-state checkpoint: {path}")
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    state = payload["early_stopping"]
    early_stopping.counter = state["counter"]
    early_stopping.best_score = state["best_score"]
    early_stopping.early_stop = state["early_stop"]
    early_stopping.val_loss_min = state["val_loss_min"]
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_random_state"].cpu())
    if torch.cuda.is_available() and payload["cuda_random_state_all"] is not None:
        # ``map_location=device`` also moves serialized RNG byte tensors to
        # CUDA, while PyTorch requires CPU ByteTensors for set_rng_state_all.
        cuda_random_states = [
            rng_state.detach().to(device="cpu", dtype=torch.uint8)
            for rng_state in payload["cuda_random_state_all"]
        ]
        torch.cuda.set_rng_state_all(cuda_random_states)
    return int(payload["next_epoch"])


def run_training(args) -> Metrics:
    set_seed(args.seed)
    paths = build_run_paths(args)
    paths.create()

    logger = get_logger(str(paths.log_file))
    logger.info(args)
    logger.info("Run directory: %s", paths.run_dir)
    logger.info("Checkpoint path: %s", paths.checkpoint)
    setproctitle(f"{args.data}_{args.observation_time}")

    data_start = time.time()
    data = build_data_bundle(args, include_train=True)
    logger.info(
        "Loaded data in %.3f mins | train=%d val=%d test=%d",
        (time.time() - data_start) / 60,
        data.train_size,
        data.val_size,
        data.test_size,
    )

    device = select_device(args)
    model = build_model(args, device).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        foreach=True,
    )
    scheduler = None
    if args.lr_scheduler:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.lr_decay_factor,
            patience=args.lr_scheduler_patience,
            min_lr=args.min_lr,
        )
    early_stopping = EarlyStopping(
        patience=args.patience,
        verbose=True,
        path=str(paths.checkpoint),
        trace_func=logger.info,
    )

    training_state_path = paths.checkpoint.parent / "training_state.pth"
    start_epoch = 0
    if args.resume:
        resume_path = resolve_path(args.resume)
        if resume_path.exists():
            start_epoch = _restore_training_state(
                resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                early_stopping=early_stopping,
                device=device,
            )
            logger.info("Resumed training state from %s at epoch %d", resume_path, start_epoch)
        else:
            logger.info("Resume state does not exist yet; starting fresh: %s", resume_path)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss_totals = {
            "total": 0.0,
            "main": 0.0,
            "interval": 0.0,
            "future_stage": 0.0,
            "future_cumulative": 0.0,
            "community_growth_pack": 0.0,
        }
        total_samples = 0

        for batch in tqdm(
            data.train_loader,
            ncols=90,
            disable=getattr(args, "no_progress", False),
        ):
            (
                labels,
                output,
                future_stage_labels,
            ) = forward_batch(
                model,
                batch,
                device,
            )
            losses = compute_joint_loss(
                args,
                output,
                labels,
                batch["community_growth_batch"],
                batch["cascade_growth_targets"],
                future_stage_labels,
            )
            losses.total.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            batch_size = labels.size(0)
            loss_names = tuple(train_loss_totals)
            loss_values = (
                torch.stack(
                    [getattr(losses, name).detach() for name in loss_names]
                )
                .cpu()
                .tolist()
            )
            for name, value in zip(loss_names, loss_values):
                train_loss_totals[name] += value * batch_size
            total_samples += batch_size

        train_losses = {
            name: value / total_samples
            for name, value in train_loss_totals.items()
        }
        val_metrics = evaluate_metrics(model, data.val_loader, device)
        logger.info(
            (
                "Epoch %d | train total: %.4f main_msle: %.4f "
                "interval_msle: %.4f "
                "future_stage: %.4f "
                "future_cumulative: %.4f "
                "growth_pack: %.4f "
                "| val MSLE: %.4f MAPE: %.4f | lr: %.6g"
            ),
            epoch,
            train_losses["total"],
            train_losses["main"],
            train_losses["interval"],
            train_losses["future_stage"],
            train_losses["future_cumulative"],
            train_losses["community_growth_pack"],
            val_metrics.msle,
            val_metrics.mape,
            optimizer.param_groups[0]["lr"],
        )
        if scheduler is not None:
            scheduler.step(val_metrics.msle)

        early_stopping(val_metrics.msle, model)
        _save_training_state(
            training_state_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            early_stopping=early_stopping,
        )
        logger.info("Saved resumable training state: %s", training_state_path)
        if early_stopping.early_stop:
            logger.info("Early_Stopping")
            break

    load_checkpoint(model, paths.checkpoint, device)
    metrics = evaluate_metrics(model, data.test_loader, device)
    logger.info("Final Result | MSLE Loss: %.4f MAPE Loss: %.4f", metrics.msle, metrics.mape)
    finalize_run(logger, paths, args, metrics, mode="train")
    return metrics


def run_evaluation(args) -> Metrics:
    set_seed(args.seed)
    paths = build_run_paths(args)
    paths.create()

    logger = get_logger(str(paths.log_file))
    logger.info(args)
    logger.info("Run directory: %s", paths.run_dir)
    setproctitle(f"{args.data}_{args.observation_time}")

    data_start = time.time()
    data = build_data_bundle(args, include_train=False)
    logger.info(
        "Loaded data in %.3f mins | test=%d",
        (time.time() - data_start) / 60,
        data.test_size,
    )

    device = select_device(args)
    model = build_model(args, device).to(device)
    checkpoint_path = resolve_path(args.checkpoint) if args.checkpoint else paths.checkpoint
    load_checkpoint(
        model,
        checkpoint_path,
        device,
    )

    metrics = evaluate_metrics(model, data.test_loader, device)
    logger.info("Final Result | MSLE Loss: %.4f MAPE Loss: %.4f", metrics.msle, metrics.mape)
    finalize_run(logger, paths, args, metrics, mode="eval", checkpoint_path=checkpoint_path)
    return metrics
