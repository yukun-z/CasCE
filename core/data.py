from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from torch.utils.data import DataLoader

from core.paths import project_path
from utils.collate import custom_collate_fn
from utils.datasets import CascadeDataset


@dataclass(frozen=True)
class DataBundle:
    train_loader: Optional[DataLoader]
    val_loader: Optional[DataLoader]
    test_loader: DataLoader
    train_size: int
    val_size: int
    test_size: int


@dataclass(frozen=True)
class LoadedSplit:
    samples: list


def structured_split_path(args, split: str) -> Path:
    filename = (
        f"{split}_o{args.observation_time}"
        f"_p{args.prediction_time}"
        f"_s{args.max_seq}.pkl"
    )
    return project_path("data", args.data, filename)


def load_split(args, split: str) -> LoadedSplit:
    path = structured_split_path(args, split)
    with path.open("rb") as split_file:
        payload = pickle.load(split_file)
    if not isinstance(payload, dict) or payload.get("format_version") != 3:
        raise TypeError(f"Unsupported structured split payload: {path}")
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise TypeError(f"Structured split samples must be a list: {path}")
    return LoadedSplit(samples=samples)


def make_loader(args, loaded: LoadedSplit, split: str, shuffle: bool) -> DataLoader:
    dataset = CascadeDataset(args, loaded.samples)
    return DataLoader(
        dataset,
        batch_size=(
            args.batch_size
            if split == "train"
            else max(args.batch_size, min(args.batch_size * 8, 512))
        ),
        collate_fn=custom_collate_fn,
        shuffle=shuffle,
        pin_memory=True,
    )


def build_data_bundle(args, include_train: bool = True) -> DataBundle:
    test_split = load_split(args, "test")
    test_loader = make_loader(
        args,
        test_split,
        "test",
        shuffle=False,
    )

    if not include_train:
        return DataBundle(
            train_loader=None,
            val_loader=None,
            test_loader=test_loader,
            train_size=0,
            val_size=0,
            test_size=len(test_loader.dataset),
        )

    train_split = load_split(args, "train")
    val_split = load_split(args, "val")
    train_loader = make_loader(
        args,
        train_split,
        "train",
        shuffle=True,
    )
    val_loader = make_loader(
        args,
        val_split,
        "val",
        shuffle=False,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_size=len(train_loader.dataset),
        val_size=len(val_loader.dataset),
        test_size=len(test_loader.dataset),
    )
