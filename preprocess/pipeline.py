from __future__ import annotations

import argparse
from pathlib import Path

from preprocess.config import PreprocessConfig, default_rules
from preprocess.graph_features import (
    build_full_observation_graph,
    compute_global_structure_features,
    graph_to_sample,
)
from preprocess.records import (
    load_filtered_records,
    split_records,
)
from preprocess.serialization import save_manifest, save_split
from preprocess.validate import validate_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Build structured CasCE preprocessing artifacts.")
    parser.add_argument(
        "--dataset",
        choices=["twitter", "weibo", "aps"],
        required=True,
    )
    parser.add_argument("--raw-file", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--observation-time", type=int, required=True)
    parser.add_argument("--prediction-time", type=int, required=True)
    parser.add_argument("--maximum-observed-nodes", type=int, default=100)
    parser.add_argument("--local-structure-dimension", type=int, default=40)
    parser.add_argument("--global-structure-dimension", type=int, default=40)
    parser.add_argument("--graphwave-scales", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--community-seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PreprocessConfig(
        dataset=args.dataset,
        observation_time=args.observation_time,
        prediction_time=args.prediction_time,
        maximum_observed_nodes=args.maximum_observed_nodes,
        local_structure_dimension=args.local_structure_dimension,
        global_structure_dimension=args.global_structure_dimension,
        graphwave_scales=args.graphwave_scales,
        split_seed=args.split_seed,
        community_seed=args.community_seed,
    )
    config.validate()
    rules = default_rules(args.dataset)
    records, statistics = load_filtered_records(args.raw_file, config, rules)
    print(
        "Filtered raw data: "
        f"{statistics['accepted']} accepted / {statistics['raw_lines']} raw lines",
        flush=True,
    )
    record_splits = split_records(records, rules, config.split_seed)
    print(
        "Split sizes: "
        + ", ".join(
            f"{split}={len(values)}"
            for split, values in record_splits.items()
        ),
        flush=True,
    )

    full_graph_splits = {}
    for split, split_records_ in record_splits.items():
        values = []
        total = len(split_records_)
        print(f"Building complete observation graphs for {split} ({total})", flush=True)
        for index, record in enumerate(split_records_, start=1):
            values.append((record, build_full_observation_graph(record, config)))
            if index % 500 == 0 or index == total:
                print(f"  {split}: built {index}/{total} complete graphs", flush=True)
        full_graph_splits[split] = values

    all_full_graphs = [
        graph
        for values in full_graph_splits.values()
        for _, graph in values
    ]
    print(
        "Computing global SMF from all complete observation graphs "
        f"({len(all_full_graphs)} cascades)",
        flush=True,
    )
    global_features = compute_global_structure_features(all_full_graphs, config)
    del all_full_graphs
    print(f"Computed global SMF for {len(global_features)} unique nodes", flush=True)

    sample_splits = {}
    for split, values in full_graph_splits.items():
        samples = []
        total = len(values)
        print(
            f"Projecting graphs and computing bounded GraphWave for {split} ({total})",
            flush=True,
        )
        for index, (record, graph) in enumerate(values, start=1):
            samples.append(graph_to_sample(record, graph, global_features, config))
            if index % 250 == 0 or index == total:
                print(f"  {split}: processed {index}/{total} model graphs", flush=True)
        sample_splits[split] = samples
        values.clear()

    print("Validating structured samples", flush=True)
    validate_samples(sample_splits, config)

    args.output_directory.mkdir(parents=True, exist_ok=True)
    for split, samples in sample_splits.items():
        path = save_split(args.output_directory, split, samples, config)
        print(f"Wrote {len(samples)} samples to {path}")
    manifest = save_manifest(
        args.output_directory,
        config,
        rules,
        statistics,
        {split: len(samples) for split, samples in sample_splits.items()},
    )
    print(f"Wrote manifest to {manifest}")


if __name__ == "__main__":
    main()
