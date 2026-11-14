from __future__ import annotations

from collections import defaultdict

import community as community_louvain
import networkx as nx
import numpy as np

from preprocess.config import PreprocessConfig
from preprocess.global_structure import SparseMatrixFactorizationEmbedding
from preprocess.records import CascadeRecord
from utils.graphwave.graphwave import graphwave_alg


def build_full_observation_graph(
    record: CascadeRecord,
    config: PreprocessConfig,
) -> nx.DiGraph:
    """Build the complete observation-window graph without model-size truncation."""
    graph = nx.DiGraph(
        cascade_id=record.cascade_id,
        source_id=str(record.source_id),
    )
    node_times: dict[str, int] = {}
    parent_by_node: dict[str, str | None] = {}

    for event in record.observed_events:
        child = str(event.path[-1])

        parent = None
        for candidate in reversed(event.path[:-1]):
            candidate = str(candidate)
            if candidate in node_times:
                parent = candidate
                break
        if parent is None and len(event.path) > 1:
            parent = str(event.path[-2])
            node_times.setdefault(parent, 0)
            parent_by_node.setdefault(parent, None)

        node_times[child] = min(event.timestamp, node_times.get(child, event.timestamp))
        parent_by_node.setdefault(child, parent)
        graph.add_node(child)
        if parent is not None and parent != child:
            graph.add_edge(parent, child)

    if not graph:
        raise ValueError(f"Cascade {record.cascade_id} has no observation graph")

    nx.set_node_attributes(graph, node_times, "event_time")
    nx.set_node_attributes(graph, parent_by_node, "parent_id")

    depths: dict[str, int] = {}
    for node in sorted(graph.nodes(), key=lambda item: node_times.get(item, 0)):
        parent = parent_by_node.get(node)
        depths[node] = 0 if parent is None else depths.get(parent, 0) + 1
    nx.set_node_attributes(graph, depths, "propagation_depth")

    outgoing_temporal_strength = defaultdict(float)
    for parent, child in graph.edges():
        delay = max(0.0, float(node_times.get(child, 0) - node_times.get(parent, 0)))
        strength = 0.1 if delay == 0 else 1.0 / delay
        graph.edges[parent, child]["propagation_delay"] = delay
        graph.edges[parent, child]["temporal_strength"] = strength
        outgoing_temporal_strength[parent] += strength
    nx.set_node_attributes(
        graph,
        dict(outgoing_temporal_strength),
        "outgoing_temporal_strength",
    )

    undirected = graph.to_undirected()
    if undirected.number_of_edges() == 0:
        communities = {node: index for index, node in enumerate(undirected.nodes())}
    else:
        communities = community_louvain.best_partition(
            undirected,
            random_state=config.community_seed,
        )
    nx.set_node_attributes(graph, communities, "community_id")
    return graph


def build_global_observation_graph(full_graphs: list[nx.DiGraph]) -> nx.Graph:
    """Merge complete observation graphs using the reported transductive protocol."""
    global_graph = nx.Graph()
    for graph in full_graphs:
        global_graph.add_nodes_from(str(node) for node in graph.nodes())
        global_graph.add_edges_from((str(source), str(target)) for source, target in graph.edges())
    return global_graph


def compute_global_structure_features(
    full_graphs: list[nx.DiGraph],
    config: PreprocessConfig,
) -> dict[str, np.ndarray]:
    global_graph = build_global_observation_graph(full_graphs)
    encoder = SparseMatrixFactorizationEmbedding(
        dimension=config.global_structure_dimension,
        random_state=config.split_seed,
    )
    return encoder.fit_transform(global_graph)


def compute_local_structure_features(
    model_graph: nx.DiGraph,
    config: PreprocessConfig,
) -> dict[str, np.ndarray]:
    """Compute GraphWave on the bounded graph that is passed to the model."""
    node_ids = list(model_graph.nodes())
    if len(node_ids) == 1:
        return {
            str(node_ids[0]): np.zeros(
                config.local_structure_dimension,
                dtype=np.float32,
            )
        }
    time_points = config.local_structure_dimension // (2 * config.graphwave_scales)
    if time_points <= 0 or config.local_structure_dimension % (2 * config.graphwave_scales):
        raise ValueError(
            "local_structure_dimension must be divisible by 2 * graphwave_scales"
        )
    embedding, _, _ = graphwave_alg(
        model_graph,
        np.linspace(0, 100, time_points),
        taus="auto",
        verbose=False,
        nodes_index=node_ids,
        nb_filters=config.graphwave_scales,
    )
    return {
        str(node): np.asarray(embedding[index], dtype=np.float32)
        for index, node in enumerate(node_ids)
    }


def select_model_node_ids(
    full_graph: nx.DiGraph,
    maximum_nodes: int,
) -> list[str]:
    """Select one primary root followed by the earliest distinct observed nodes."""
    if maximum_nodes <= 0:
        raise ValueError("maximum_nodes must be positive")

    sorted_nodes = sorted(
        (str(node) for node in full_graph.nodes()),
        key=lambda node: (float(full_graph.nodes[node]["event_time"]), node),
    )
    source_id = str(full_graph.graph.get("source_id", ""))
    roots = [node for node in sorted_nodes if full_graph.in_degree(node) == 0]
    if source_id in full_graph:
        primary_root = source_id
    else:
        primary_root = roots[0] if roots else sorted_nodes[0]
    selected = [primary_root]
    selected.extend(node for node in sorted_nodes if node != primary_root)
    return selected[:maximum_nodes]


def nearest_selected_parent(
    full_graph: nx.DiGraph,
    node: str,
    selected_nodes: set[str],
) -> str | None:
    """Walk the full-graph parent chain until a retained ancestor is found."""
    visited = set()
    parent = full_graph.nodes[node].get("parent_id")
    while parent is not None:
        parent = str(parent)
        if parent in visited:
            return None
        if parent in selected_nodes:
            return parent
        visited.add(parent)
        if parent not in full_graph:
            return None
        parent = full_graph.nodes[parent].get("parent_id")
    return None


def build_model_projection(
    full_graph: nx.DiGraph,
    maximum_nodes: int,
) -> tuple[list[str], nx.DiGraph, list[str | None], list[float]]:
    """Build the bounded model graph and reconnect omitted parents to ancestors."""
    node_ids = select_model_node_ids(full_graph, maximum_nodes)
    selected_nodes = set(node_ids)
    model_graph = nx.DiGraph(
        cascade_id=full_graph.graph.get("cascade_id"),
        source_id=full_graph.graph.get("source_id"),
    )
    model_graph.add_nodes_from(
        (node, dict(full_graph.nodes[node]))
        for node in node_ids
    )

    selected_parents = []
    edge_time_deltas = []
    for node in node_ids:
        parent = nearest_selected_parent(full_graph, node, selected_nodes)
        selected_parents.append(parent)
        model_graph.nodes[node]["parent_id"] = parent
        if parent is None:
            continue
        delay = max(
            0.0,
            float(
                full_graph.nodes[node]["event_time"]
                - full_graph.nodes[parent]["event_time"]
            ),
        )
        edge_time_deltas.append(delay)
        model_graph.add_edge(
            parent,
            node,
            propagation_delay=delay,
            temporal_strength=0.1 if delay == 0 else 1.0 / delay,
        )
    return node_ids, model_graph, selected_parents, edge_time_deltas


def graph_to_sample(
    record: CascadeRecord,
    full_graph: nx.DiGraph,
    global_features: dict[str, np.ndarray],
    config: PreprocessConfig,
) -> dict:
    """Project complete-graph features onto the bounded model input graph."""
    (
        node_ids,
        model_graph,
        selected_parents,
        edge_time_deltas,
    ) = build_model_projection(
        full_graph,
        config.maximum_observed_nodes,
    )
    local_features = compute_local_structure_features(model_graph, config)
    node_to_index = {node: index for index, node in enumerate(node_ids)}
    selected_nodes = set(node_ids)
    prefix_communities = {
        int(full_graph.nodes[node]["community_id"])
        for node in node_ids
    }
    tail_nodes = sorted(
        (str(node) for node in full_graph.nodes() if str(node) not in selected_nodes),
        key=lambda node: (float(full_graph.nodes[node]["event_time"]), node),
    )
    tail_event_times = np.asarray(
        [full_graph.nodes[node]["event_time"] for node in tail_nodes],
        dtype=np.float32,
    )
    tail_community_ids = np.asarray(
        [full_graph.nodes[node]["community_id"] for node in tail_nodes],
        dtype=np.int64,
    )
    tail_is_new_community = np.asarray(
        [
            int(full_graph.nodes[node]["community_id"]) not in prefix_communities
            for node in tail_nodes
        ],
        dtype=np.bool_,
    )
    tail_cross_edge_times = []
    for source, target in full_graph.edges():
        source = str(source)
        target = str(target)
        if source in selected_nodes and target in selected_nodes:
            continue
        source_community = int(full_graph.nodes[source]["community_id"])
        target_community = int(full_graph.nodes[target]["community_id"])
        if source_community == target_community:
            continue
        tail_cross_edge_times.append(
            max(
                float(full_graph.nodes[source]["event_time"]),
                float(full_graph.nodes[target]["event_time"]),
            )
        )

    parent_indices = []
    edge_pairs = []
    for node, parent in zip(node_ids, selected_parents):
        parent_index = node_to_index[parent] if parent is not None else -1
        parent_indices.append(parent_index)
        if parent is not None:
            edge_pairs.append((parent_index, node_to_index[node]))

    return {
        "cascade_id": record.cascade_id,
        "full_observation_node_count": full_graph.number_of_nodes(),
        "full_observation_edge_count": full_graph.number_of_edges(),
        "node_ids": node_ids,
        "local_structure_features": np.stack(
            [local_features[node] for node in node_ids]
        ),
        "global_structure_features": np.stack(
            [global_features[node] for node in node_ids]
        ),
        "event_times": np.asarray(
            [full_graph.nodes[node]["event_time"] for node in node_ids],
            dtype=np.float32,
        ),
        "parent_indices": np.asarray(parent_indices, dtype=np.int64),
        "propagation_depths": np.asarray(
            [full_graph.nodes[node]["propagation_depth"] for node in node_ids],
            dtype=np.float32,
        ),
        "community_ids": np.asarray(
            [full_graph.nodes[node]["community_id"] for node in node_ids],
            dtype=np.int64,
        ),
        "outgoing_temporal_strengths": np.asarray(
            [
                full_graph.nodes[node].get("outgoing_temporal_strength", 0.0)
                for node in node_ids
            ],
            dtype=np.float32,
        ),
        "edge_index": np.asarray(edge_pairs, dtype=np.int64).T
        if edge_pairs
        else np.empty((2, 0), dtype=np.int64),
        "edge_time_deltas": np.asarray(edge_time_deltas, dtype=np.float32),
        "tail_event_times": tail_event_times,
        "tail_community_ids": tail_community_ids,
        "tail_is_new_community": tail_is_new_community,
        "tail_cross_edge_times": np.asarray(
            tail_cross_edge_times,
            dtype=np.float32,
        ),
        "future_event_times": np.asarray(record.future_event_times, dtype=np.float32),
        "total_label": float(record.total_label),
    }
