from __future__ import annotations

from collections import defaultdict
import torch
import math


def extract_community_events_by_time(
    data,
    time_bins: list,
    tau_decay=5.0,
):
    """
    Extract incremental community events and sparse inter-community features.

    The old implementation rebuilt a cumulative PyG subgraph for every
    community at every interval. The state encoder only needs the newly arrived
    node features at each interval, then keeps the historical community state in
    the model.
    """
    device = time_bins.device
    data = data.to(device)
    node_time = data.node_time
    com_id = data.com_id
    local_structure = data.local_structure_features
    global_structure = data.global_structure_features
    stored_depth = getattr(data, "node_depth", None)
    stored_parent = getattr(data, "parent_index", None)

    community_events = defaultdict(dict)
    community_node_counts = defaultdict(dict)
    community_control_stats = defaultdict(dict)
    cascade_growth = dict()
    seen_coms = set()
    cumulative_com_growth = defaultdict(int)

    parents = defaultdict(list)
    children = defaultdict(list)
    for i in range(data.edge_index.size(1)):
        src, dst = data.edge_index[0, i].item(), data.edge_index[1, i].item()
        parents[dst].append(src)
        children[src].append(dst)

    node_order = sorted(range(data.num_nodes), key=lambda idx: node_time[idx].item())
    node_depth = defaultdict(int)
    for node in node_order:
        for child in children.get(node, ()):
            node_depth[child] = max(node_depth[child], node_depth[node] + 1)

    edge_records = []
    for i in range(data.edge_index.size(1)):
        u, v = data.edge_index[0, i].item(), data.edge_index[1, i].item()
        cu, cv = com_id[u].item(), com_id[v].item()
        if cu == cv:
            continue
        t_u, t_v = node_time[u].item(), node_time[v].item()
        edge_records.append((max(t_u, t_v), cu, cv))
    edge_records.sort(key=lambda item: item[0])
    edge_ptr = 0
    edge_dir_counts = defaultdict(lambda: defaultdict(int))
    edge_latest_time = defaultdict(lambda: -1)
    for t_idx in range(len(time_bins) - 1):
        t_start, t_end = time_bins[t_idx], time_bins[t_idx + 1]
        t_end_value = t_end.item()
        progress_value = float(t_idx) / max(len(time_bins) - 2, 1)

        curr_mask = (node_time >= t_start) & (node_time < t_end)
        curr_nodes = torch.where(curr_mask)[0]
        curr_com_ids = com_id[curr_nodes]

        com_to_nodes = defaultdict(set)
        for i, nid in enumerate(curr_nodes.tolist()):
            com = curr_com_ids[i].item()
            com_to_nodes[com].add(nid)

        seen_coms.update(com_to_nodes.keys())
        all_coms = set(seen_coms)

        for com, curr in com_to_nodes.items():
            node_idx = torch.tensor(sorted(curr), dtype=torch.long, device=device)
            parent_local_features = []
            parent_global_features = []
            edge_delta_times = []
            depths = []
            event_times = []
            for nid in node_idx.tolist():
                if stored_parent is not None and int(stored_parent[nid]) >= 0:
                    parent_ids = (int(stored_parent[nid]),)
                else:
                    parent_ids = parents.get(nid, ())
                if parent_ids:
                    parent_tensor = torch.tensor(parent_ids, dtype=torch.long, device=device)
                    parent_local_features.append(local_structure[parent_tensor].mean(dim=0))
                    parent_global_features.append(global_structure[parent_tensor].mean(dim=0))
                    parent_time = node_time[parent_tensor].max()
                    edge_delta_times.append(max(0.0, node_time[nid].item() - parent_time.item()))
                else:
                    parent_local_features.append(torch.zeros_like(local_structure[nid]))
                    parent_global_features.append(torch.zeros_like(global_structure[nid]))
                    edge_delta_times.append(0.0)
                depths.append(
                    float(stored_depth[nid].item())
                    if stored_depth is not None
                    else float(node_depth.get(nid, 0))
                )
                event_times.append(node_time[nid].item())
            community_events[t_idx][com] = {
                "local_structure_features": local_structure[node_idx].to(device),
                "global_structure_features": global_structure[node_idx].to(device),
                "parent_local_structure_features": torch.stack(
                    parent_local_features,
                    dim=0,
                ),
                "parent_global_structure_features": torch.stack(
                    parent_global_features,
                    dim=0,
                ),
                "edge_dt": torch.tensor(edge_delta_times, dtype=torch.float32, device=device).unsqueeze(-1),
                "depth": torch.tensor(depths, dtype=torch.float32, device=device).unsqueeze(-1),
                "event_time": torch.tensor(event_times, dtype=torch.float32, device=device).unsqueeze(-1),
            }

        for com in all_coms:
            curr_count = len(com_to_nodes.get(com, ()))
            cumulative_com_growth[com] += curr_count
            community_node_counts[t_idx][com] = curr_count

        interval_edge_dir_counts = defaultdict(lambda: defaultdict(int))
        while edge_ptr < len(edge_records) and edge_records[edge_ptr][0] < t_end_value:
            edge_time, cu, cv = edge_records[edge_ptr]
            edge_dir_counts[(cu, cv)]['count'] += 1
            interval_edge_dir_counts[(cu, cv)]['count'] += 1
            edge_latest_time[(cu, cv)] = max(edge_latest_time[(cu, cv)], edge_time)
            edge_ptr += 1

        for com in all_coms:
            in_count = 0
            out_count = 0
            delta_in = 0
            delta_out = 0
            recency = 0.0
            for other in all_coms:
                if other == com:
                    continue
                in_count += edge_dir_counts[(other, com)]['count']
                out_count += edge_dir_counts[(com, other)]['count']
                delta_in += interval_edge_dir_counts[(other, com)]['count']
                delta_out += interval_edge_dir_counts[(com, other)]['count']
                latest = max(edge_latest_time[(other, com)], edge_latest_time[(com, other)])
                if latest >= 0:
                    recency = max(recency, math.exp(-max(0, t_end_value - latest) / tau_decay))
            community_control_stats[t_idx][com] = [
                float(community_node_counts[t_idx][com]),
                float(cumulative_com_growth[com]),
                float(delta_in),
                float(delta_out),
                float(in_count),
                float(out_count),
                float(recency),
                progress_value,
            ]

        total_new_nodes = sum(len(nodes) for nodes in com_to_nodes.values())
        cascade_growth[t_idx] = total_new_nodes

    return (
        community_events,
        community_node_counts,
        cascade_growth,
        community_control_stats,
    )
