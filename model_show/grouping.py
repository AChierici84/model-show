"""Detect and group recurring block patterns in neural network graphs."""

from __future__ import annotations

from collections import defaultdict
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ir import GraphIR


def find_recurring_patterns(graph: GraphIR, min_repetitions: int = 2) -> dict[str, list[list[str]]]:
    """Find recurring patterns of layer types in the graph.
    
    Returns a dict mapping pattern signature to lists of node sequences that match.
    """
    # Build node sequence following edges
    predecessors: dict[str, list[str]] = {}
    successors: dict[str, list[str]] = {}
    
    for node_id in graph.nodes:
        predecessors[node_id] = []
        successors[node_id] = []
    
    for edge in graph.edges:
        if edge.target in successors:
            successors[edge.source].append(edge.target)
        if edge.source in predecessors:
            predecessors[edge.target].append(edge.source)
    
    # Find all linear paths (sequences where each node has exactly one predecessor and successor)
    patterns: dict[str, list[list[str]]] = {}
    visited: set[str] = set()
    
    for node_id in graph.nodes:
        if node_id in visited:
            continue
            
        # Start a sequence from nodes with 0 or multiple predecessors
        if len(predecessors[node_id]) != 1:
            current_seq = [node_id]
            visited.add(node_id)
            
            # Follow the chain forward
            while len(successors[current_seq[-1]]) == 1:
                next_node = successors[current_seq[-1]][0]
                if next_node in visited or len(predecessors[next_node]) != 1:
                    break
                current_seq.append(next_node)
                visited.add(next_node)
            
            # Only consider sequences with 2+ nodes
            if len(current_seq) >= 2:
                pattern_sig = tuple(graph.nodes[n].layer_type for n in current_seq)
                pattern_key = str(pattern_sig)
                patterns.setdefault(pattern_key, []).append(current_seq)
    
    # Filter patterns that appear at least min_repetitions times
    return {k: v for k, v in patterns.items() if len(v) >= min_repetitions}


def find_module_groups(graph: GraphIR) -> dict[str, list[str]]:
    """Find groups of nodes that belong to the same submodule.
    
    Groups nodes that share a common prefix in their names.
    E.g., 'block.fc1', 'block.act', 'block.fc2' all share 'block.' prefix
    """
    # Group nodes by their module prefix
    module_groups: dict[str, list[str]] = {}
    
    for node_id in graph.nodes:
        node = graph.nodes[node_id]
        # Extract module prefix (everything before the last dot)
        if "." in node.name:
            prefix = ".".join(node.name.split(".")[:-1])
            module_groups.setdefault(prefix, []).append(node_id)
    
    # Filter out groups with only 1 node
    return {k: v for k, v in module_groups.items() if len(v) > 1}


def _normalize_module_prefix(prefix: str) -> str:
    """Normalize numeric path segments so repeated blocks share one template key.

    Example: features.2.1.block -> features.*.*.block
    """
    parts = prefix.split(".")
    normalized: list[str] = []
    for part in parts:
        if part.isdigit():
            normalized.append("*")
            continue
        # Also support names with embedded indices, e.g. encoder_layer_0.
        replaced = re.sub(r"\d+", "*", part)
        normalized.append(replaced)
    return ".".join(normalized)


def find_recurring_module_templates(
    graph: GraphIR,
    min_instances: int = 2,
) -> dict[tuple[str, tuple[str, ...]], list[tuple[str, list[str]]]]:
    """Group module instances by normalized path and layer-type signature.

    Returns:
        {(normalized_prefix, signature): [(instance_prefix, [node_ids...]), ...]}
    """
    module_groups = find_module_groups(graph)
    buckets: dict[tuple[str, tuple[str, ...]], list[tuple[str, list[str]]]] = defaultdict(list)

    for prefix, node_ids in module_groups.items():
        # Name ordering is stable for leaf modules and works well as a module-local order.
        ordered = sorted(node_ids)
        signature = tuple(graph.nodes[node_id].layer_type for node_id in ordered)
        key = (_normalize_module_prefix(prefix), signature)
        buckets[key].append((prefix, ordered))

    return {key: instances for key, instances in buckets.items() if len(instances) >= min_instances}


def group_graph(graph: GraphIR, min_repetitions: int = 2, use_module_grouping: bool = True) -> None:
    """Modify graph in-place to add GroupNode entries for recurring patterns.
    
    This groups identical layer sequences or same-module nodes into collapsible GroupNode entries.
    """
    from .ir import Edge, GroupNode

    clusters: list[dict[str, object]] = []

    if use_module_grouping:
        templates = find_recurring_module_templates(graph, min_instances=min_repetitions)
        for (normalized_prefix, _signature), instances in templates.items():
            clusters.append(
                {
                    "name": normalized_prefix,
                    "count": len(instances),
                    "instances": [node_ids for _prefix, node_ids in instances],
                }
            )

    if not clusters:
        patterns = find_recurring_patterns(graph, min_repetitions)
        for idx, (_pattern_key, sequences) in enumerate(patterns.items()):
            clusters.append(
                {
                    "name": f"pattern_{idx}",
                    "count": len(sequences),
                    "instances": sequences,
                }
            )

    if not clusters:
        return

    # Disambiguate duplicate display names (same normalized path, different signatures).
    name_counts: dict[str, int] = defaultdict(int)
    for cluster in clusters:
        base_name = str(cluster["name"])
        name_counts[base_name] += 1
        if name_counts[base_name] > 1:
            cluster["name"] = f"{base_name}#{name_counts[base_name]}"

    # Build groups first, then rewire edges in one pass using a node->group map.
    node_to_group: dict[str, str] = {}
    group_counter = 0

    for cluster in clusters:
        instances = cluster["instances"]
        if not isinstance(instances, list) or not instances:
            continue

        # Keep groups disjoint; skip clusters that overlap already grouped nodes.
        flattened = [node_id for seq in instances if isinstance(seq, list) for node_id in seq]
        if any(node_id in node_to_group for node_id in flattened):
            continue

        # Unique ordered node list for metadata/hover/details.
        seen: set[str] = set()
        node_ids: list[str] = []
        for node_id in flattened:
            if node_id not in seen:
                seen.add(node_id)
                node_ids.append(node_id)

        if not node_ids:
            continue

        total_params = sum(graph.nodes[node_id].params for node_id in node_ids)
        total_trainable = sum(graph.nodes[node_id].trainable_params for node_id in node_ids)
        total_frozen = sum(graph.nodes[node_id].frozen_params for node_id in node_ids)

        first_instance = instances[0]
        if not isinstance(first_instance, list) or not first_instance:
            continue

        input_shape = graph.nodes[first_instance[0]].input_shape
        output_shape = graph.nodes[first_instance[-1]].output_shape

        group_id = f"group_{group_counter}"
        group_counter += 1

        group = GroupNode(
            id=group_id,
            name=str(cluster["name"]),
            count=int(cluster["count"]),
            node_ids=node_ids,
            layer_type="GroupNode",
            params=total_params,
            trainable_params=total_trainable,
            frozen_params=total_frozen,
            input_shape=input_shape,
            output_shape=output_shape,
        )
        group.metadata["sample_node_ids"] = list(first_instance)
        graph.add_group(group)

        for node_id in node_ids:
            node_to_group[node_id] = group_id
            graph.nodes[node_id].metadata["hidden"] = True

    if not node_to_group:
        return

    # Rebuild edges so external links connect to collapsed group rectangles.
    dedup: set[tuple[str, str]] = set()
    new_edges: list[Edge] = []
    for edge in graph.edges:
        source = node_to_group.get(edge.source, edge.source)
        target = node_to_group.get(edge.target, edge.target)
        if source == target:
            continue
        key = (source, target)
        if key in dedup:
            continue
        dedup.add(key)
        new_edges.append(Edge(source=source, target=target))

    graph.edges = new_edges

    # Mark isolated nodes — those with no edges in the original graph that are
    # not already hidden by grouping — as hidden so the renderer skips them.
    # (e.g. stochastic_depth in non-residual blocks: in model.modules() but
    # never called in forward pass, so no hooks fired → no edges.)
    original_edge_nodes: set[str] = set()
    for edge in (graph.original_edges if graph.original_edges else graph.edges):
        original_edge_nodes.add(edge.source)
        original_edge_nodes.add(edge.target)
    for node_id, node in graph.nodes.items():
        if not node.metadata.get("hidden", False) and node_id not in original_edge_nodes:
            node.metadata["hidden"] = True

