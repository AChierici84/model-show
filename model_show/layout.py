from __future__ import annotations

import networkx as nx

from .ir import GraphIR


def compute_layout(graph: GraphIR) -> dict[str, tuple[float, float]]:
    """Compute a stable 2D layout for the graph.

    Strategy: always derive depths from the *original* (pre-grouping) DAG so that
    cycles introduced by collapsing repeated blocks can never trigger an ugly
    spring-layout fallback.  Group node depth = mean depth of constituent nodes.
    """
    all_nodes = set(graph.nodes.keys())
    visible_nodes = {nid for nid, n in graph.nodes.items() if not n.metadata.get("hidden", False)}

    # Use original_edges (saved before grouping) when available, else current edges.
    topo_edges = graph.original_edges if graph.original_edges else graph.edges
    full_dg = nx.DiGraph()
    full_dg.add_nodes_from(all_nodes)
    for edge in topo_edges:
        if edge.source in all_nodes and edge.target in all_nodes:
            full_dg.add_edge(edge.source, edge.target)

    # Compute per-node depth (longest path from sources)
    node_depth: dict[str, int] = {}
    if full_dg.number_of_nodes() > 0 and nx.is_directed_acyclic_graph(full_dg):
        for n in nx.topological_sort(full_dg):
            preds = list(full_dg.predecessors(n))
            node_depth[n] = max((node_depth[p] for p in preds), default=-1) + 1
    else:
        # Fallback for genuinely cyclic models (e.g. RNNs): BFS layering
        sources = [n for n in full_dg.nodes() if full_dg.in_degree(n) == 0]
        for dist, layer_nodes in enumerate(nx.bfs_layers(full_dg, sources)):
            for n in layer_nodes:
                node_depth.setdefault(n, dist)

    # Assign group node depths as mean depth of constituent nodes
    display_depth: dict[str, float] = {}
    for nid in visible_nodes:
        display_depth[nid] = float(node_depth.get(nid, 0))
    # Skip truly isolated nodes: they exist in the module tree but are never
    # executed in the forward pass (e.g. stochastic_depth in non-residual blocks).
    isolated = {n for n in full_dg.nodes() if full_dg.in_degree(n) == 0 and full_dg.out_degree(n) == 0}
    display_depth = {nid: d for nid, d in display_depth.items() if nid not in isolated}
    for gid, group in graph.groups.items():
        depths = [node_depth[nid] for nid in group.node_ids if nid in node_depth]
        display_depth[gid] = sum(depths) / len(depths) if depths else 0.0

    if not display_depth:
        return {}

    # Bucket into integer depth columns
    grouped: dict[int, list[str]] = {}
    for nid, d in display_depth.items():
        grouped.setdefault(round(d), []).append(nid)

    # Compress: map sparse depth values to consecutive column indices
    sorted_depths = sorted(grouped.keys())
    depth_to_col = {d: col for col, d in enumerate(sorted_depths)}

    positions: dict[str, tuple[float, float]] = {}
    for depth, nodes in grouped.items():
        nodes_sorted = sorted(nodes)
        count = len(nodes_sorted)
        for idx, node in enumerate(nodes_sorted):
            y = -(idx - (count - 1) / 2.0)
            positions[node] = (float(depth_to_col[depth]), y)
    return positions
