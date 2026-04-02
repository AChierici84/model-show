from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Node:
    id: str
    name: str
    layer_type: str
    params: int
    trainable_params: int = 0
    frozen_params: int = 0
    input_shape: str | None = None
    output_shape: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Edge:
    source: str
    target: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GroupNode:
    """Represents a collapsed group of identical/similar blocks."""
    id: str
    name: str
    count: int
    node_ids: list[str]  # IDs of nodes in this group
    layer_type: str = "GroupNode"
    params: int = 0
    trainable_params: int = 0
    frozen_params: int = 0
    input_shape: str | None = None
    output_shape: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    expanded: bool = False


@dataclass(slots=True)
class GraphIR:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    original_edges: list[Edge] = field(default_factory=list)  # pre-grouping edges for layout
    groups: dict[str, GroupNode] = field(default_factory=dict)
    group_expanded: dict[str, bool] = field(default_factory=dict)  # Track expanded state

    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge) -> None:
        if edge.source == edge.target:
            return
        self.edges.append(edge)

    def add_group(self, group: GroupNode) -> None:
        self.groups[group.id] = group
        self.group_expanded[group.id] = False  # Default: collapsed

    def validate(self) -> None:
        missing = [
            (edge.source, edge.target)
            for edge in self.edges
            if (edge.source not in self.nodes and edge.source not in self.groups)
            or (edge.target not in self.nodes and edge.target not in self.groups)
        ]
        if missing:
            raise ValueError(f"Invalid edges with missing node endpoints: {missing}")
