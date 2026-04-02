#!/usr/bin/env python3
"""Debug script to inspect graph structure."""

import torch
import torch.nn as nn
from model_show import ModelShow

class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.fc1(x)
        out = self.act(out)
        out = self.fc2(out)
        return out + identity


class DemoNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(16, 32)
        self.block = ResidualBlock(32)
        self.out = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inp(x)
        x = self.block(x)
        return self.out(x)


if __name__ == "__main__":
    model = DemoNet().eval()
    sample = torch.randn(2, 16)

    viewer = ModelShow(model, auto_group=False)  # Disable auto_group to see raw structure
    graph = viewer.extract_graph(sample_input=sample)
    
    print("=== RAW GRAPH STRUCTURE ===")
    print(f"\nNodes ({len(graph.nodes)}):")
    for node_id, node in graph.nodes.items():
        print(f"  {node_id}: {node.name} | type={node.layer_type} | params={node.params}")
    
    print(f"\nEdges ({len(graph.edges)}):")
    for edge in graph.edges:
        print(f"  {edge.source} -> {edge.target}")
    
    print("\n=== TRYING TO FIND PATTERNS ===")
    from model_show.grouping import find_recurring_patterns
    patterns = find_recurring_patterns(graph, min_repetitions=1)
    print(f"Patterns found: {len(patterns)}")
    for pattern_key, sequences in patterns.items():
        print(f"  Pattern {pattern_key}:")
        for seq in sequences:
            print(f"    {' -> '.join(seq)}")
