#!/usr/bin/env python3
"""Test script for the grouping feature without launching browser."""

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

    viewer = ModelShow(model, auto_group=True)
    graph = viewer.extract_graph(sample_input=sample)
    
    print(f"Graph extracted:")
    print(f"  Nodes: {len(graph.nodes)}")
    print(f"  Edges: {len(graph.edges)}")
    print(f"  Groups: {len(graph.groups)}")
    
    if graph.groups:
        print("\nGroups found:")
        for group_id, group in graph.groups.items():
            print(f"  {group_id}: {group.name} ({group.count} blocks, {group.params} params)")
            print(f"    Contains nodes: {group.node_ids}")
    
    viewer.export_html("test_grouping_output.html", title="DemoNet - With Grouping")
    print("\nGraph exported to test_grouping_output.html")
