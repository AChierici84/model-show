#!/usr/bin/env python3
"""Advanced test: multiple recurring blocks."""

import torch
import torch.nn as nn
from model_show import ModelShow

class ResidualBlock(nn.Module):
    """A simple residual block: FC → ReLU → FC + skip"""
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x))) + x


class TransformerLikeBlock(nn.Module):
    """A transformer-like block: Linear → Norm → Linear"""
    def __init__(self, dim: int):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim * 2)
        self.linear2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.norm(x)
        x = self.linear2(x)
        return x


class ComplexNet(nn.Module):
    """A network with multiple recurring block types."""
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(16, 64)
        
        # Multiple residual blocks
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(64) for _ in range(3)
        ])
        
        # Transformer-like blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerLikeBlock(64) for _ in range(2)
        ])
        
        self.output_layer = nn.Linear(64, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        
        for block in self.residual_blocks:
            x = block(x)
        
        for block in self.transformer_blocks:
            x = block(x)
        
        x = self.output_layer(x)
        return x


class SimpleNetwork(nn.Module):
    """A simpler network for comparison."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(20, 20)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(20, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc3(self.act2(self.fc2(self.act1(self.fc1(x)))))
        return x


def test_network(model_class, model_name, input_shape, input_size):
    """Test a network and generate HTML output."""
    print(f"\n{'='*60}")
    print(f"Testing: {model_name}")
    print(f"{'='*60}")
    
    model = model_class().eval()
    sample = torch.randn(*input_shape)
    
    # Test with grouping enabled
    print(f"\n1. WITH AUTO GROUPING:")
    viewer = ModelShow(model, auto_group=True)
    graph = viewer.extract_graph(sample_input=sample)
    
    print(f"   Nodes: {len(graph.nodes)}")
    print(f"   Edges: {len(graph.edges)}")
    print(f"   Groups: {len(graph.groups)}")
    
    if graph.groups:
        print(f"\n   Groups found:")
        for group_id, group in graph.groups.items():
            print(f"     • {group.name}: {group.count}x blocks, {group.params:,} params")
            print(f"       └─ Nodes: {', '.join(group.node_ids)}")
    
    output_file = f"{model_name.lower().replace(' ', '_')}_with_grouping.html"
    viewer.export_html(output_file, title=f"{model_name} (with grouping)")
    print(f"\n   → Exported to: {output_file}")
    
    # Test without grouping for comparison
    print(f"\n2. WITHOUT AUTO GROUPING:")
    viewer_no_group = ModelShow(model, auto_group=False)
    graph_no_group = viewer_no_group.extract_graph(sample_input=sample)
    
    print(f"   Nodes: {len(graph_no_group.nodes)}")
    print(f"   Edges: {len(graph_no_group.edges)}")
    print(f"   Groups: {len(graph_no_group.groups)}")
    
    output_file_no_group = f"{model_name.lower().replace(' ', '_')}_no_grouping.html"
    viewer_no_group.export_html(output_file_no_group, title=f"{model_name} (without grouping)")
    print(f"   → Exported to: {output_file_no_group}")
    
    # Calculate reduction
    if graph.groups:
        nodes_with_group = len([n for n in graph.nodes.values() if not n.metadata.get("hidden", False)]) + len(graph.groups)
        reduction = len(graph_no_group.nodes) - nodes_with_group
        print(f"\n   📊 Visualization Reduction: {len(graph_no_group.nodes)} → {nodes_with_group} nodes ({reduction} collapsed)")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Model Show - Advanced Grouping Tests")
    print("="*60)
    
    # Test 1: Complex network with multiple block types
    test_network(
        ComplexNet,
        "Complex Network",
        input_shape=(2, 16),
        input_size=16
    )
    
    # Test 2: Simple network (for comparison)
    test_network(
        SimpleNetwork,
        "Simple Network",
        input_shape=(4, 10),
        input_size=10
    )
    
    print(f"\n{'='*60}")
    print("✅ All tests completed!")
    print("="*60)
    print("\nOpen the generated HTML files in your browser to visualize the graphs.")
    print("\n📝 Interactive Features:")
    print("  • Hover over nodes to see details")
    print("  • Click group nodes (magenta) to see what's inside")
    print("  • Scroll to zoom, drag to pan")
    print("\n💡 Tip: Compare the 'with_grouping' and 'no_grouping' versions")
    print("   to see the visualization improvement!")
