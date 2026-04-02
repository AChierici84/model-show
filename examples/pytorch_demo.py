import torch
import torch.nn as nn
from pathlib import Path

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
    out_dir = Path(__file__).parent / "html"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "demo_graph.html"

    viewer = ModelShow(model)
    viewer.extract_graph(sample_input=sample)
    viewer.export_html(str(out_path), title="DemoNet - Interactive Graph (summary)")
    print(f"Graph exported to {out_path}")
