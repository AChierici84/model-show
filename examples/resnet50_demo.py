from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models import resnet50

from model_show import ModelShow


if __name__ == "__main__":
    # Use weights=None to keep the demo reproducible offline.
    model = resnet50(weights=None).eval()
    sample = torch.randn(1, 3, 224, 224)

    out_dir = Path(__file__).parent / "html"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "resnet50_graph.html"

    viewer = ModelShow(model, auto_group=True)
    viewer.extract_graph(sample_input=sample)
    viewer.export_html(str(out_path), title="ResNet50 (summary)")

    print(f"Graph exported to {out_path}")
