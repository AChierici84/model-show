from __future__ import annotations

import torch
from pathlib import Path
from torchvision.models import vit_b_16

from model_show import ModelShow


if __name__ == "__main__":
    # Use weights=None to avoid download and keep the demo reproducible offline.
    model = vit_b_16(weights=None).eval()
    sample = torch.randn(1, 3, 224, 224)
    out_dir = Path(__file__).parent / "html"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "vit_b16_graph.html"

    viewer = ModelShow(model, auto_group=True)
    viewer.extract_graph(sample_input=sample)
    viewer.export_html(str(out_path), title="ViT-B/16 (summary)")

    print(f"Graph exported to {out_path}")
