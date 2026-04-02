import torch
from pathlib import Path
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

from model_show import ModelShow

if __name__ == "__main__":
    # Pre-trained EfficientNet-B0 (ImageNet weights)
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights).eval()

    sample = torch.randn(1, 3, 224, 224)
    out_dir = Path(__file__).parent / "html"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "efficientnet_b0_graph.html"

    viewer = ModelShow(model)
    viewer.extract_graph(sample_input=sample)
    viewer.export_html(str(out_path), title="EfficientNet-B0 (pre-trained, summary)")
    print(f"Graph exported to {out_path}")
