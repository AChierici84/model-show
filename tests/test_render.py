import torch
import torch.nn as nn
from model_show import ModelShow

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 2)
    
    def forward(self, x):
        return self.fc2(self.fc1(x))

model = SimpleNet().eval()
sample = torch.randn(1, 10)

viewer = ModelShow(model)
g = viewer.extract_graph(sample_input=sample)
print(f"Graph: {len(g.nodes)} nodes, {len(g.edges)} edges")

viewer.export_html("test_graph.html", title="Simple Test")
print("Exported to test_graph.html")
