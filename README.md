# model-show

Modulo Python per visualizzare in 2D il grafo di un modello PyTorch (`nn.Module`) con navigazione interattiva (zoom/pan) e export HTML.

## Funzionalita principali

- Estrazione nodi layer con:
  - nome layer
  - tipo layer
  - shape input/output (quando disponibile)
  - numero parametri
- Estrazione connessioni incluse skip connections (con sample input)
- Rendering 2D interattivo con Plotly
- Export in HTML standalone (offline)

## Installazione

```bash
pip install -e .
```

## Uso rapido

```python
import torch
import torch.nn as nn
from model_show import ModelShow

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 8)
        )

    def forward(self, x):
        return self.seq(x)

model = TinyNet().eval()
sample = torch.randn(4, 16)

viewer = ModelShow(model)
viewer.extract_graph(sample_input=sample)
viewer.show(title="TinyNet")
viewer.export_html("tinynet_graph.html", title="TinyNet")

# Modalita standard: usa torchinfo summary (piu lineare, utile per grouping)
viewer_summary = ModelShow(model)
viewer_summary.extract_graph(sample_input=sample)
viewer_summary.export_html("tinynet_graph_summary.html", title="TinyNet (summary)")
```

## Note

- Per inferire correttamente connessioni e shape, passa sempre `sample_input`.
- Senza sample input, il modulo crea un fallback lineare sui layer foglia.
