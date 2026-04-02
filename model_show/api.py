from __future__ import annotations

from typing import Any

import torch.nn as nn

from .extractor import SummaryGraphExtractor
from .ir import GraphIR
from .renderer import PlotlyGraphRenderer
from .grouping import group_graph


class ModelShow:
    """High-level API to inspect and render PyTorch neural network graphs."""

    def __init__(self, model: nn.Module, auto_group: bool = True) -> None:
        if not isinstance(model, nn.Module):
            raise TypeError("model must be an instance of torch.nn.Module")
        self._model = model
        self._extractor = SummaryGraphExtractor(model)
        self._renderer = PlotlyGraphRenderer()
        self._graph: GraphIR | None = None
        self._auto_group = auto_group

    @property
    def graph(self) -> GraphIR:
        if self._graph is None:
            raise RuntimeError("Graph not extracted yet. Call extract_graph() first.")
        return self._graph

    def extract_graph(self, sample_input: Any | None = None) -> GraphIR:
        """Extract model graph with optional sample_input for shape and edge tracing."""
        self._graph = self._extractor.extract(sample_input=sample_input)
        
        # Apply automatic grouping if enabled
        if self._auto_group:
            self._graph.original_edges = list(self._graph.edges)
            group_graph(self._graph, min_repetitions=2)
        
        return self._graph

    def show(self, title: str | None = None) -> None:
        """Open an interactive plot in the default browser."""
        self._renderer.show(self.graph, title=title)

    def export_html(self, output_path: str, title: str | None = None) -> str:
        """Export the interactive graph as standalone HTML."""
        return self._renderer.export_html(self.graph, output_path=output_path, title=title)
