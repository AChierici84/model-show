from __future__ import annotations

from typing import Any

import torch.nn as nn

from .ir import Edge, GraphIR, Node


def _shape_str_from_summary(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        try:
            return str(tuple(int(v) for v in value))
        except (TypeError, ValueError):
            return str(value)
    return str(value)


class SummaryGraphExtractor:
    """Extract graph metadata from torchinfo summary output.

    This mode prioritizes a clean, execution-ordered structure that is easier to
    collapse into recurring blocks.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    def extract(self, sample_input: Any | None = None) -> GraphIR:
        if sample_input is None:
            raise ValueError("Summary extraction requires sample_input.")

        try:
            from torchinfo import summary
        except ImportError as exc:
            raise RuntimeError(
                "torchinfo is required for summary extraction. Install with: pip install torchinfo"
            ) from exc

        stats = summary(self.model, input_data=sample_input, verbose=0)
        graph = GraphIR()

        module_names: dict[int, str] = {
            id(module): name
            for name, module in self.model.named_modules()
            if name
        }

        ordered_node_ids: list[str] = []
        seen_node_ids: set[str] = set()

        for idx, layer in enumerate(stats.summary_list):
            # Keep only executed leaf layers to avoid container duplication and
            # modules that are defined but not used in forward.
            if not getattr(layer, "executed", True):
                continue
            if not getattr(layer, "is_leaf_layer", False):
                continue

            raw_name = getattr(layer, "var_name", "") or f"layer_{idx}"
            module = getattr(layer, "module", None)
            qualified_name = module_names.get(id(module), str(raw_name))

            node_id = str(qualified_name)
            if node_id in seen_node_ids:
                node_id = f"{node_id}#{idx}"
            seen_node_ids.add(node_id)

            num_params = int(getattr(layer, "num_params", 0) or 0)
            trainable = bool(getattr(layer, "trainable", True))
            trainable_params = num_params if trainable else 0
            frozen_params = 0 if trainable else num_params

            graph.add_node(
                Node(
                    id=node_id,
                    name=str(qualified_name),
                    layer_type=str(getattr(layer, "class_name", "Layer")),
                    params=num_params,
                    trainable_params=trainable_params,
                    frozen_params=frozen_params,
                    input_shape=_shape_str_from_summary(getattr(layer, "input_size", None)),
                    output_shape=_shape_str_from_summary(getattr(layer, "output_size", None)),
                )
            )
            ordered_node_ids.append(node_id)

        # Build a clean execution chain from summary order.
        for source, target in zip(ordered_node_ids, ordered_node_ids[1:]):
            graph.add_edge(Edge(source=source, target=target))

        graph.validate()
        return graph
