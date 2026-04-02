from __future__ import annotations

import math

import plotly.graph_objects as go

from .ir import GraphIR
from .layout import compute_layout

# ── visual constants (data-unit coordinates) ──────────────────────
_NODE_W = 2.2     # wider horizontal boxes
_NODE_H = 1.24    # doubled height for improved readability
_GROUP_W_SCALE = 0.92
_GROUP_H_SCALE = 0.88
_H_SPACING = 3.0  # horizontal gap between siblings within the same layer
_V_SPACING = 3.5  # doubled vertical gap between sequential layers (top -> bottom)

_PALETTE: dict[str, dict[str, str]] = {
    "Conv1d":    {"bg": "#6366f1", "border": "#4338ca"},
    "Conv2d":    {"bg": "#6366f1", "border": "#4338ca"},
    "Conv3d":    {"bg": "#6366f1", "border": "#4338ca"},
    "Linear":    {"bg": "#0ea5e9", "border": "#0369a1"},
    "MultiheadAttention": {"bg": "#3b82f6", "border": "#1d4ed8"},
    "BatchNorm1d": {"bg": "#10b981", "border": "#047857"},
    "BatchNorm2d": {"bg": "#10b981", "border": "#047857"},
    "LayerNorm":   {"bg": "#10b981", "border": "#047857"},
    "ReLU":    {"bg": "#f59e0b", "border": "#b45309"},
    "GELU":    {"bg": "#f59e0b", "border": "#b45309"},
    "SiLU":    {"bg": "#f59e0b", "border": "#b45309"},
    "Tanh":    {"bg": "#f59e0b", "border": "#b45309"},
    "Sigmoid": {"bg": "#f59e0b", "border": "#b45309"},
    "Dropout": {"bg": "#8b5cf6", "border": "#6d28d9"},
    "Embedding": {"bg": "#ec4899", "border": "#be185d"},
    "GroupNode": {"bg": "#d946ef", "border": "#a21caf"},  # Magenta for group nodes
}
_DEFAULT_PALETTE: dict[str, str] = {"bg": "#64748b", "border": "#334155"}
_TEXT_COLOR = "#ffffff"
_FONT = "'Segoe UI', Arial, sans-serif"


def _pal(layer_type: str) -> dict[str, str]:
    return _PALETTE.get(layer_type, _DEFAULT_PALETTE)


def _fmt_params(n: int) -> str:
    if n == 0:
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _box_exit(
    cx: float, cy: float, tx: float, ty: float, hw: float, hh: float
) -> tuple[float, float]:
    """Point on the border of a centred rectangle where the ray toward (tx,ty) exits."""
    dx, dy = tx - cx, ty - cy
    if dx == 0 and dy == 0:
        return cx, cy
    if abs(dx) < 1e-9:
        t = hh / abs(dy)
    elif abs(dy) < 1e-9:
        t = hw / abs(dx)
    else:
        t = min(hw / abs(dx), hh / abs(dy))
    return cx + t * dx, cy + t * dy


def _serpentine_points(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    waves: int = 2,
) -> list[tuple[float, float]]:
    """Build a wave-like polyline between two points."""
    dx = x1 - x0
    dy = y1 - y0
    dist = (dx * dx + dy * dy) ** 0.5
    if dist < 1e-9:
        return [(x0, y0), (x1, y1)]

    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    amp = min(0.55, max(0.16, dist * 0.12))

    pts: list[tuple[float, float]] = [(x0, y0)]
    steps = max(10, waves * 8)
    for i in range(1, steps):
        t = i / steps
        bx = x0 + ux * dist * t
        by = y0 + uy * dist * t
        phase = t * waves * 2.0 * math.pi
        off = amp * math.sin(phase)
        pts.append((bx + px * off, by + py * off))
    pts.append((x1, y1))
    return pts


class PlotlyGraphRenderer:

    def build_figure(self, graph: GraphIR, title: str | None = None) -> go.Figure:
        raw = compute_layout(graph)
        pos: dict[str, tuple[float, float]] = {
            # Vertical flow: depth becomes Y (top -> bottom), siblings spread on X.
            nid: (ry * _H_SPACING, -rx * _V_SPACING) for nid, (rx, ry) in raw.items()
        }

        # ── adaptive figure size ──────────────────────────────────────
        xs = [p[0] for p in pos.values()] or [0.0]
        ys = [p[1] for p in pos.values()] or [0.0]
        x_span = max(max(xs) - min(xs) + _NODE_W * 2 + 1.6, _NODE_W + 2.4)
        y_span = max(max(ys) - min(ys) + _NODE_H * 2 + 1.6, _NODE_H + 2.4)
        # Avoid extreme zooming when graphs are very flat (y_span≈0)
        y_span = max(y_span, _NODE_H * 1.5)
        ppu = min(1200.0 / x_span, 1000.0 / y_span, 200.0)
        MARGIN = 200
        fig_w = max(800, min(6000, int(x_span * ppu) + MARGIN))
        fig_h = max(500, min(4000, int(y_span * ppu) + MARGIN))

        shapes: list[dict] = []
        anns: list[dict] = []
        edge_anns: list[dict] = []
        hov_x: list[float] = []
        hov_y: list[float] = []
        hov_txt: list[str] = []
        hov_custom: list[str] = []
        interaction_groups: dict[str, dict[str, float | int]] = {}

        hw, hh = _NODE_W / 2, _NODE_H / 2
        visible_node_ids = {
            node_id for node_id, node in graph.nodes.items() if not node.metadata.get("hidden", False)
        }
        visible_ids = visible_node_ids | set(graph.groups.keys())

        # ── edges with arrowheads ─────────────────────────────────────
        for edge in graph.edges:
            if edge.source not in visible_ids or edge.target not in visible_ids:
                continue
            sx, sy = pos.get(edge.source, (0.0, 0.0))
            tx, ty = pos.get(edge.target, (0.0, 0.0))
            ax, ay = _box_exit(sx, sy, tx, ty, hw, hh)
            bx, by = _box_exit(tx, ty, sx, sy, hw, hh)

            pts = _serpentine_points(ax, ay, bx, by, waves=2)
            path = "M " + " L ".join(f"{px:.4f},{py:.4f}" for px, py in pts)
            shapes.append(dict(
                type="path",
                path=path,
                line=dict(color="#94a3b8", width=1.1, dash="dash"),
                layer="below",
            ))

            pre_x, pre_y = pts[-2] if len(pts) >= 2 else (ax, ay)
            edge_anns.append(dict(
                x=bx,
                y=by,
                ax=pre_x,
                ay=pre_y,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text="",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.0,
                arrowwidth=1.2,
                arrowcolor="#94a3b8",
            ))

        # ── node boxes ────────────────────────────────────────────────
        for node in graph.nodes.values():
            # Skip hidden nodes (grouped into a GroupNode)
            if node.metadata.get("hidden", False):
                continue
                
            x, y = pos.get(node.id, (0.0, 0.0))
            pal = _pal(node.layer_type)

            # drop-shadow
            shapes.append(dict(
                type="rect",
                x0=x - hw + 0.055, y0=y - hh - 0.065,
                x1=x + hw + 0.055, y1=y + hh - 0.065,
                fillcolor="rgba(0,0,0,0.20)",
                line=dict(width=0),
                layer="below",
            ))
            # main box
            shapes.append(dict(
                type="rect",
                x0=x - hw, y0=y - hh,
                x1=x + hw, y1=y + hh,
                fillcolor=pal["bg"],
                line=dict(color=pal["border"], width=2.5),
                layer="below",
            ))

            # single label – node type only
            anns.append(dict(
                x=x, y=y,
                text=f"<b>{node.layer_type}</b>",
                font=dict(family=_FONT, size=14, color=_TEXT_COLOR),
                showarrow=False, xref="x", yref="y", align="center",
            ))

            hov_x.append(x)
            hov_y.append(y)
            hov_custom.append(f"node:{node.id}")
            hov_txt.append(
                f"<b>{node.name}</b><br>"
                f"<span style='color:#94a3b8'>type</span>&nbsp;&nbsp;{node.layer_type}<br>"
                f"<span style='color:#94a3b8'>params</span>&nbsp;&nbsp;{_fmt_params(node.params)}<br>"
                f"<span style='color:#94a3b8'>in</span>&nbsp;&nbsp;{node.input_shape or '—'}<br>"
                f"<span style='color:#94a3b8'>out</span>&nbsp;&nbsp;{node.output_shape or '—'}"
            )

        # ── group nodes (collapsed blocks) ──────────────────────────
        for group in graph.groups.values():
            x, y = pos.get(group.id, (0.0, 0.0))
            pal = _pal(group.layer_type)
            g_hw = hw * _GROUP_W_SCALE
            g_hh = hh * _GROUP_H_SCALE

            # drop-shadow
            shadow_idx = len(shapes)
            shapes.append(dict(
                type="rect",
                x0=x - g_hw + 0.045, y0=y - g_hh - 0.055,
                x1=x + g_hw + 0.045, y1=y + g_hh - 0.055,
                fillcolor="rgba(0,0,0,0.20)",
                line=dict(width=0),
                layer="below",
            ))
            # main box with thicker border to indicate it's groupable
            main_idx = len(shapes)
            shapes.append(dict(
                type="rect",
                x0=x - g_hw, y0=y - g_hh,
                x1=x + g_hw, y1=y + g_hh,
                fillcolor=pal["bg"],
                line=dict(color=pal["border"], width=2.4),
                layer="below",
            ))

            # Diagonal stripes pattern on top to indicate expandable
            for i in range(-2, 4):
                stripe_x = x - g_hw + 0.14 + (i * 0.24)
                shapes.append(dict(
                    type="line",
                    x0=stripe_x, y0=y - g_hh + 0.07,
                    x1=stripe_x + 0.12, y1=y - g_hh - 0.11,
                    line=dict(color="rgba(255,255,255,0.3)", width=1),
                    layer="above",
                ))

            # single label – group type only
            label_idx = len(anns)
            anns.append(dict(
                x=x, y=y,
                text=f"<b>{group.count}x</b> block",
                font=dict(family=_FONT, size=13, color=_TEXT_COLOR),
                showarrow=False, xref="x", yref="y", align="center",
            ))

            interaction_groups[group.id] = {
                "x": x,
                "y": y,
                "hw": g_hw,
                "hh": g_hh,
                "shadow_idx": shadow_idx,
                "main_idx": main_idx,
                "label_idx": label_idx,
            }

            hov_x.append(x)
            hov_y.append(y)
            hov_custom.append(f"group:{group.id}")
            hov_txt.append(
                f"<b>{group.name}</b><br>"
                f"<span style='color:#94a3b8'>blocks</span>&nbsp;&nbsp;{group.count}x<br>"
                f"<span style='color:#94a3b8'>params</span>&nbsp;&nbsp;{_fmt_params(group.params)}<br>"
                f"<span style='color:#94a3b8'>in</span>&nbsp;&nbsp;{group.input_shape or '—'}<br>"
                f"<span style='color:#94a3b8'>out</span>&nbsp;&nbsp;{group.output_shape or '—'}<br>"
                f"<span style='color:#d946ef'>[Click to expand]</span>"
            )

        # ── parameter summary box ─────────────────────────────────────
        # Include both visible nodes and group nodes in the parameter calculation
        total_trainable = sum(n.trainable_params for n in graph.nodes.values() if not n.metadata.get("hidden", False))
        total_frozen = sum(n.frozen_params for n in graph.nodes.values() if not n.metadata.get("hidden", False))
        total_trainable += sum(g.trainable_params for g in graph.groups.values())
        total_frozen += sum(g.frozen_params for g in graph.groups.values())
        total_all = total_trainable + total_frozen
        summary_lines = [
            "<b>Parameters</b>",
            f"Total&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{_fmt_params(total_all)}",
            f"Trainable&nbsp;&nbsp;{_fmt_params(total_trainable)}",
            f"Frozen&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;{_fmt_params(total_frozen)}",
        ]
        summary_text = "<br>".join(summary_lines)

        x_min = min(xs) - hw
        y_min = min(ys) - hh

        box_w = _NODE_W * 1.15
        box_h = _NODE_H * 1.40
        bx0 = x_min
        by0 = y_min - box_h - 0.45
        bx1 = bx0 + box_w
        by1 = by0 + box_h

        shapes.append(dict(
            type="rect",
            x0=bx0, y0=by0, x1=bx1, y1=by1,
            fillcolor="#1e293b",
            line=dict(color="#475569", width=1.5),
            layer="above",
        ))
        anns.append(dict(
            x=bx0 + box_w / 2,
            y=by0 + box_h / 2,
            text=summary_text,
            font=dict(family=_FONT, size=11, color="#f1f5f9"),
            showarrow=False, xref="x", yref="y", align="left",
        ))

        fig = go.Figure()
        if hov_x:
            # Larger invisible hit-area so clicking rectangle/text still triggers plotly_click.
            marker_px = max(42, int(max(hw, hh) * ppu * 2.8))
            fig.add_trace(go.Scatter(
                x=hov_x, y=hov_y,
                mode="markers",
                marker=dict(size=marker_px, opacity=0.0, color="rgba(0,0,0,0)"),
                customdata=hov_custom,
                hovertext=hov_txt,
                hoverinfo="text",
                hoverlabel=dict(
                    bgcolor="#1e293b",
                    bordercolor="#475569",
                    font=dict(family=_FONT, size=12, color="#f1f5f9"),
                ),
                showlegend=False,
            ))

        fig.update_layout(
            shapes=shapes,
            annotations=anns + edge_anns,
            meta={"model_show": {"groups": interaction_groups}},
            title=dict(
                text=title or "Neural Network Graph",
                font=dict(family=_FONT, size=18, color="#0f172a"),
                x=0.5, xanchor="center", y=0.98,
            ),
            paper_bgcolor="#ffffff",
            plot_bgcolor="#f8fafc",
            showlegend=False,
            hovermode="closest",
            dragmode="pan",
            width=fig_w,
            height=fig_h,
            margin=dict(l=70, r=70, t=70, b=70),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        )
        return fig

    def show(self, graph: GraphIR, title: str | None = None) -> None:
        self.build_figure(graph, title=title).show(config={"scrollZoom": True})

    def export_html(self, graph: GraphIR, output_path: str, title: str | None = None) -> str:
        import json
        figure = self.build_figure(graph, title=title)
        
        # Serialize graph state for interactive expand/collapse
        graph_state = {
            "nodes": {
                nid: {
                    "id": n.id,
                    "name": n.name,
                    "layer_type": n.layer_type,
                    "params": n.params,
                    "trainable_params": n.trainable_params,
                    "frozen_params": n.frozen_params,
                    "input_shape": n.input_shape,
                    "output_shape": n.output_shape,
                }
                for nid, n in graph.nodes.items()
            },
            "groups": {
                gid: {
                    "id": g.id,
                    "name": g.name,
                    "count": g.count,
                    "node_ids": g.node_ids,
                    "metadata": g.metadata,
                    "params": g.params,
                    "trainable_params": g.trainable_params,
                    "frozen_params": g.frozen_params,
                    "input_shape": g.input_shape,
                    "output_shape": g.output_shape,
                }
                for gid, g in graph.groups.items()
            },
            "edges": [
                {"source": e.source, "target": e.target}
                for e in graph.edges
            ],
            "original_edges": [
                {"source": e.source, "target": e.target}
                for e in (graph.original_edges if graph.original_edges else graph.edges)
            ],
        }
        graph_json = json.dumps(graph_state)
        
        html_string = figure.to_html(include_plotlyjs=True, full_html=True)
        
        # Inject interactive JavaScript
        interactive_js = f"""
<script>
(function() {{
    window.modelShowGraph = {graph_json};
    window.groupExpanded = {{}};
    window.modelShowPlotDiv = null;
    window.modelShowDetailPlotDiv = null;
    window.modelShowDetailTitleDiv = null;
    
    // Setup click handlers when page loads
    document.addEventListener('DOMContentLoaded', function() {{
        setupClickHandlers();
    }});

    function ensureDetailPanel() {{
        var panel = document.getElementById('model-show-detail-panel');
        if (!panel) {{
            panel = document.createElement('div');
            panel.id = 'model-show-detail-panel';
            panel.style.position = 'fixed';
            panel.style.top = '20px';
            panel.style.right = '20px';
            panel.style.width = '540px';
            panel.style.maxWidth = '42vw';
            panel.style.minWidth = '380px';
            panel.style.height = '72vh';
            panel.style.background = '#0f172a';
            panel.style.border = '1px solid #334155';
            panel.style.borderRadius = '12px';
            panel.style.boxShadow = '0 12px 32px rgba(0,0,0,0.28)';
            panel.style.zIndex = '9999';
            panel.style.display = 'none';
            panel.style.overflow = 'hidden';

            var header = document.createElement('div');
            header.style.padding = '10px 14px';
            header.style.borderBottom = '1px solid #334155';
            header.style.display = 'flex';
            header.style.alignItems = 'center';
            header.style.justifyContent = 'space-between';

            var title = document.createElement('div');
            title.id = 'model-show-detail-title';
            title.style.color = '#e2e8f0';
            title.style.fontFamily = 'Segoe UI, Arial, sans-serif';
            title.style.fontSize = '13px';
            title.style.fontWeight = '600';
            title.textContent = 'Group detail';

            var closeBtn = document.createElement('button');
            closeBtn.textContent = 'Close';
            closeBtn.style.background = '#1e293b';
            closeBtn.style.color = '#cbd5e1';
            closeBtn.style.border = '1px solid #334155';
            closeBtn.style.borderRadius = '6px';
            closeBtn.style.padding = '4px 8px';
            closeBtn.style.cursor = 'pointer';
            closeBtn.onclick = function() {{ panel.style.display = 'none'; }};

            header.appendChild(title);
            header.appendChild(closeBtn);

            var plot = document.createElement('div');
            plot.id = 'model-show-detail-plot';
            plot.style.width = '100%';
            plot.style.height = 'calc(100% - 44px)';

            panel.appendChild(header);
            panel.appendChild(plot);
            document.body.appendChild(panel);
        }}

        window.modelShowDetailPlotDiv = document.getElementById('model-show-detail-plot');
        window.modelShowDetailTitleDiv = document.getElementById('model-show-detail-title');
        return panel;
    }}

    function createFloatingDetailPanel(initialTitle) {{
        var panel = document.createElement('div');
        panel.className = 'model-show-floating-detail';
        panel.style.position = 'fixed';
        panel.style.top = (40 + document.querySelectorAll('.model-show-floating-detail').length * 24) + 'px';
        panel.style.right = (30 + document.querySelectorAll('.model-show-floating-detail').length * 18) + 'px';
        panel.style.width = '460px';
        panel.style.maxWidth = '38vw';
        panel.style.minWidth = '320px';
        panel.style.height = '52vh';
        panel.style.background = '#0b1220';
        panel.style.border = '1px solid #334155';
        panel.style.borderRadius = '12px';
        panel.style.boxShadow = '0 12px 32px rgba(0,0,0,0.35)';
        panel.style.zIndex = '10001';
        panel.style.overflow = 'hidden';

        var header = document.createElement('div');
        header.style.padding = '10px 12px';
        header.style.borderBottom = '1px solid #334155';
        header.style.display = 'flex';
        header.style.alignItems = 'center';
        header.style.justifyContent = 'space-between';
        header.style.background = '#0f172a';

        var title = document.createElement('div');
        title.style.color = '#e2e8f0';
        title.style.fontFamily = 'Segoe UI, Arial, sans-serif';
        title.style.fontSize = '13px';
        title.style.fontWeight = '600';
        title.textContent = initialTitle || 'Node detail';

        var closeBtn = document.createElement('button');
        closeBtn.textContent = 'Close';
        closeBtn.style.background = '#1e293b';
        closeBtn.style.color = '#cbd5e1';
        closeBtn.style.border = '1px solid #334155';
        closeBtn.style.borderRadius = '6px';
        closeBtn.style.padding = '4px 8px';
        closeBtn.style.cursor = 'pointer';
        closeBtn.onclick = function() {{ panel.remove(); }};

        header.appendChild(title);
        header.appendChild(closeBtn);

        var body = document.createElement('div');
        body.style.width = '100%';
        body.style.height = 'calc(100% - 44px)';
        body.style.overflow = 'auto';

        panel.appendChild(header);
        panel.appendChild(body);
        document.body.appendChild(panel);

        return {{ panel: panel, title: title, body: body }};
    }}
    
    function setupClickHandlers() {{
        var candidates = Array.prototype.slice.call(document.querySelectorAll('.js-plotly-plot'));
        if (!candidates.length) {{
            var one = document.querySelector('.plotly-graph-div') || document.querySelector('div[id$="plot"]');
            if (one) candidates.push(one);
        }}

        var attached = false;
        for (var i = 0; i < candidates.length; i++) {{
            var gd = candidates[i];
            if (!gd || !gd.on || !gd.data || !gd.data.length) continue;
            // Main graph has at least one trace with customdata entries like node:/group:
            var hasModelTrace = gd.data.some(function(tr) {{
                return tr && tr.customdata && tr.customdata.length;
            }});
            if (!hasModelTrace) continue;

            window.modelShowPlotDiv = gd;
            ensureDetailPanel();
            gd.on('plotly_click', handleNodeClick);
            attached = true;
            break;
        }}

        if (attached) {{
            console.log('[model-show] Interactive graph initialized. Click nodes or groups to open details.');
        }} else {{
            console.warn('[model-show] Could not attach click handlers to Plotly graph.');
        }}
    }}
    
    function handleNodeClick(data) {{
        if (!data.points || !data.points[0]) return;
        
        var point = data.points[0];
        var groupId = resolveGroupId(point);
        if (groupId) {{
            toggleGroupExpand(groupId);
            showGroupInternal(groupId);
            return;
        }}

        var nodeId = resolveNodeId(point);
        if (nodeId) {{
            showNodeExplanation(nodeId);
        }}
    }}

    function resolveGroupId(point) {{
        var tag = point.customdata || '';
        if (typeof tag === 'string' && tag.indexOf('group:') === 0) {{
            return tag.slice(6);
        }}

        var hover = point.hovertext || point.text || '';
        if (typeof hover === 'string' && hover) {{
            for (var gid in window.modelShowGraph.groups) {{
                var g = window.modelShowGraph.groups[gid];
                if (hover.indexOf('<b>' + g.name + '</b>') !== -1 || hover.indexOf(g.name) !== -1) {{
                    return gid;
                }}
            }}
        }}
        return null;
    }}

    function resolveNodeId(point) {{
        var tag = point.customdata || '';
        if (typeof tag === 'string' && tag.indexOf('node:') === 0) {{
            return tag.slice(5);
        }}
        return null;
    }}

    function layerHelp(layerType) {{
        var t = String(layerType || '').toLowerCase();
        var help = {{
            conv2d: {{
                what: "Convoluzione 2D: applica filtri spaziali all'immagine o alle feature map.",
                use: "Usata per estrarre pattern locali (bordi, texture, forme) in CNN."
            }},
            batchnorm2d: {{
                what: "Batch Normalization: normalizza attivazioni per canale durante il training.",
                use: "Stabilizza e accelera l'addestramento, riduce sensibilita all'inizializzazione."
            }},
            layernorm: {{
                what: "Layer Normalization: normalizza all'interno del singolo campione.",
                use: "Comune in Transformer e modelli dove batch size puo variare."
            }},
            relu: {{
                what: "ReLU: attivazione non lineare max(0, x).",
                use: "Introduce non-linearita mantenendo calcolo semplice ed efficiente."
            }},
            silu: {{
                what: "SiLU/Swish: attivazione liscia x * sigmoid(x).",
                use: "Spesso migliora accuratezza in reti moderne come EfficientNet."
            }},
            gelu: {{
                what: "GELU: attivazione non lineare smooth.",
                use: "Molto usata nei Transformer per una gating morbida."
            }},
            adaptiveavgpool2d: {{
                what: "Adaptive Average Pooling: riduce la mappa a dimensione target facendo media.",
                use: "Converte feature map in rappresentazione compatta prima del classificatore."
            }},
            linear: {{
                what: "Layer fully-connected: trasformazione affine y = Wx + b.",
                use: "Tipicamente usata come testa finale per classificazione/regressione."
            }},
            dropout: {{
                what: "Dropout: spegne casualmente neuroni durante training.",
                use: "Regolarizzazione per ridurre overfitting."
            }},
            stochasticdepth: {{
                what: "Stochastic Depth: salta casualmente blocchi residui in training.",
                use: "Regolarizza reti profonde e migliora generalizzazione."
            }},
            input: {{
                what: "Nodo di input: tensore in ingresso alla rete.",
                use: "Punto di partenza del flusso di inferenza."
            }},
            output: {{
                what: "Nodo di output: risultato finale della rete.",
                use: "Usato per prediction/logits/probabilita."
            }}
        }};

        var key = t.replace(/[^a-z0-9]/g, '');
        return help[key] || {{
            what: "Layer neurale che trasforma il tensore in ingresso.",
            use: "Contribuisce alla pipeline di estrazione feature e decisione finale."
        }};
    }}

    function showNodeExplanation(nodeId, detached) {{
        var panel = null;
        var plotDiv = null;
        var titleDiv = null;
        if (detached) {{
            var floating = createFloatingDetailPanel('Node detail');
            panel = floating.panel;
            plotDiv = floating.body;
            titleDiv = floating.title;
        }} else {{
            panel = ensureDetailPanel();
            plotDiv = window.modelShowDetailPlotDiv;
            titleDiv = window.modelShowDetailTitleDiv;
        }}
        var graph = window.modelShowGraph;
        var node = graph.nodes[nodeId];
        if (!node || !plotDiv || !titleDiv) return;

        var info = layerHelp(node.layer_type);
        var params = node.params || 0;
        var inShape = node.input_shape || '—';
        var outShape = node.output_shape || '—';

        titleDiv.textContent = 'Node detail: ' + (node.layer_type || 'Layer');
        panel.style.display = 'block';

        plotDiv.innerHTML =
            '<div style="padding:14px 16px;color:#e2e8f0;font-family:Segoe UI,Arial,sans-serif;line-height:1.45;">' +
                '<div style="font-size:16px;font-weight:700;color:#f8fafc;margin-bottom:8px;">' + (node.layer_type || 'Layer') + '</div>' +
                '<div style="margin-bottom:8px;"><span style="color:#94a3b8;">Nodo:</span> ' + (node.name || node.id) + '</div>' +
                '<div style="margin-bottom:8px;"><span style="color:#94a3b8;">Parametri:</span> ' + params + '</div>' +
                '<div style="margin-bottom:8px;"><span style="color:#94a3b8;">Input shape:</span> ' + inShape + '</div>' +
                '<div style="margin-bottom:12px;"><span style="color:#94a3b8;">Output shape:</span> ' + outShape + '</div>' +
                '<div style="padding:10px;border:1px solid #334155;border-radius:8px;background:#111827;margin-bottom:10px;">' +
                    '<div style="font-weight:600;color:#cbd5e1;margin-bottom:6px;">Descrizione</div>' +
                    '<div style="color:#e2e8f0;">' + info.what + '</div>' +
                '</div>' +
                '<div style="padding:10px;border:1px solid #334155;border-radius:8px;background:#111827;">' +
                    '<div style="font-weight:600;color:#cbd5e1;margin-bottom:6px;">Per cosa viene usato</div>' +
                    '<div style="color:#e2e8f0;">' + info.use + '</div>' +
                '</div>' +
            '</div>';
    }}

    function computeInternalLayout(nodeIds, edges) {{
        var preds = {{}};
        var succs = {{}};
        var inDeg = {{}};
        nodeIds.forEach(function(nid) {{
            preds[nid] = [];
            succs[nid] = [];
            inDeg[nid] = 0;
        }});
        edges.forEach(function(e) {{
            if (!(e.source in preds) || !(e.target in preds)) return;
            succs[e.source].push(e.target);
            preds[e.target].push(e.source);
            inDeg[e.target] += 1;
        }});

        var depth = {{}};
        var queue = nodeIds.filter(function(nid) {{ return inDeg[nid] === 0; }}).sort();
        var visited = new Set();

        while (queue.length > 0) {{
            var nid = queue.shift();
            visited.add(nid);
            var p = preds[nid] || [];
            var maxPredDepth = -1;
            for (var i = 0; i < p.length; i++) {{
                var pd = depth[p[i]];
                if (typeof pd === 'number' && pd > maxPredDepth) maxPredDepth = pd;
            }}
            depth[nid] = maxPredDepth + 1;

            var next = succs[nid] || [];
            for (var j = 0; j < next.length; j++) {{
                var t = next[j];
                inDeg[t] -= 1;
                if (inDeg[t] === 0) queue.push(t);
            }}
            queue.sort();
        }}

        var fallbackDepth = 0;
        for (var k = 0; k < nodeIds.length; k++) {{
            var unk = nodeIds[k];
            if (!(unk in depth)) {{
                fallbackDepth += 1;
                depth[unk] = fallbackDepth;
            }}
            if (depth[unk] > fallbackDepth) fallbackDepth = depth[unk];
        }}

        var layers = {{}};
        nodeIds.forEach(function(nid) {{
            var d = depth[nid] || 0;
            if (!layers[d]) layers[d] = [];
            layers[d].push(nid);
        }});

        var positions = {{}};
        Object.keys(layers).map(function(v) {{ return parseInt(v, 10); }}).sort(function(a, b) {{ return a - b; }}).forEach(function(d) {{
            var layerNodes = layers[d].slice().sort();
            var count = layerNodes.length;
            for (var i = 0; i < count; i++) {{
                var nid = layerNodes[i];
                var x = i - (count - 1) / 2.0;
                var y = -d;
                positions[nid] = {{ x: x, y: y }};
            }}
        }});
        return positions;
    }}

    function showGroupInternal(groupId) {{
        if (!window.Plotly) return;
        var panel = ensureDetailPanel();
        var plotDiv = window.modelShowDetailPlotDiv;
        var titleDiv = window.modelShowDetailTitleDiv;
        var graph = window.modelShowGraph;
        var group = graph.groups[groupId];
        if (!group || !plotDiv || !titleDiv) return;

        var sampleIds = (group.metadata && group.metadata.sample_node_ids) || group.node_ids || [];
        var nodeSet = new Set(sampleIds);
        var nodeIds = Array.from(nodeSet).filter(function(nid) {{ return !!graph.nodes[nid]; }});
        if (nodeIds.length === 0) return;

        var internalEdges = (graph.original_edges || []).filter(function(e) {{
            return nodeSet.has(e.source) && nodeSet.has(e.target);
        }});

        var pos = computeInternalLayout(nodeIds, internalEdges);

        function colorForType(layerType) {{
            var t = String(layerType || 'Layer');
            var hash = 0;
            for (var i = 0; i < t.length; i++) {{
                hash = ((hash << 5) - hash) + t.charCodeAt(i);
                hash |= 0;
            }}
            var hue = Math.abs(hash) % 360;
            return {{ bg: 'hsl(' + hue + ', 64%, 52%)', border: 'hsl(' + hue + ', 70%, 34%)' }};
        }}

        var edgeX = [];
        var edgeY = [];
        internalEdges.forEach(function(e) {{
            var s = pos[e.source];
            var t = pos[e.target];
            if (!s || !t) return;
            edgeX.push(s.x, t.x, null);
            edgeY.push(s.y, t.y, null);
        }});

        var nodeX = [];
        var nodeY = [];
        var nodeIdsForTrace = [];
        var hover = [];
        var detailShapes = [];
        var detailAnns = [];
        var nodeW = 0.95;
        var nodeH = 0.34;
        nodeIds.forEach(function(nid) {{
            var n = graph.nodes[nid];
            var p = pos[nid];
            if (!p || !n) return;
            nodeX.push(p.x);
            nodeY.push(p.y);
            nodeIdsForTrace.push(nid);
            var layerType = n.layer_type || 'Layer';
            var pal = colorForType(layerType);
            detailShapes.push({{
                type: 'rect',
                x0: p.x - nodeW / 2,
                y0: p.y - nodeH / 2,
                x1: p.x + nodeW / 2,
                y1: p.y + nodeH / 2,
                fillcolor: pal.bg,
                line: {{ color: pal.border, width: 1.2 }},
                layer: 'below'
            }});
            detailAnns.push({{
                x: p.x,
                y: p.y,
                text: '<b>' + layerType + '</b>',
                showarrow: false,
                xref: 'x',
                yref: 'y',
                font: {{ color: '#ffffff', size: 10 }},
                align: 'center'
            }});
            hover.push('<b>' + (n.name || nid) + '</b><br>' +
                       '<span style="color:#94a3b8">type</span>&nbsp;&nbsp;' + layerType + '<br>' +
                       '<span style="color:#94a3b8">params</span>&nbsp;&nbsp;' + (n.params || 0));
        }});

        var edgeTrace = {{
            x: edgeX,
            y: edgeY,
            mode: 'lines',
            hoverinfo: 'skip',
            line: {{ color: '#94a3b8', width: 1.2, dash: 'dot' }},
            type: 'scatter'
        }};
        var nodeTrace = {{
            x: nodeX,
            y: nodeY,
            mode: 'markers',
            customdata: nodeIdsForTrace,
            hovertext: hover,
            hoverinfo: 'text',
            marker: {{ size: 24, opacity: 0.0, color: 'rgba(0,0,0,0)' }},
            type: 'scatter'
        }};

        var layout = {{
            paper_bgcolor: '#0f172a',
            plot_bgcolor: '#0f172a',
            shapes: detailShapes,
            annotations: detailAnns,
            margin: {{ l: 20, r: 20, t: 20, b: 20 }},
            xaxis: {{ showgrid: false, zeroline: false, showticklabels: false }},
            yaxis: {{ showgrid: false, zeroline: false, showticklabels: false }},
            hovermode: 'closest',
            dragmode: 'pan'
        }};

        titleDiv.textContent = group.name + '  (' + group.count + 'x, single instance)';
        panel.style.display = 'block';
        Plotly.newPlot(plotDiv, [edgeTrace, nodeTrace], layout, {{ displayModeBar: false, responsive: true, scrollZoom: true }}).then(function() {{
            if (!plotDiv || !plotDiv.on) return;
            if (plotDiv.__modelShowDetailClickBound) return;
            plotDiv.__modelShowDetailClickBound = true;
            plotDiv.on('plotly_click', function(evt) {{
                if (!evt || !evt.points || !evt.points[0]) return;
                var p = evt.points[0];
                var nodeId = p.customdata || null;
                if (nodeId && window.modelShowGraph.nodes && window.modelShowGraph.nodes[nodeId]) {{
                    showNodeExplanation(nodeId, true);
                }}
            }});
        }});
    }}
    
    function toggleGroupExpand(groupId) {{
        var plotDiv = window.modelShowPlotDiv;
        if (!plotDiv || !window.Plotly) return;

        var meta = (plotDiv.layout && plotDiv.layout.meta && plotDiv.layout.meta.model_show) || null;
        var groupMeta = meta && meta.groups ? meta.groups[groupId] : null;
        if (!groupMeta) return;

        var expanded = !window.groupExpanded[groupId];
        window.groupExpanded[groupId] = expanded;

        var scale = expanded ? 1.28 : 1.0;
        var hw = groupMeta.hw * scale;
        var hh = groupMeta.hh * scale;
        var x = groupMeta.x;
        var y = groupMeta.y;

        var updates = {{}};
        updates['shapes[' + groupMeta.shadow_idx + '].x0'] = x - hw + 0.045;
        updates['shapes[' + groupMeta.shadow_idx + '].y0'] = y - hh - 0.055;
        updates['shapes[' + groupMeta.shadow_idx + '].x1'] = x + hw + 0.045;
        updates['shapes[' + groupMeta.shadow_idx + '].y1'] = y + hh - 0.055;

        updates['shapes[' + groupMeta.main_idx + '].x0'] = x - hw;
        updates['shapes[' + groupMeta.main_idx + '].y0'] = y - hh;
        updates['shapes[' + groupMeta.main_idx + '].x1'] = x + hw;
        updates['shapes[' + groupMeta.main_idx + '].y1'] = y + hh;
        updates['shapes[' + groupMeta.main_idx + '].line.width'] = expanded ? 3.2 : 2.4;
        updates['annotations[' + groupMeta.label_idx + '].font.size'] = expanded ? 15 : 13;

        Plotly.relayout(plotDiv, updates);
    }}
}})();
</script>
"""
        
        # Insert the JavaScript before closing </body>
        html_string = html_string.replace("</body>", interactive_js + "</body>")
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_string)
        
        return output_path
