"""Node/edge construction for the tripartite cluster graph (streamlit-agraph)."""
from __future__ import annotations

import math
import re
import textwrap

import pandas as pd
from streamlit_agraph import Config, Edge, Node

GAP = 45            # px between neighbouring nodes
ROW_OFFSET = 220    # vertical gap between the human row and the other layers
FONT_SIZE = 38

# Bin -> label noun, legend text, fill, border
BIN_STYLE = {
    "human":    dict(noun="human studies",    legend="Non-Clinical Human VA Study Clusters",  fill="#1d6fa4", border="#4a90d9"),
    "clinical": dict(noun="clinical studies", legend="Clinical VA Study Clusters",            fill="#177a5e", border="#1fad80"),
    "animal":   dict(noun="animal studies",   legend="Non-Clinical Animal VA Study Clusters", fill="#7a4fb5", border="#a47dd6"),
    "non_va":   dict(noun="non-VA studies",   legend="Non-VA Study Clusters",                 fill="#696969", border="#a9a9a9"),
}


def _node_size(row: pd.Series) -> float:
    """Scale counts into prominent node sizes while preserving their ratios."""
    return max(48, 20 + 10 * float(row["count"]) ** 0.5)


def _node(row, bin_name: str, x: float, y: float) -> Node:
    style = BIN_STYLE[bin_name]
    size = _node_size(row)
    cluster_id = str(row["Cluster"])
    cluster_id_match = re.search(r"\(Cluster\s+(\d+)", cluster_id)
    label = cluster_id_match.group(1) if cluster_id_match else cluster_id
    font = {"size": FONT_SIZE}
    if bin_name == "human":
        label = textwrap.fill(label, width=10, break_long_words=False, break_on_hyphens=False)
        font["vadjust"] = -(size + FONT_SIZE) * 2.5
        font["align"] = "left"
        font["angle"] = -18

    return Node(
        id=row["Cluster"],
        label=label,
        size=size,
        x=x,
        y=y,
        color={
            "background": style["fill"],
            "border": style["border"],
            "highlight": {"background": "#4a90d9", "border": "#82b8f0"},           
        },
        opacity=0.5,
        group=bin_name,
        font=font,
    )


def _place_nodes(df_nodes: pd.DataFrame) -> list[Node]:
    nodes: list[Node] = []

    # Human: stagger between two horizontal axes to separate long wrapped labels.
    # Reserve extra room for node size, font height, and the negative vadjust.
    human_rows = df_nodes[df_nodes["Bin"] == "human"]
    x_cursor = 0
    human_max_size = 0
    for idx, (_, row) in enumerate(human_rows.iterrows()):
        sz = _node_size(row)
        human_max_size = max(human_max_size, sz)
        x = x_cursor + sz
        y = 0 if idx % 2 == 0 else -200
        nodes.append(_node(row, "human", x, y))
        x_cursor = x + sz + GAP
    row_end = x_cursor

    # Non-VA: arrange nodes around a circle above the human row.
    non_va_rows = df_nodes[df_nodes["Bin"] == "non_va"]
    non_va_count = len(non_va_rows)


    # Clinical / animal: diagonal cascades below the human row.
    # Clinical starts at the left and steps right, animal starts at the
    # right end of the human row and steps left.
    for bin_name, x_start, direction in (("clinical", 0, 1), ("animal", row_end, -1)):
        x_cursor, y_cursor = x_start, ROW_OFFSET
        for _, row in df_nodes[df_nodes["Bin"] == bin_name].iterrows():
            sz = _node_size(row)
            x = x_cursor + direction * sz
            y = y_cursor + sz
            nodes.append(_node(row, bin_name, x, y))
            x_cursor = x + direction * (sz + GAP)
            y_cursor = y + sz + GAP

    if nodes:
        min_x = min(node.x - node.size for node in nodes)
        max_x = max(node.x + node.size for node in nodes)
        min_y = min(node.y - node.size for node in nodes)
        max_y = max(node.y + node.size for node in nodes)
        center_x = (min_x + max_x) / 2
        center_y = (min_y + max_y) / 2
        for node in nodes:
            node.x -= center_x
            node.y -= center_y
        print(center_x)
        print(center_y)

    if non_va_count:
        max_size = max(_node_size(row) for _, row in non_va_rows.iterrows())
        radius = (
            (max_size * 2 + GAP) / (2 * math.sin(math.pi / non_va_count))
            if non_va_count > 1
            else 0
        )
        #center_x = row_end / 2
        #center_y = -(radius + max_size + human_max_size + GAP)

        #center_x = row_end/2
        #center_y = -radius
        for idx, (_, row) in enumerate(non_va_rows.iterrows()):
            angle = -math.pi / 2 + 2 * math.pi * idx / non_va_count
            x = center_x + radius * math.cos(angle)
            y = center_y + radius * math.sin(angle)
            nodes.append(_node(row, "non_va", x, y))


    return nodes


def build_graph(df_nodes: pd.DataFrame, df_edges: pd.DataFrame, top_edge_frac: float = 0.3):
    """Return (nodes, edges, config) for agraph.

    Only the strongest `top_edge_frac` of edges (by citation count) are drawn.
    """
    #df_nodes = df_nodes[df_nodes.Bin!='non_va']
    #df_edges = df_edges[(df_edges.Source_cluster.isin(df_nodes.Cluster.values)) & (df_edges.Target_cluster.isin(df_nodes.Cluster.values))]
    
    df_nodes.sort_values(by=['Bin', 'count'], inplace=True)
    nodes = _place_nodes(df_nodes)

    keep = df_edges.nlargest(int(len(df_edges) * top_edge_frac), "count")
    #keep = df_edges.copy()
    edges = []
    for _, r in keep.iterrows():
        source = str(r["Source_cluster"])
        target = str(r["Target_cluster"])
        count = int(r["count"])
        edges.append(
            Edge(
                source=source,
                target=target,
                type="CURVE_SMOOTH",
                width=count,
                color={"color": "#252d3d", "highlight": "#4a90d9", "opacity": 0.1},
                title=f"{source} → {target} · {count} citations",
            )
        )

    config = Config(
        directed=True,
        physics=False,
        staticGraphWithDragAndDrop=False,
        nodeHighlightBehavior=True,
        highlightColor="#4a90d9",
        node={
            "shape": "dot",
            "labelProperty": "label",
            "fontColor": "#f8fafc",
            "fontSize": FONT_SIZE,
            "renderLabel": True,
        },
        link={"highlightColor": "#4a90d9"},
        interaction={
        "zoomView": False,    # Disables scroll-to-zoom and double-click zoom
        "dragView": True,     # Keeps panning/dragging enabled (set False to disable)
        "dragNodes": True,    # Allows users to move individual nodes
        "selectable": True,
        },
        height=700,
        width="100%",
        background="#13181f",
        hierarchical=False,
    )
    return nodes, edges, config
