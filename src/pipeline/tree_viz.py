"""Decision tree collapsing (merging same-class sibling leaves) and clean plotting."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def collapse_tree(clf, feature_names: list[str], X=None, y=None, class_names=None) -> tuple[dict, int]:
    """Convert fitted sklearn DecisionTreeClassifier into a collapsed tree dict.

    Cascading display-pruning rule:
    Whenever both children of an internal node are leaves predicting the SAME class,
    they are merged into their parent, turning the parent into a leaf with that class
    label. Applied bottom-up so no same-class split remains anywhere in the tree.
    """
    if class_names is None:
        class_names = ["SBQ-R screen-negative", "SBQ-R screen-positive"]

    t = clf.tree_
    if X is not None and y is not None:
        d_mat = clf.decision_path(X)
        y_oh = np.zeros((len(y), clf.n_classes_), dtype=float)
        y_oh[np.arange(len(y)), y] = 1.0
        node_counts = np.asarray(d_mat.T @ y_oh)
        values = [[int(round(v)) for v in row] for row in node_counts]
    else:
        values = [
            [round(float(v) * t.weighted_n_node_samples[i], 1) for v in t.value[i][0]]
            for i in range(t.node_count)
        ]

    counter = [0]
    pruned = [0]

    def build(node_id: int) -> dict:
        pred = int(np.argmax(t.value[node_id][0]))
        node = {
            "id": counter[0],
            "samples": int(t.n_node_samples[node_id]),
            "pred": pred,
            "class_name": class_names[pred],
            "gini": round(float(t.impurity[node_id]), 3),
            "value": values[node_id],
        }
        counter[0] += 1
        if t.children_left[node_id] == -1:
            node["leaf"] = True
            return node
        node["feature"] = feature_names[t.feature[node_id]]
        node["thresh"] = round(float(t.threshold[node_id]), 2)
        node["left"] = build(int(t.children_left[node_id]))
        node["right"] = build(int(t.children_right[node_id]))
        node["leaf"] = False
        return node

    def merge(nd: dict) -> dict:
        if nd.get("leaf"):
            return nd
        nd["left"] = merge(nd["left"])
        nd["right"] = merge(nd["right"])
        if (
            nd["left"].get("leaf")
            and nd["right"].get("leaf")
            and nd["left"]["pred"] == nd["right"]["pred"]
        ):
            merged_pred = nd["left"]["pred"]
            nd["pred"] = merged_pred
            nd["class_name"] = class_names[merged_pred]
            nd["pruned_note"] = f"Merged same-class leaves ({nd['feature']} <= {nd['thresh']})"
            nd["leaf"] = True
            del nd["left"]
            del nd["right"]
            pruned[0] += 1
        return nd

    return merge(build(0)), pruned[0]


def collapsed_tree_to_text(tree_dict: dict, indent: str = "") -> str:
    """Format collapsed tree dict as readable rule text (class labels on leaves only)."""
    if tree_dict.get("leaf"):
        return f"{indent}|--- class: {tree_dict['class_name']}  (n={tree_dict['samples']}, value={tree_dict['value']})\n"
    feat = tree_dict["feature"]
    thr = tree_dict["thresh"]
    out = f"{indent}|--- {feat} <= {thr:.2f}  (n={tree_dict['samples']})\n"
    out += collapsed_tree_to_text(tree_dict["left"], indent + "|   ")
    out += f"{indent}|--- {feat} >  {thr:.2f}\n"
    out += collapsed_tree_to_text(tree_dict["right"], indent + "|   ")
    return out


def _compute_layout(node: dict) -> tuple[dict, int, int]:
    """Assign (x, y) coordinates to each node of a collapsed tree."""
    pos = {}
    leaf_x = [0]
    max_depth = [0]

    def dfs(nd: dict, depth: int) -> float:
        max_depth[0] = max(max_depth[0], depth)
        if nd.get("leaf"):
            x = float(leaf_x[0])
            leaf_x[0] += 1
            pos[nd["id"]] = (x, -float(depth))
            return x
        xl = dfs(nd["left"], depth + 1)
        xr = dfs(nd["right"], depth + 1)
        x = 0.5 * (xl + xr)
        pos[nd["id"]] = (x, -float(depth))
        return x

    dfs(node, 0)
    return pos, max(leaf_x[0], 1), max_depth[0]


def _node_facecolor(nd: dict) -> tuple[str, str]:
    """Return (fill_color, edge_color) matching class dominance with soft, high-contrast pastels."""
    c0, c1 = nd["value"][0], nd["value"][1]
    tot = max(c0 + c1, 1)
    if nd.get("leaf"):
        if nd["pred"] == 1:
            alpha = 0.25 + 0.55 * (c1 / tot)
            return (1.0, 0.92 - 0.22 * alpha, 0.90 - 0.24 * alpha), "#dc2626"
        alpha = 0.25 + 0.55 * (c0 / tot)
        return (0.90 - 0.22 * alpha, 0.95 - 0.14 * alpha, 1.0), "#2563eb"
    return "#f8fafc", "#334155"


def plot_collapsed_tree(
    clf,
    feature_names: list[str],
    X,
    y,
    title: str,
    save_base: Path | None = None,
    class_names=None,
    ax=None,
    fontsize: float = 9.2,
) -> tuple[dict, int]:
    """Render a compact, readable collapsed decision tree with leaf-only class labels."""
    if class_names is None:
        class_names = ["SBQ-R screen-negative", "SBQ-R screen-positive"]

    tree_dict, n_pruned = collapse_tree(clf, feature_names, X=X, y=y, class_names=class_names)
    pos, n_leaves, max_d = _compute_layout(tree_dict)

    own_fig = ax is None
    if own_fig:
        w = max(8.0, min(16.5, n_leaves * 2.45 + 1.0))
        h = max(4.2, min(8.2, (max_d + 1) * 1.45 + 0.8))
        fig, ax = plt.subplots(figsize=(w, h), dpi=220, constrained_layout=True)
    else:
        fig = ax.figure

    ax.set_axis_off()
    ax.set_xlim(-0.48, n_leaves - 0.52)
    ax.set_ylim(-max_d - 0.38, 0.35)

    def draw_edges(nd: dict):
        if nd.get("leaf"):
            return
        x0, y0 = pos[nd["id"]]
        for child, lbl, col in [
            (nd["left"], "True (<=)", "#0f766e"),
            (nd["right"], "False (>)", "#b91c1c"),
        ]:
            x1, y1 = pos[child["id"]]
            ax.plot([x0, x1], [y0, y1], color="#64748b", lw=1.6, zorder=1)
            mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1) + 0.03
            ax.text(
                mx,
                my,
                lbl,
                ha="center",
                va="center",
                fontsize=max(fontsize - 1.2, 7.2),
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cbd5e1", lw=0.7, alpha=0.96),
                zorder=2,
            )
            draw_edges(child)

    def draw_nodes(nd: dict):
        x, y_pos = pos[nd["id"]]
        fc, ec = _node_facecolor(nd)
        total = max(sum(nd["value"]), 1)
        v_pct = [round(100.0 * v / total, 1) for v in nd["value"]]
        if nd.get("leaf"):
            txt = (
                f"{nd['class_name']}\n"
                f"n = {nd['samples']} ({100.0 * nd['samples'] / len(y):.1f}%)\n"
                f"[- / +] = {nd['value']} ({v_pct[0]}% / {v_pct[1]}%)"
            )
            fw = "bold"
        else:
            txt = (
                f"{nd['feature']} <= {nd['thresh']:.2f}\n"
                f"n = {nd['samples']} ({100.0 * nd['samples'] / len(y):.1f}%) | [- / +] = {nd['value']}"
            )
            fw = "semibold"

        ax.text(
            x,
            y_pos,
            txt,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=fw,
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.42", fc=fc, ec=ec, lw=1.5),
            zorder=3,
        )
        if not nd.get("leaf"):
            draw_nodes(nd["left"])
            draw_nodes(nd["right"])

    draw_edges(tree_dict)
    draw_nodes(tree_dict)
    ax.set_title(title.replace("{merged}", str(n_pruned)), fontsize=fontsize + 1.5, fontweight="bold", pad=8)

    if own_fig and save_base is not None:
        save_base.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_base.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.08)
        fig.savefig(save_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
        fig.savefig(save_base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)

    return tree_dict, n_pruned
