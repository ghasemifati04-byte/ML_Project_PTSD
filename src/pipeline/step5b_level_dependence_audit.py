"""Step 5B: Cross-Level Conditional Dependence Audit (L1 -> L2 -> L3) & Level-3 / PTCI_23 Deep Dive.

Directly answers two questions raised on the 1,000-iteration MC CCP-pruning audit (FULL_65, Target_4Q):
  1. Are features selected at Level 1, Level 2, and Level 3 statistically independent or conditionally dependent?
     -> Computes exact P(L2 | L1), P(L2_left | L1), P(L2_right | L1), P(L3 | L2), P(L3 | L1 -> L2),
        plus Chi-square test, Cramér's V, Normalized Mutual Information (NMI), and Monte Carlo permutation p-values.
  2. Why are Level-3 counts much lower, where did the remaining features go, and why does PTCI_23 stand out at Level 3?
     -> Quantifies pruning attrition (trees reaching L1/L2/L3), branch-purity stopping (avg nodes per level),
        long-tail fragmentation across all 65 features, node sample sizes at L3, and the exact parent paths
        leading to PTCI_23 (and other top L3 splits).

Runs standalone using the existing processed dataset (identical random seeds to step5_mc_pruning_audit.py):
    python step5b_level_dependence_audit.py
  or:
    python -m <package>.step5b_level_dependence_audit
"""

from collections import Counter, defaultdict
from pathlib import Path
import importlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier

# Bulletproof imports (works both standalone and as package module)
if __package__:
    from .config import DATA_PROCESSED_DIR, FULL_65, OUT_ROOT, RANDOM_STATE
else:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from config import DATA_PROCESSED_DIR, FULL_65, OUT_ROOT, RANDOM_STATE

N_ITER = 1000
N_PERM_TEST = 5000


def _load_df() -> pd.DataFrame:
    csv_path = DATA_PROCESSED_DIR / "ptsd_pipeline_data.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if len(df) == 80 and all(c in df.columns for c in FULL_65 + ["Target_4Q"]):
            print(f"[Step 5B] Loaded processed dataset: {csv_path}")
            return df
    # Fallback to step1
    if __package__:
        mod = importlib.import_module(".step1_prepare_data", package=__package__)
        return mod.prepare_dataset(save=True)
    this_dir = Path(__file__).resolve().parent
    if (this_dir / "__init__.py").exists():
        sys.path.insert(0, str(this_dir.parent))
        mod = importlib.import_module(f"{this_dir.name}.step1_prepare_data")
        return mod.prepare_dataset(save=True)
    raise FileNotFoundError(f"Could not find processed dataset at {csv_path}")


def _prune_entropy_tree(X_fit, y_fit, X_val, y_val, val_metric: str, seed: int) -> DecisionTreeClassifier:
    """Identical pruning rule to step5_mc_pruning_audit.py (largest ccp_alpha on ties)."""
    base = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=1, random_state=seed)
    path = base.cost_complexity_pruning_path(X_fit, y_fit)
    alphas = np.unique(np.maximum(path.ccp_alphas, 0.0))
    best_sc, best_clf = -1.0, None
    both_val = len(np.unique(y_val)) == 2
    for a in alphas:
        clf = DecisionTreeClassifier(
            criterion="entropy", min_samples_leaf=1, ccp_alpha=float(a), random_state=seed
        ).fit(X_fit, y_fit)
        pv = clf.predict(X_val)
        sc = balanced_accuracy_score(y_val, pv) if (val_metric == "balanced_accuracy" and both_val) else accuracy_score(y_val, pv)
        if sc >= best_sc - 1e-12:
            best_sc, best_clf = sc, clf
    return best_clf


def _extract_tree_paths(clf: DecisionTreeClassifier, feature_names: list[str]) -> dict:
    """Extract exact parent-child edges (L1->L2, L2->L3, L1->L2->L3) with branch side, threshold, and node n."""
    t = clf.tree_
    out = {
        "depth": int(clf.get_depth()),
        "n_leaves": int(clf.get_n_leaves()),
        "l1_feat": None,
        "l1_thr": np.nan,
        "l1_edges": [],     # (l1_feat, side_12, l2_feat, l2_thr, l2_n)
        "l2_l3_edges": [],  # (l1_feat, side_12, l2_feat, side_23, l3_feat, l3_thr, l3_n, l3_neg, l3_pos)
        "l2_count": 0,
        "l3_count": 0,
        "l1_child_leaf_sides": [],  # which side(s) of L1 terminated immediately as leaf
    }
    if t.children_left[0] == -1:
        return out

    f1 = feature_names[int(t.feature[0])]
    out["l1_feat"] = f1
    out["l1_thr"] = float(t.threshold[0])

    for side12, c2 in [("L(<=)", int(t.children_left[0])), ("R(>)", int(t.children_right[0]))]:
        if t.children_left[c2] == -1:
            out["l1_child_leaf_sides"].append(side12)
            continue
        f2 = feature_names[int(t.feature[c2])]
        thr2 = float(t.threshold[c2])
        n2 = int(t.n_node_samples[c2])
        out["l2_count"] += 1
        out["l1_edges"].append((f1, side12, f2, thr2, n2))

        for side23, c3 in [("L(<=)", int(t.children_left[c2])), ("R(>)", int(t.children_right[c2]))]:
            if t.children_left[c3] == -1:
                continue
            f3 = feature_names[int(t.feature[c3])]
            thr3 = float(t.threshold[c3])
            n3 = int(t.n_node_samples[c3])
            # Node class counts from sklearn tree_.value (weighted proportions * n_node_samples)
            val3 = t.value[c3][0]
            neg3 = int(round(float(val3[0]) * n3)) if val3.sum() <= 1.01 else int(round(float(val3[0])))
            pos3 = n3 - neg3
            out["l3_count"] += 1
            out["l2_l3_edges"].append((f1, side12, f2, side23, f3, thr3, n3, neg3, pos3))

    return out


def _independence_test(parent_seq: list[str], child_seq: list[str], seed: int = RANDOM_STATE) -> dict:
    """Test statistical independence between parent and child split features (Chi2, Cramer's V, NMI, perm p)."""
    if len(parent_seq) == 0:
        return {"n_edges": 0}
    ct = pd.crosstab(pd.Series(parent_seq, name="Parent"), pd.Series(child_seq, name="Child"))
    chi2_obs, p_chi2, dof, _ = stats.chi2_contingency(ct.values)
    n = ct.values.sum()
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2_obs / (n * min_dim))) if (n > 0 and min_dim > 0) else 0.0
    nmi_obs = float(normalized_mutual_info_score(parent_seq, child_seq))

    # Exact Monte Carlo permutation test on NMI (robust even for sparse contingency tables!)
    rng = np.random.default_rng(seed)
    c_arr = np.array(child_seq)
    p_arr = np.array(parent_seq)
    ge_cnt = 0
    for _ in range(N_PERM_TEST):
        if normalized_mutual_info_score(p_arr, rng.permutation(c_arr)) >= nmi_obs - 1e-12:
            ge_cnt += 1
    p_perm = (ge_cnt + 1) / (N_PERM_TEST + 1)

    return {
        "n_edges": int(n),
        "n_parent_uniq": int(ct.shape[0]),
        "n_child_uniq": int(ct.shape[1]),
        "chi2": round(float(chi2_obs), 2),
        "dof": int(dof),
        "p_chi2_asymp": float(p_chi2),
        "cramers_v": round(cramers_v, 4),
        "nmi": round(nmi_obs, 4),
        "p_perm_nmi": round(float(p_perm), 5),
    }


def analyze_protocol(df: pd.DataFrame, out_dir: Path, protocol_name: str, sampling: str, val_metric: str) -> dict:
    """Run exact 1,000-iteration protocol and analyze L1->L2->L3 conditional dependence + Level-3 anatomy."""
    X = df[FULL_65].values.astype(float)
    y = df["Target_4Q"].values.astype(int)
    n = len(y)
    n_train = int(round(0.80 * n))
    n_fit = int(round(0.80 * n_train))
    rng = np.random.default_rng(RANDOM_STATE)

    l1_edges_all = []
    l2_l3_edges_all = []
    depths = []
    l2_node_counts_per_tree = []
    l3_node_counts_per_tree = []
    l1_leaf_side_counter = Counter()
    l1_counter = Counter()
    l3_node_samples = []
    l3_all_feats = Counter()

    for i in range(N_ITER):
        seed_i = RANDOM_STATE + i
        if sampling == "unstrat":
            perm = rng.permutation(n)
            tr_pool = perm[:n_train]
            in_perm = rng.permutation(len(tr_pool))
            fit_idx = tr_pool[in_perm[:n_fit]]
            val_idx = tr_pool[in_perm[n_fit:]]
        else:
            sss_o = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed_i)
            tr_pool, _ = next(sss_o.split(X, y))
            sss_i = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed_i + 10000)
            f_rel, v_rel = next(sss_i.split(X[tr_pool], y[tr_pool]))
            fit_idx, val_idx = tr_pool[f_rel], tr_pool[v_rel]

        clf = _prune_entropy_tree(X[fit_idx], y[fit_idx], X[val_idx], y[val_idx], val_metric=val_metric, seed=seed_i)
        info = _extract_tree_paths(clf, FULL_65)
        depths.append(info["depth"])
        l2_node_counts_per_tree.append(info["l2_count"])
        l3_node_counts_per_tree.append(info["l3_count"])
        if info["l1_feat"] is not None:
            l1_counter[info["l1_feat"]] += 1
            for s in info["l1_child_leaf_sides"]:
                l1_leaf_side_counter[(info["l1_feat"], s)] += 1
        l1_edges_all.extend(info["l1_edges"])
        l2_l3_edges_all.extend(info["l2_l3_edges"])
        for e in info["l2_l3_edges"]:
            l3_all_feats[e[4]] += 1
            l3_node_samples.append(e[6])

    prefix = f"dep_{protocol_name}"

    # 1. Independence Tests: L1->L2, L2->L3, and (L1->L2)->L3
    e12_df = pd.DataFrame(l1_edges_all, columns=["L1", "Side_12", "L2", "L2_Thresh", "L2_n"])
    e123_df = pd.DataFrame(
        l2_l3_edges_all,
        columns=["L1", "Side_12", "L2", "Side_23", "L3", "L3_Thresh", "L3_n", "L3_Neg", "L3_Pos"],
    )
    e123_df["L1_to_L2"] = e123_df["L1"] + " " + e123_df["Side_12"] + " -> " + e123_df["L2"]

    tests = [
        {"Transition": "L1 -> L2 (all edges)", **_independence_test(e12_df["L1"].tolist(), e12_df["L2"].tolist(), seed=101)},
        {"Transition": "L1+Side -> L2", **_independence_test((e12_df["L1"] + "_" + e12_df["Side_12"]).tolist(), e12_df["L2"].tolist(), seed=102)},
        {"Transition": "L2 -> L3 (all edges)", **_independence_test(e123_df["L2"].tolist(), e123_df["L3"].tolist(), seed=103)},
        {"Transition": "L1 -> L3 (indirect)", **_independence_test(e123_df["L1"].tolist(), e123_df["L3"].tolist(), seed=104)},
        {"Transition": "(L1->L2) -> L3", **_independence_test(e123_df["L1_to_L2"].tolist(), e123_df["L3"].tolist(), seed=105)},
    ]
    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(out_dir / f"{prefix}_independence_tests.csv", index=False, encoding="utf-8-sig")

    # 2. Exact Conditional Transition Table P(L2 | L1) for Top L1 Roots
    top_l1 = [f for f, _ in l1_counter.most_common(6)]
    trans_rows = []
    for f1 in top_l1:
        n_trees_f1 = l1_counter[f1]
        sub = e12_df[e12_df["L1"] == f1]
        n_left_leaf = l1_leaf_side_counter[(f1, "L(<=)")]
        n_right_leaf = l1_leaf_side_counter[(f1, "R(>)")]
        top_l2_for_f1 = sub.groupby(["Side_12", "L2"]).size().sort_values(ascending=False).head(8)
        for (side12, f2), cnt in top_l2_for_f1.items():
            sub_side = sub[sub["Side_12"] == side12]
            trans_rows.append(
                {
                    "L1_Root": f1,
                    "L1_Trees": n_trees_f1,
                    "L1_Left_Leaf_Pct": round(n_left_leaf / n_trees_f1 * 100.0, 1),
                    "L1_Right_Leaf_Pct": round(n_right_leaf / n_trees_f1 * 100.0, 1),
                    "Branch_Side": side12,
                    "L2_Feature": f2,
                    "Edge_Count": int(cnt),
                    "Pct_of_L1_Trees": round(cnt / n_trees_f1 * 100.0, 1),
                    "Pct_of_Branch_Splits": round(cnt / len(sub_side) * 100.0, 1) if len(sub_side) else 0.0,
                }
            )
    trans_df = pd.DataFrame(trans_rows)
    trans_df.to_csv(out_dir / f"{prefix}_L1_to_L2_conditional.csv", index=False, encoding="utf-8-sig")

    # 3. Deep Dive on PTCI_23 and Top-5 Level-3 Features: Exact Parent Pathways (L1 -> L2 -> L3)
    ptci23_sub = e123_df[e123_df["L3"] == "PTCI_23"].copy()
    ptci23_paths = (
        ptci23_sub.groupby(["L1", "Side_12", "L2", "Side_23"])
        .agg(
            Count=("L3", "size"),
            Mean_Node_n=("L3_n", "mean"),
            Median_Node_n=("L3_n", "median"),
            Mean_Pos_Count=("L3_Pos", "mean"),
            Mean_Neg_Count=("L3_Neg", "mean"),
            Median_Thresh=("L3_Thresh", "median"),
        )
        .sort_values("Count", ascending=False)
        .reset_index()
    )
    if len(ptci23_paths) > 0:
        ptci23_paths["Pct_of_All_PTCI23"] = np.round(ptci23_paths["Count"] / len(ptci23_sub) * 100.0, 1)
        ptci23_paths["Mean_Node_n"] = ptci23_paths["Mean_Node_n"].round(1)
        ptci23_paths["Mean_Pos_Count"] = ptci23_paths["Mean_Pos_Count"].round(1)
        ptci23_paths["Mean_Neg_Count"] = ptci23_paths["Mean_Neg_Count"].round(1)
    ptci23_paths.to_csv(out_dir / f"{prefix}_PTCI23_parent_pathways.csv", index=False, encoding="utf-8-sig")

    # Top full 3-level pathways (L1 -> L2 -> L3) overall
    top_3paths = (
        e123_df.groupby(["L1", "Side_12", "L2", "Side_23", "L3"])
        .agg(
            Count=("L3", "size"),
            Mean_L3_n=("L3_n", "mean"),
            Median_L3_Thresh=("L3_Thresh", "median"),
        )
        .sort_values("Count", ascending=False)
        .reset_index()
    )
    top_3paths["Mean_L3_n"] = top_3paths["Mean_L3_n"].round(1)
    top_3paths.head(30).to_csv(out_dir / f"{prefix}_top30_L1_L2_L3_pathways.csv", index=False, encoding="utf-8-sig")

    # 4. Level-3 Anatomy & Long-Tail Summary ("Why is Level 3 so sparse and where did the rest go?")
    depth_dist = Counter(depths)
    l2_dist = Counter(l2_node_counts_per_tree)
    l3_dist = Counter(l3_node_counts_per_tree)
    l3_feats_sorted = l3_all_feats.most_common()
    tot_l3_nodes = sum(l3_all_feats.values())
    top1_name = l3_feats_sorted[0][0] if l3_feats_sorted else "None"
    top1_cnt = l3_feats_sorted[0][1] if l3_feats_sorted else 0
    top5_cnt = sum(c for _, c in l3_feats_sorted[:5])
    top12_cnt = sum(c for _, c in l3_feats_sorted[:12])
    tail_cnt = tot_l3_nodes - top12_cnt

    anatomy = pd.DataFrame(
        [
            {"Metric": "Total trees", "Value": N_ITER},
            {"Metric": "Depth 0 (pruned to majority leaf)", "Value": depth_dist[0]},
            {"Metric": "Depth 1 (stops after L1)", "Value": depth_dist[1]},
            {"Metric": "Depth 2 (stops after L2)", "Value": depth_dist[2]},
            {"Metric": "Depth >= 3 (reaches L3)", "Value": sum(v for k, v in depth_dist.items() if k >= 3)},
            {"Metric": "L2 node count distribution (0 / 1 / 2 nodes per tree)", "Value": f"{l2_dist[0]} / {l2_dist[1]} / {l2_dist[2]}"},
            {"Metric": "L3 node count distribution (0 / 1 / 2 / 3 / 4 nodes per tree)", "Value": f"{l3_dist[0]} / {l3_dist[1]} / {l3_dist[2]} / {l3_dist[3]} / {l3_dist[4]}"},
            {"Metric": "Total L3 split nodes across 1,000 trees", "Value": tot_l3_nodes},
            {"Metric": "Unique features appearing at L3 (out of 65)", "Value": len(l3_feats_sorted)},
            {"Metric": "L3 node sample size n (Mean / Median / IQR)", "Value": f"{np.mean(l3_node_samples):.1f} / {np.median(l3_node_samples):.1f} / [{np.percentile(l3_node_samples, 25):.0f}, {np.percentile(l3_node_samples, 75):.0f}]"},
            {"Metric": f"Rank-1 L3 feature ({top1_name}) share of all L3 nodes", "Value": f"{top1_cnt}/{tot_l3_nodes} ({top1_cnt/max(tot_l3_nodes,1)*100:.1f}%)"},
            {"Metric": "Top-5 L3 features share of all L3 nodes", "Value": f"{top5_cnt}/{tot_l3_nodes} ({top5_cnt/tot_l3_nodes*100:.1f}%)"},
            {"Metric": "Top-12 L3 features share (plotted in bar chart)", "Value": f"{top12_cnt}/{tot_l3_nodes} ({top12_cnt/tot_l3_nodes*100:.1f}%)"},
            {"Metric": f"Hidden Long-Tail ({max(len(l3_feats_sorted)-12, 0)} other features NOT in Top-12 chart)", "Value": f"{tail_cnt}/{tot_l3_nodes} ({tail_cnt/max(tot_l3_nodes,1)*100:.1f}%)"},
        ]
    )
    anatomy.to_csv(out_dir / f"{prefix}_level3_anatomy_summary.csv", index=False, encoding="utf-8-sig")

    # 5. Visualization A: Conditional Heatmap P(L2 | L1)
    top_l1_plot = [f for f, _ in l1_counter.most_common(6)]
    top_l2_plot = [f for f, _ in Counter(e12_df["L2"]).most_common(10)]
    mat_pct = np.zeros((len(top_l1_plot), len(top_l2_plot)), dtype=float)
    mat_cnt = np.zeros((len(top_l1_plot), len(top_l2_plot)), dtype=int)
    for r_i, f1 in enumerate(top_l1_plot):
        sub1 = e12_df[e12_df["L1"] == f1]
        denom = max(l1_counter[f1], 1)
        for c_j, f2 in enumerate(top_l2_plot):
            cnt = int((sub1["L2"] == f2).sum())
            mat_cnt[r_i, c_j] = cnt
            mat_pct[r_i, c_j] = cnt / denom * 100.0

    t12 = tests[0]
    fig, ax = plt.subplots(figsize=(11.2, 5.2), dpi=200, constrained_layout=True)
    im = ax.imshow(mat_pct, cmap="YlGnBu", vmin=0, vmax=max(45.0, float(mat_pct.max())))
    ax.set_xticks(np.arange(len(top_l2_plot)))
    ax.set_xticklabels(top_l2_plot, rotation=30, ha="right", fontsize=9.2)
    ax.set_yticks(np.arange(len(top_l1_plot)))
    ax.set_yticklabels([f"{f1} (n={l1_counter[f1]})" for f1 in top_l1_plot], fontsize=9.2)
    for r_i in range(len(top_l1_plot)):
        for c_j in range(len(top_l2_plot)):
            v = mat_pct[r_i, c_j]
            c = mat_cnt[r_i, c_j]
            txt_col = "white" if v >= 26 else "#0f172a"
            ax.text(c_j, r_i, f"{v:.1f}%\n({c})", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if v >= 15 else "normal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("% of trees with given L1 root that split on L2 feature", fontsize=9)
    ax.set_title(
        f"Conditional Dependence Matrix P(Level 2 | Level 1) — {protocol_name}\n"
        f"Independence test (all L1→L2 edges, n={t12['n_edges']}): χ²={t12['chi2']}, Cramér's V={t12['cramers_v']:.3f}, NMI={t12['nmi']:.3f}, perm p={t12['p_perm_nmi']:.4g}",
        fontweight="bold",
        fontsize=10.5,
    )
    fig.savefig(out_dir / f"{prefix}_heatmap_L2_given_L1.png", dpi=200)
    fig.savefig(out_dir / f"{prefix}_heatmap_L2_given_L1.pdf")
    plt.close(fig)

    # 6. Visualization B: Level-3 Long-Tail Fragmentation + PTCI_23 Parent Pathways
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=200, constrained_layout=True)

    # Left: Cumulative distribution across ranks at L1, L2, L3 ("where did the rest go?")
    for lvl_lbl, cntr, col in [
        ("Level 1 (Root)", l1_counter, "#1d4ed8"),
        ("Level 2 (Depth 1)", Counter(e12_df["L2"]), "#0f766e"),
        ("Level 3 (Depth 2)", l3_all_feats, "#b45309"),
    ]:
        counts_sorted = np.array([c for _, c in cntr.most_common()], dtype=float)
        cum_pct = np.cumsum(counts_sorted) / counts_sorted.sum() * 100.0
        axes[0].plot(np.arange(1, len(cum_pct) + 1), cum_pct, lw=2.3, label=f"{lvl_lbl} ({len(counts_sorted)} feats)")
    axes[0].axvline(12, color="#dc2626", ls="--", lw=1.3, label="Top-12 plot cutoff")
    axes[0].set(xlabel="Number of Top Features Included (Rank)", ylabel="Cumulative Share of All Splits (%)", title="Concentration vs. Long-Tail Fragmentation Across Levels")
    axes[0].set_xlim(1, 65)
    axes[0].set_ylim(0, 103)
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    # Right: Parent pathways leading to PTCI_23 at Level 3
    if len(ptci23_paths) > 0:
        top_p23 = ptci23_paths.head(10).iloc[::-1]
        lbls = [f"{r['L1']} {r['Side_12']} → {r['L2']} {r['Side_23']}" for _, r in top_p23.iterrows()]
        vals = top_p23["Count"].values
        bars = axes[1].barh(lbls, vals, color="#b45309", alpha=0.88)
        for bar, v in zip(bars, vals):
            axes[1].text(v + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{v} ({v/len(ptci23_sub)*100:.1f}%)", va="center", fontsize=8.3)
        axes[1].set_xlim(0, max(vals) * 1.32)
        axes[1].set_xlabel(f"Occurrences of PTCI_23 at Level 3 (Total = {len(ptci23_sub)})")
        axes[1].set_title("Which (L1 → L2) Parent Pathways Trigger PTCI_23 at Level 3?", fontweight="bold", fontsize=10.2)
    fig.suptitle(f"Why Level 3 Is Sparse & Conditional Origin of PTCI_23 — {protocol_name}", fontweight="bold", fontsize=11.8)
    fig.savefig(out_dir / f"{prefix}_level3_longtail_and_PTCI23.png", dpi=200)
    fig.savefig(out_dir / f"{prefix}_level3_longtail_and_PTCI23.pdf")
    plt.close(fig)

    print(f"\n================ {protocol_name} ================")
    print("--- Cross-Level Independence Tests ---")
    print(tests_df[["Transition", "n_edges", "chi2", "cramers_v", "nmi", "p_perm_nmi"]].to_string(index=False))
    print("\n--- Level-3 Anatomy ---")
    print(anatomy.to_string(index=False))
    print("\n--- Top Parent Pathways Leading to PTCI_23 at Level 3 ---")
    if len(ptci23_paths):
        print(ptci23_paths.head(10).to_string(index=False))
    print("\n--- Top-15 Full 3-Level Pathways (L1 -> L2 -> L3) ---")
    print(top_3paths.head(15).to_string(index=False))

    return {"tests": tests_df, "trans": trans_df, "ptci23": ptci23_paths, "anatomy": anatomy, "top3": top_3paths}


def run_step5b_dependence_audit(df: pd.DataFrame | None = None) -> dict:
    t0 = time.time()
    if df is None:
        df = _load_df()
    out_dir = OUT_ROOT / "step5b_level_dependence"
    out_dir.mkdir(parents=True, exist_ok=True)

    res_strat = analyze_protocol(df, out_dir, "StratBal", sampling="strat", val_metric="balanced_accuracy")
    res_prim = analyze_protocol(df, out_dir, "Primary_UnstratAcc", sampling="unstrat", val_metric="accuracy")

    print(f"\nAll Step 5B outputs saved to: {out_dir} (total time: {time.time() - t0:.1f}s)")
    return {"strat_bal": res_strat, "primary": res_prim}


if __name__ == "__main__":
    run_step5b_dependence_audit()
