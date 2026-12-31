"""Step 6: Exploratory Item-Level Core-5 & Cross-Questionnaire Single-Item Interaction Pipeline (4Q).

Methodological Note:
In these analyses, the standard structure of the four PCL-5 symptom clusters and three
official PTCI subscales is NOT altered. Moreover, the objective is NOT to sum scores
across different questionnaires or to construct a new psychometric subscale; rather, it
is an exploratory statistical investigation of single-item co-occurrence and cross-instrument
item interactions as candidate predictors in strictly leak-free decision-tree models.

Can be executed BOTH:
  1. Standalone (without re-running Steps 2-5):
       python -m <package>.step6_item_level_core5
     or directly:
       python step6_item_level_core5.py
  2. Integrated inside run_all.py via run_step6(df).

Theoretical Prior Additions (patch v2):
  • 10 pre-specified cross-questionnaire item pairs (flagged with Theoretical_Prior=YES)
  • 10 pre-specified subscale ratios (TR_*) as reference framework, anchored in
    Ehlers & Clark (2000), Brewin (1996), Foa et al. (1999), Shneidman (1993),
    Klonsky & May (2015)
"""

from collections import Counter
from pathlib import Path
import argparse
import json
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier

# Support both package execution and direct execution
try:
    from .config import (
        CLASS_LABELS,
        CORE_5,
        DATA_PROCESSED_DIR,
        OUT_ROOT,
        PCL_20,
        PTCI_33,
        RANDOM_STATE,
        compute_fold_metrics,
        get_cv_splitters,
        safe_slug,
        summarize_folds,
    )
    from .step1_prepare_data import (
        PTCI_OFFICIAL_BLAME,
        PTCI_OFFICIAL_SELF,
        PTCI_OFFICIAL_WORLD,
        prepare_dataset,
    )
    from .step3_item_and_baseline_dts import _make_dt, _tune_dt_infold
    from .tree_viz import collapsed_tree_to_text, plot_collapsed_tree
except ImportError:
    _THIS_DIR = Path(__file__).resolve().parent
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from config import (
        CLASS_LABELS,
        CORE_5,
        DATA_PROCESSED_DIR,
        OUT_ROOT,
        PCL_20,
        PTCI_33,
        RANDOM_STATE,
        compute_fold_metrics,
        get_cv_splitters,
        safe_slug,
        summarize_folds,
    )
    from step1_prepare_data import (
        PTCI_OFFICIAL_BLAME,
        PTCI_OFFICIAL_SELF,
        PTCI_OFFICIAL_WORLD,
        prepare_dataset,
    )
    from step3_item_and_baseline_dts import _make_dt, _tune_dt_infold
    from tree_viz import collapsed_tree_to_text, plot_collapsed_tree


# Official intact domain mappings
PCL_CLUSTER_MAP = {
    **{f"PCL_{i}": "Cluster B (Intrusion)" for i in range(1, 6)},
    **{f"PCL_{i}": "Cluster C (Avoidance)" for i in range(6, 8)},
    **{f"PCL_{i}": "Cluster D (NACM)" for i in range(8, 15)},
    **{f"PCL_{i}": "Cluster E (Arousal)" for i in range(15, 21)},
}
PCL_B_ITEMS = [f"PCL_{i}" for i in range(1, 6)]
PTCI_SELF_ITEMS = [f"PTCI_{i}" for i in PTCI_OFFICIAL_SELF]
PTCI_WORLD_ITEMS = [f"PTCI_{i}" for i in PTCI_OFFICIAL_WORLD]
PTCI_BLAME_ITEMS = [f"PTCI_{i}" for i in PTCI_OFFICIAL_BLAME]
PTCI_SUBSCALE_MAP = {
    **{c: "PTCI Self" for c in PTCI_SELF_ITEMS},
    **{c: "PTCI World" for c in PTCI_WORLD_ITEMS},
    **{c: "PTCI Self-Blame" for c in PTCI_BLAME_ITEMS},
}

N_BOOT_CI = 2000
N_ITER_MC = 1000


# =============================================================================
# Theoretical Prior Definitions (10 item pairs + 10 subscale ratios)
# =============================================================================

# 10 theoretically-motivated cross-questionnaire item pairs (with primary citation)
THEORETICAL_ITEM_PAIRS = {
    ("PCL_1",  "PTCI_21"): ("Intrusion -> Self-blame",         "Ehlers & Clark (2000), Behav Res Ther"),
    ("PCL_2",  "PTCI_7"):  ("Nightmares -> World danger",      "Ehlers & Clark (2000)"),
    ("PCL_6",  "PTCI_10"): ("Experiential avoidance",          "Hayes et al. (1996), J Consult Clin Psychol"),
    ("PCL_12", "PTCI_18"): ("Numbing -> Isolation",            "Foa & Hearst-Ikeda (1996)"),
    ("PCL_16", "PTCI_4"):  ("Hyperarousal -> Self-damage",     "Brewin (1996), Psychol Bull"),
    ("PCL_20", "PTCI_8"):  ("Hypervigilance -> Hostile world", "Ehlers & Clark (2000)"),
    ("PCL_5",  "PTCI_1"):  ("Distress -> Self-trust",          "Foa et al. (1999), Psychol Assess"),
    ("PCL_17", "PTCI_22"): ("Reckless -> Self-blame",          "Foa et al. (1999)"),
    ("PCL_9",  "PTCI_14"): ("Negative beliefs congruence",     "Ehlers & Clark (2000)"),
    ("PCL_18", "PTCI_11"): ("Startle -> Danger appraisal",     "Brewin (1996)"),
}


def _make_theoretical_ratios(df: pd.DataFrame):
    """10 theoretically-motivated subscale-based reference ratios.

    NOTE: These use the intact subscale scores (PCL_B_Norm, PTCI_Self_Norm, ...)
    and serve as a REFERENCE FRAMEWORK for the item-level theoretical pairs.
    They do NOT replace the single-item Core-5 analysis.
    """
    eps = 1e-4
    out, meta = {}, {}

    def _add(name, values, theory, reference):
        out[name] = values
        meta[name] = {"theory": theory, "reference": reference}

    # --- Ehlers & Clark (2000) cognitive model ---
    _add("TR_Intrusion_Avoidance",
         df["PCL_B_Norm"].values / (df["PCL_C_Norm"].values + eps),
         "Intrusion-Avoidance balance", "Ehlers & Clark (2000), Behav Res Ther")
    _add("TR_Hyperarousal_Intrusion",
         df["PCL_E_Norm"].values / (df["PCL_B_Norm"].values + eps),
         "Arousal-Intrusion dynamics", "Brewin (1996), Psychol Bull")
    _add("TR_Numbing_Intrusion",
         df["PCL_D_Norm"].values / (df["PCL_B_Norm"].values + eps),
         "Numbing vs Intrusion", "Foa & Hearst-Ikeda (1996)")

    # --- Foa et al. (1999) PTCI model ---
    _add("TR_Self_to_World",
         df["PTCI_Self_Norm"].values / (df["PTCI_World_Norm"].values + eps),
         "Self vs World negative cognition", "Foa et al. (1999), Psychol Assess")
    _add("TR_SelfBlame_to_Self",
         df["PTCI_Blame_Norm"].values / (df["PTCI_Self_Norm"].values + eps),
         "Self-blame within self-negativity", "Foa et al. (1999)")

    # --- Ehlers & Clark cognitive load ---
    _add("TR_NegCog_to_PTSD",
         df["PTCI_Total_Norm"].values / (df["PCL_Total_Norm"].values + eps),
         "Cognitive load relative to symptom load", "Ehlers & Clark (2000)")

    # --- Shneidman psychache proxy ---
    _add("TR_Psychache",
         df["PTCI_Self_Norm"].values * (1.0 - df["PCL_C_Norm"].values),
         "Psychache from blocked avoidance",
         "Shneidman (1993); Klonsky & May (2015), Clin Psychol Rev")

    # --- Clinical moderator ratios ---
    _add("TR_Intrusion_per_Treatment",
         df["PCL_B_Norm"].values / (df["Psych_Meds"].values + 1.0),
         "Intrusion load per medication status", "Clinical moderation (standard)")
    _add("TR_SelfNeg_per_Hosp",
         df["PTCI_Self_Norm"].values / (df["Psych_Hosp"].values + 1.0),
         "Self-negativity per hospitalization", "Clinical severity moderation")
    _add("TR_NegCog_per_Comorbid",
         df["PTCI_Total_Norm"].values / (df["Comorbidity_Count"].values + 1.0),
         "Cognitive load per comorbidity count", "Multimorbidity moderation")

    return pd.DataFrame(out, index=df.index), meta


def _compute_theoretical_ratio_univariate(df: pd.DataFrame, ratios_df: pd.DataFrame, ratios_meta: dict) -> pd.DataFrame:
    """Univariate stats + FDR for the 10 theoretical ratios."""
    y4 = df["Target_4Q"].values.astype(int)
    y4_score = df["Target_4Q_Score"].values.astype(float)
    rows = []
    for name in ratios_df.columns:
        v = ratios_df[name].values.astype(float)
        auc = _safe_auc(y4, v)
        r_sp, p_sp = _safe_spearman(v, y4_score)
        pos_v, neg_v = v[y4 == 1], v[y4 == 0]
        try:
            _, p_mw = stats.mannwhitneyu(pos_v, neg_v, alternative="two-sided")
        except ValueError:
            p_mw = 1.0
        rows.append({
            "Ratio_Name": name,
            "Theory": ratios_meta[name]["theory"],
            "Reference": ratios_meta[name]["reference"],
            "ROC_AUC_4Q": round(auc, 4),
            "Spearman_r_4QScore": round(r_sp, 4),
            "Spearman_p": float(p_sp),
            "MannWhitney_p": float(p_mw),
            "Mean_ScreenPos": round(float(np.mean(pos_v)), 4),
            "Mean_ScreenNeg": round(float(np.mean(neg_v)), 4),
        })
    out = pd.DataFrame(rows)
    out["Spearman_FDR_q"] = np.round(_benjamini_hochberg(out["Spearman_p"].values), 5)
    out["MannWhitney_FDR_q"] = np.round(_benjamini_hochberg(out["MannWhitney_p"].values), 5)
    out["Spearman_p"] = out["Spearman_p"].round(5)
    out["MannWhitney_p"] = out["MannWhitney_p"].round(5)
    return out.sort_values(by=["ROC_AUC_4Q", "Spearman_r_4QScore"], ascending=False).reset_index(drop=True)


# =============================================================================
# 1. Item Normalization & Helper Utilities
# =============================================================================

def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out


def _get_normalized_item_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return [0, 1]-normalized PCL-5 (20), PTCI (33), Psych_Meds, Psych_Hosp, Chronicity_Index."""
    X_pcl = df[PCL_20].values.astype(float) / 4.0
    X_ptci = (df[PTCI_33].values.astype(float) - 1.0) / 6.0
    meds = df["Psych_Meds"].values.astype(float)
    hosp = df["Psych_Hosp"].values.astype(float)
    chron = df["Chronicity_Index"].values.astype(float)
    return X_pcl, X_ptci, meds, hosp, chron


def _bootstrap_oof_ci(y_true, y_pred, y_score, n_boot=N_BOOT_CI, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    accs, bals, aucs = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        accs.append(accuracy_score(y_true[idx], y_pred[idx]) * 100.0)
        bals.append(balanced_accuracy_score(y_true[idx], y_pred[idx]) * 100.0)
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return {
        "Acc_CI95": f"[{np.percentile(accs, 2.5):.1f}, {np.percentile(accs, 97.5):.1f}]",
        "Bal_CI95": f"[{np.percentile(bals, 2.5):.1f}, {np.percentile(bals, 97.5):.1f}]",
        "AUC_CI95": f"[{np.percentile(aucs, 2.5):.3f}, {np.percentile(aucs, 97.5):.3f}]",
    }


def _safe_auc(y: np.ndarray, x: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or np.all(x == x[0]):
        return 0.5
    return float(roc_auc_score(y, x))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0, 1.0
    r, p = stats.spearmanr(x, y)
    return (0.0 if np.isnan(r) else float(r)), (1.0 if np.isnan(p) else float(p))


# =============================================================================
# 2. Strictly In-Fold Item Selectors & Feature Builders (Zero Leakage)
# =============================================================================

_PCL_IDX = {c: i for i, c in enumerate(PCL_20)}
_PTCI_IDX = {c: i for i, c in enumerate(PTCI_33)}
_PCL_B_IDXS = [_PCL_IDX[c] for c in PCL_B_ITEMS]
_PTCI_SELF_IDXS = [_PTCI_IDX[c] for c in PTCI_SELF_ITEMS]
_PTCI_WORLD_IDXS = [_PTCI_IDX[c] for c in PTCI_WORLD_ITEMS]


def _select_domain_anchored_items_infold(X_pcl_tr, X_ptci_tr, y_tr):
    b_scores = [(_safe_auc(y_tr, X_pcl_tr[:, i]), _safe_spearman(X_pcl_tr[:, i], y_tr)[0], -i) for i in _PCL_B_IDXS]
    best_b = _PCL_B_IDXS[int(np.argmax([s[0] + 1e-4 * s[1] for s in b_scores]))]

    s_scores = [(_safe_auc(y_tr, X_ptci_tr[:, j]), _safe_spearman(X_ptci_tr[:, j], y_tr)[0], -j) for j in _PTCI_SELF_IDXS]
    best_s = _PTCI_SELF_IDXS[int(np.argmax([s[0] + 1e-4 * s[1] for s in s_scores]))]

    s_vec = X_ptci_tr[:, best_s]
    w_scores = []
    for w in _PTCI_WORLD_IDXS:
        diff_vec = s_vec - X_ptci_tr[:, w]
        w_scores.append(_safe_auc(y_tr, diff_vec) + 1e-4 * _safe_spearman(diff_vec, y_tr)[0])
    best_w = _PTCI_WORLD_IDXS[int(np.argmax(w_scores))]

    return best_b, best_s, best_w


def _build_domain_core5_matrix(X_pcl, X_ptci, meds, hosp, chron, idx_b, idx_s, idx_w, mode="diff"):
    b_val = X_pcl[:, idx_b]
    s_val = X_ptci[:, idx_s]
    w_val = X_ptci[:, idx_w]
    b_name, s_name, w_name = PCL_20[idx_b], PTCI_33[idx_s], PTCI_33[idx_w]

    if mode == "raw_only":
        X_out = np.column_stack([b_val, s_val, w_val, meds, hosp])
        names = [f"{b_name}_Norm", f"{s_name}_Norm", f"{w_name}_Norm", "Psych_Meds", "Psych_Hosp"]
        return X_out, names

    inter = b_val * s_val
    inter_meds = inter * meds
    inter_chron = inter * chron
    if mode == "logratio":
        contrast = np.log((s_val + 0.05) / (w_val + 0.05))
        c_name = f"LogRatio_{s_name}_vs_{w_name}"
    else:
        contrast = s_val - w_val
        c_name = f"Diff_{s_name}_minus_{w_name}"

    X_out = np.column_stack([inter_chron, inter_meds, b_val, s_val, contrast])
    names = [
        f"{b_name}_x_{s_name}_x_Chron",
        f"{b_name}_x_{s_name}_x_Meds",
        f"{b_name}_Norm",
        f"{s_name}_Norm",
        c_name,
    ]
    return X_out, names


def _select_top_cross_pairs_infold(X_pcl_tr, X_ptci_tr, y_tr, top_k=5, enforce_item_diversity=True):
    scored = []
    for i in range(X_pcl_tr.shape[1]):
        pi = X_pcl_tr[:, i]
        for j in range(X_ptci_tr.shape[1]):
            prod = pi * X_ptci_tr[:, j]
            auc = _safe_auc(y_tr, prod)
            r_val, _ = _safe_spearman(prod, y_tr)
            scored.append((auc + 1e-4 * r_val, i, j))
    scored.sort(key=lambda t: t[0], reverse=True)

    if not enforce_item_diversity or top_k == 1:
        return [(i, j) for _, i, j in scored[:top_k]]

    chosen = []
    pcl_use, ptci_use = Counter(), Counter()
    for _, i, j in scored:
        if pcl_use[i] < 2 and ptci_use[j] < 2:
            chosen.append((i, j))
            pcl_use[i] += 1
            ptci_use[j] += 1
            if len(chosen) == top_k:
                break
    return chosen


def _build_cross_pair_core5_matrix(X_pcl, X_ptci, meds, hosp, chron, idx_p, idx_q, mode="core5"):
    p_val = X_pcl[:, idx_p]
    q_val = X_ptci[:, idx_q]
    p_name, q_name = PCL_20[idx_p], PTCI_33[idx_q]

    if mode == "raw_only":
        X_out = np.column_stack([p_val, q_val, meds, hosp])
        names = [f"{p_name}_Norm", f"{q_name}_Norm", "Psych_Meds", "Psych_Hosp"]
        return X_out, names

    pq = p_val * q_val
    X_out = np.column_stack([pq * chron, pq * meds, pq, p_val, q_val])
    names = [
        f"{p_name}_x_{q_name}_x_Chron",
        f"{p_name}_x_{q_name}_x_Meds",
        f"{p_name}_x_{q_name}",
        f"{p_name}_Norm",
        f"{q_name}_Norm",
    ]
    return X_out, names


def _build_top5_cross_pairs_matrix(X_pcl, X_ptci, pairs):
    cols = [X_pcl[:, i] * X_ptci[:, j] for i, j in pairs]
    names = [f"{PCL_20[i]}_x_{PTCI_33[j]}" for i, j in pairs]
    return np.column_stack(cols), names


# =============================================================================
# 3. Exhaustive Exploratory Single-Item & Cross-Questionnaire Relationship Extraction
# =============================================================================

def extract_item_relationships(df: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_pcl, X_ptci, meds, hosp, chron = _get_normalized_item_matrices(df)
    y4 = df["Target_4Q"].values.astype(int)
    y4_score = df["Target_4Q_Score"].values.astype(float)

    # A. Univariate audit
    uni_rows = []
    uni_auc_map = {}

    def _add_uni(col_name: str, scale: str, domain: str, raw_vals: np.ndarray, high_thresh: float):
        auc = _safe_auc(y4, raw_vals)
        uni_auc_map[col_name] = auc
        r_sp, p_sp = _safe_spearman(raw_vals, y4_score)
        pos_vals = raw_vals[y4 == 1]
        neg_vals = raw_vals[y4 == 0]
        try:
            _, p_mw = stats.mannwhitneyu(pos_vals, neg_vals, alternative="two-sided")
        except ValueError:
            p_mw = 1.0
        uni_rows.append({
            "Variable": col_name,
            "Scale": scale,
            "Intact_Domain": domain,
            "ROC_AUC_4Q": round(auc, 4),
            "Spearman_r_4QScore": round(r_sp, 4),
            "Spearman_p": float(p_sp),
            "MannWhitney_p": float(p_mw),
            "Mean_ScreenPos": round(float(np.mean(pos_vals)), 3),
            "Mean_ScreenNeg": round(float(np.mean(neg_vals)), 3),
            "HighEndorse_Pos_Pct": round(float(np.mean(pos_vals >= high_thresh) * 100.0), 1),
            "HighEndorse_Neg_Pct": round(float(np.mean(neg_vals >= high_thresh) * 100.0), 1),
        })

    for c in PCL_20:
        _add_uni(c, "PCL-5", PCL_CLUSTER_MAP[c], df[c].values.astype(float), high_thresh=3.0)
    for c in PTCI_33:
        _add_uni(c, "PTCI", PTCI_SUBSCALE_MAP[c], df[c].values.astype(float), high_thresh=5.0)
    _add_uni("Psych_Meds", "Clinical History", "Treatment History", meds, high_thresh=1.0)
    _add_uni("Psych_Hosp", "Clinical History", "Treatment History", hosp, high_thresh=1.0)
    _add_uni("Chronicity_Index", "Clinical History", "Treatment History", chron, high_thresh=1.0)

    uni_df = pd.DataFrame(uni_rows)
    uni_df["Spearman_FDR_q"] = np.round(_benjamini_hochberg(uni_df["Spearman_p"].values), 5)
    uni_df["MannWhitney_FDR_q"] = np.round(_benjamini_hochberg(uni_df["MannWhitney_p"].values), 5)
    uni_df["Spearman_p"] = uni_df["Spearman_p"].round(5)
    uni_df["MannWhitney_p"] = uni_df["MannWhitney_p"].round(5)
    uni_df = uni_df.sort_values(by=["ROC_AUC_4Q", "Spearman_r_4QScore"], ascending=False).reset_index(drop=True)
    uni_df.to_csv(out_dir / "univariate_item_relationships.csv", index=False, encoding="utf-8-sig")

    # B. All 20 x 33 = 660 cross-questionnaire item pairs
    raw_pcl = df[PCL_20].values.astype(float)
    raw_ptci = df[PTCI_33].values.astype(float)
    pair_rows = []
    auc_matrix = np.zeros((len(PCL_20), len(PTCI_33)), dtype=float)
    synergy_matrix = np.zeros((len(PCL_20), len(PTCI_33)), dtype=float)

    for i, p_name in enumerate(PCL_20):
        for j, q_name in enumerate(PTCI_33):
            prod = X_pcl[:, i] * X_ptci[:, j]
            auc_pq = _safe_auc(y4, prod)
            max_single = max(uni_auc_map[p_name], uni_auc_map[q_name])
            delta_auc = auc_pq - max_single
            auc_matrix[i, j] = auc_pq
            synergy_matrix[i, j] = delta_auc

            r_sp, p_sp = _safe_spearman(prod, y4_score)
            r_ii, _ = _safe_spearman(raw_pcl[:, i], raw_ptci[:, j])
            auc_pq_meds = _safe_auc(y4, prod * meds)
            auc_pq_chron = _safe_auc(y4, prod * chron)

            co_mask = (raw_pcl[:, i] >= 3.0) & (raw_ptci[:, j] >= 5.0)
            co_n = int(co_mask.sum())
            co_pos = int(y4[co_mask].sum()) if co_n > 0 else 0
            co_rate = round(co_pos / co_n * 100.0, 1) if co_n > 0 else np.nan

            pair_rows.append({
                "PCL_Item": p_name,
                "PCL_Cluster": PCL_CLUSTER_MAP[p_name],
                "PTCI_Item": q_name,
                "PTCI_Subscale": PTCI_SUBSCALE_MAP[q_name],
                "Pair_AUC_4Q": round(auc_pq, 4),
                "PCL_Single_AUC": round(uni_auc_map[p_name], 4),
                "PTCI_Single_AUC": round(uni_auc_map[q_name], 4),
                "Max_Single_AUC": round(max_single, 4),
                "Synergy_Delta_AUC": round(delta_auc, 4),
                "Pair_x_Meds_AUC": round(auc_pq_meds, 4),
                "Pair_x_Chron_AUC": round(auc_pq_chron, 4),
                "Pair_Spearman_r_4QScore": round(r_sp, 4),
                "Pair_Spearman_p": float(p_sp),
                "Item_Item_Spearman_r": round(r_ii, 4),
                "CoEndorse_N_PCLge3_PTCIge5": co_n,
                "CoEndorse_ScreenPos_N": co_pos,
                "CoEndorse_ScreenPos_Pct": co_rate,
            })

    pairs_df = pd.DataFrame(pair_rows)

    # >>> Theoretical Prior flag (patch v2) <<<
    pairs_df["Theoretical_Prior"] = pairs_df.apply(
        lambda r: "YES" if (r["PCL_Item"], r["PTCI_Item"]) in THEORETICAL_ITEM_PAIRS else "NO_exploratory",
        axis=1,
    )
    pairs_df["Theoretical_Rationale"] = pairs_df.apply(
        lambda r: (
            f"{THEORETICAL_ITEM_PAIRS[(r['PCL_Item'], r['PTCI_Item'])][0]} — "
            f"{THEORETICAL_ITEM_PAIRS[(r['PCL_Item'], r['PTCI_Item'])][1]}"
        ) if (r["PCL_Item"], r["PTCI_Item"]) in THEORETICAL_ITEM_PAIRS else "",
        axis=1,
    )

    pairs_df["Pair_Spearman_FDR_q"] = np.round(_benjamini_hochberg(pairs_df["Pair_Spearman_p"].values), 5)
    pairs_df["Pair_Spearman_p"] = pairs_df["Pair_Spearman_p"].round(5)
    pairs_df = pairs_df.sort_values(by=["Pair_AUC_4Q", "Synergy_Delta_AUC"], ascending=False).reset_index(drop=True)
    pairs_df.to_csv(out_dir / "cross_questionnaire_item_pairs_660.csv", index=False, encoding="utf-8-sig")

    # C. Within-scale interactions
    within_rows = []
    for scale_label, names, X_mat in [("Within-PCL5", PCL_20, X_pcl), ("Within-PTCI", PTCI_33, X_ptci)]:
        m_len = len(names)
        for a in range(m_len):
            for b in range(a + 1, m_len):
                prod = X_mat[:, a] * X_mat[:, b]
                auc_ab = _safe_auc(y4, prod)
                max_s = max(uni_auc_map[names[a]], uni_auc_map[names[b]])
                r_sp, p_sp = _safe_spearman(prod, y4_score)
                within_rows.append({
                    "Interaction_Type": scale_label,
                    "Item_A": names[a],
                    "Item_B": names[b],
                    "Pair_AUC_4Q": round(auc_ab, 4),
                    "Max_Single_AUC": round(max_s, 4),
                    "Synergy_Delta_AUC": round(auc_ab - max_s, 4),
                    "Pair_Spearman_r_4QScore": round(r_sp, 4),
                    "Pair_Spearman_p": round(p_sp, 5),
                })
    within_df = pd.DataFrame(within_rows).sort_values(by=["Pair_AUC_4Q", "Synergy_Delta_AUC"], ascending=False).reset_index(drop=True)
    within_df.head(60).to_csv(out_dir / "within_scale_top_pairs.csv", index=False, encoding="utf-8-sig")

    # Plot Heatmap
    top_pcl_idx = np.argsort(-np.array([uni_auc_map[c] for c in PCL_20]))[:10]
    top_ptci_idx = np.argsort(-np.array([uni_auc_map[c] for c in PTCI_33]))[:12]
    sub_auc = auc_matrix[np.ix_(top_pcl_idx, top_ptci_idx)]
    sub_syn = synergy_matrix[np.ix_(top_pcl_idx, top_ptci_idx)]

    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=200, constrained_layout=True)
    im = ax.imshow(sub_auc, cmap="YlGnBu", vmin=0.55, vmax=max(0.88, float(sub_auc.max())))
    ax.set_xticks(np.arange(len(top_ptci_idx)))
    ax.set_xticklabels([PTCI_33[j] for j in top_ptci_idx], rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(top_pcl_idx)))
    ax.set_yticklabels([PCL_20[i] for i in top_pcl_idx], fontsize=9)
    for r_i in range(sub_auc.shape[0]):
        for c_j in range(sub_auc.shape[1]):
            val = sub_auc[r_i, c_j]
            star = "*" if sub_syn[r_i, c_j] > 0.015 else ""
            txt_col = "white" if val >= 0.78 else "#0f172a"
            ax.text(c_j, r_i, f"{val:.2f}{star}", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight="bold" if star else "normal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Exploratory Item-Pair ROC-AUC (PCL_i × PTCI_j on Target_4Q)", fontsize=9.5)
    ax.set_title(
        "Cross-Questionnaire Single-Item Interaction Map (Top-10 PCL-5 × Top-12 PTCI)\n"
        "* indicates positive synergy (ΔAUC > +0.015 over stronger single item; exploratory full-sample map)",
        fontweight="bold", fontsize=10.8,
    )
    fig.savefig(out_dir / "cross_questionnaire_item_heatmap.png", dpi=200)
    fig.savefig(out_dir / "cross_questionnaire_item_heatmap.pdf")
    plt.close(fig)

    return uni_df, pairs_df, within_df


# =============================================================================
# 4. Strictly Leak-Free Evaluation
# =============================================================================

def _fit_and_predict_model_fold(model_key, df, X_pcl, X_ptci, meds, hosp, chron, y, tr, te, inner_cv):
    meta = {}
    if model_key == "subscale_core5":
        X_all = df[CORE_5].values.astype(float)
        X_tr, X_te, feat_names = X_all[tr], X_all[te], list(CORE_5)

    elif model_key in ("item_core5_domain", "item_core5_domain_logratio", "item_core5_domain_raw"):
        b_i, s_i, w_i = _select_domain_anchored_items_infold(X_pcl[tr], X_ptci[tr], y[tr])
        mode = "diff" if model_key == "item_core5_domain" else ("logratio" if model_key == "item_core5_domain_logratio" else "raw_only")
        X_tr, feat_names = _build_domain_core5_matrix(X_pcl[tr], X_ptci[tr], meds[tr], hosp[tr], chron[tr], b_i, s_i, w_i, mode=mode)
        X_te, _ = _build_domain_core5_matrix(X_pcl[te], X_ptci[te], meds[te], hosp[te], chron[te], b_i, s_i, w_i, mode=mode)
        meta = {"pcl_b": PCL_20[b_i], "ptci_self": PTCI_33[s_i], "ptci_world": PTCI_33[w_i]}

    elif model_key in ("item_core5_crosspair", "item_core5_crosspair_raw"):
        (p_i, q_i) = _select_top_cross_pairs_infold(X_pcl[tr], X_ptci[tr], y[tr], top_k=1)[0]
        mode = "core5" if model_key == "item_core5_crosspair" else "raw_only"
        X_tr, feat_names = _build_cross_pair_core5_matrix(X_pcl[tr], X_ptci[tr], meds[tr], hosp[tr], chron[tr], p_i, q_i, mode=mode)
        X_te, _ = _build_cross_pair_core5_matrix(X_pcl[te], X_ptci[te], meds[te], hosp[te], chron[te], p_i, q_i, mode=mode)
        meta = {"cross_pair": f"{PCL_20[p_i]} × {PTCI_33[q_i]}", "pcl": PCL_20[p_i], "ptci": PTCI_33[q_i]}

    elif model_key == "item_core5_top5_cross":
        pairs = _select_top_cross_pairs_infold(X_pcl[tr], X_ptci[tr], y[tr], top_k=5, enforce_item_diversity=True)
        X_tr, feat_names = _build_top5_cross_pairs_matrix(X_pcl[tr], X_ptci[tr], pairs)
        X_te, _ = _build_top5_cross_pairs_matrix(X_pcl[te], X_ptci[te], pairs)
        meta = {"pairs": [f"{PCL_20[i]} × {PTCI_33[j]}" for i, j in pairs]}
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    bp_in = _tune_dt_infold(X_tr, y[tr], inner_cv)
    clf = _make_dt(bp_in).fit(X_tr, y[tr])
    pr = clf.predict(X_te)
    sc = clf.predict_proba(X_te)[:, 1]
    return pr, sc, clf, feat_names, meta


def evaluate_item_core5_models(df, out_dir):
    X_pcl, X_ptci, meds, hosp, chron = _get_normalized_item_matrices(df)
    y4 = df["Target_4Q"].values.astype(int)
    cvs = get_cv_splitters()

    model_specs = [
        ("subscale_core5", "Subscale Core-5 (4Q) [Ref: 53 items]", 5, 53),
        ("item_core5_domain", "Item-Core-5 Domain (4Q) [3 items]", 5, 3),
        ("item_core5_domain_logratio", "Item-Core-5 Domain LogRatio (4Q) [3 items]", 5, 3),
        ("item_core5_domain_raw", "Item-Core-5 Domain Raw-Only (4Q) [3 items]", 5, 3),
        ("item_core5_crosspair", "Item-Core-5 Cross-Pair (4Q) [2 items]", 5, 2),
        ("item_core5_crosspair_raw", "Item-Core-5 Cross-Pair Raw-Only (4Q) [2 items]", 4, 2),
        ("item_core5_top5_cross", "Item-Core-5 Top-5 Cross-Pairs (4Q) [<=10 items]", 5, 10),
    ]

    summary_rows = []
    audit_rows = []
    stab_counters = {
        "Domain_PCL_B": Counter(),
        "Domain_PTCI_Self": Counter(),
        "Domain_PTCI_World": Counter(),
        "CrossPair_Top1": Counter(),
        "Top5_CrossPairs": Counter(),
    }
    oof_store = {}

    for mkey, mlabel, n_feats, q_burden in model_specs:
        rep_folds = []
        for tr, te in cvs["rep"].split(df, y4):
            pr, sc, _, _, meta = _fit_and_predict_model_fold(
                mkey, df, X_pcl, X_ptci, meds, hosp, chron, y4, tr, te, cvs["inner"]
            )
            rep_folds.append(compute_fold_metrics(y4[te], pr, sc))
            if mkey == "item_core5_domain":
                stab_counters["Domain_PCL_B"][meta["pcl_b"]] += 1
                stab_counters["Domain_PTCI_Self"][meta["ptci_self"]] += 1
                stab_counters["Domain_PTCI_World"][meta["ptci_world"]] += 1
            elif mkey == "item_core5_crosspair":
                stab_counters["CrossPair_Top1"][meta["cross_pair"]] += 1
            elif mkey == "item_core5_top5_cross":
                stab_counters["Top5_CrossPairs"].update(meta["pairs"])
        rs = summarize_folds(rep_folds)

        oof_p = np.zeros(len(y4), dtype=int)
        oof_s = np.zeros(len(y4), dtype=float)
        nest_folds = []
        for f_num, (tr_o, te_o) in enumerate(cvs["outer"].split(df, y4), start=1):
            pr, sc, clf, feat_names, meta = _fit_and_predict_model_fold(
                mkey, df, X_pcl, X_ptci, meds, hosp, chron, y4, tr_o, te_o, cvs["inner"]
            )
            oof_p[te_o], oof_s[te_o] = pr, sc
            fm = compute_fold_metrics(y4[te_o], pr, sc)
            nest_folds.append(fm)

            t = clf.tree_
            root_f = feat_names[int(t.feature[0])] if t.feature[0] >= 0 else "LEAF"
            root_thr = round(float(t.threshold[0]), 3) if t.feature[0] >= 0 else np.nan
            used = sorted({feat_names[int(f)] for f in t.feature if f >= 0})
            audit_rows.append({
                "Model": mlabel,
                "Outer_Fold": f_num,
                "Depth": int(clf.get_depth()),
                "Selected_Items_Meta": json.dumps(meta, ensure_ascii=False),
                "Root_Feature": root_f,
                "Root_Thresh": root_thr,
                "Active_Features": ", ".join(used),
                "Fold_Acc": round(fm["acc"], 1),
                "Fold_Bal": round(fm["bal"], 1),
                "Fold_AUC": round(fm["auc"] / 100.0, 3),
            })

        ns = summarize_folds(nest_folds)
        cis = _bootstrap_oof_ci(y4, oof_p, oof_s)
        oof_store[mlabel] = (oof_p, oof_s)

        summary_rows.append({
            "Model": mlabel,
            "Features": n_feats,
            "Items_Required": q_burden,
            "Burden_Reduction_Pct": round((53 - q_burden) / 53.0 * 100.0, 1),
            "Acc_5F": f"{rs['acc_mean']:.1f} ± {rs['acc_std']:.1f}",
            "Bal_5F": f"{rs['bal_mean']:.1f} ± {rs['bal_std']:.1f}",
            "Sens_5F": f"{rs['sens_mean']:.1f} ± {rs['sens_std']:.1f}",
            "Spec_5F": f"{rs['spec_mean']:.1f} ± {rs['spec_std']:.1f}",
            "PPV_5F": f"{rs['ppv_mean']:.1f} ± {rs['ppv_std']:.1f}",
            "NPV_5F": f"{rs['npv_mean']:.1f} ± {rs['npv_std']:.1f}",
            "PR_AUC_5F": f"{rs['pr_auc_mean']/100:.3f} ± {rs['pr_auc_std']/100:.3f}",
            "AUC_5F": f"{rs['auc_mean']/100:.3f} ± {rs['auc_std']/100:.3f}",
            "Nested_Acc": f"{ns['acc_mean']:.1f} ± {ns['acc_std']:.1f}",
            "Nested_Bal": f"{ns['bal_mean']:.1f} ± {ns['bal_std']:.1f}",
            "Nested_AUC": f"{ns['auc_mean']/100:.3f} ± {ns['auc_std']/100:.3f}",
            "Pooled_OOF_Acc_CI95": f"{accuracy_score(y4, oof_p)*100:.1f} {cis['Acc_CI95']}",
            "Pooled_OOF_Bal_CI95": f"{balanced_accuracy_score(y4, oof_p)*100:.1f} {cis['Bal_CI95']}",
            "Pooled_OOF_AUC_CI95": f"{roc_auc_score(y4, oof_s):.3f} {cis['AUC_CI95']}",
        })

    summary_df = pd.DataFrame(summary_rows)
    audit_df = pd.DataFrame(audit_rows)

    stab_rows = []
    for role, cntr in stab_counters.items():
        for feat, cnt in cntr.most_common(12):
            stab_rows.append({"Selection_Role": role, "Item_or_Pair": feat, "Selected_Folds_of_100": cnt, "Stability_Pct": round(float(cnt), 1)})
    stab_df = pd.DataFrame(stab_rows)

    summary_df.to_csv(out_dir / "item_core5_vs_subscale_core5_summary.csv", index=False, encoding="utf-8-sig")
    audit_df.to_csv(out_dir / "item_core5_outer_fold_audit.csv", index=False, encoding="utf-8-sig")
    stab_df.to_csv(out_dir / "item_core5_selection_stability_100folds.csv", index=False, encoding="utf-8-sig")

    # ROC comparison figure
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=200, constrained_layout=True)
    for mlabel, (_, oof_s) in oof_store.items():
        fpr, tpr, _ = roc_curve(y4, oof_s)
        auc_v = roc_auc_score(y4, oof_s)
        lw = 2.4 if "Domain (4Q)" in mlabel or "Subscale" in mlabel or "Cross-Pair (4Q)" in mlabel else 1.5
        ls = "--" if "Raw-Only" in mlabel else "-"
        ax.plot(fpr, tpr, lw=lw, ls=ls, label=f"{mlabel} (AUC={auc_v:.3f})")
    ax.plot([0, 1], [0, 1], ls=":", lw=1.1, color="#94a3b8", label="Chance")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Leak-Free 5-Fold OOF ROC Curves: Subscale Core-5 vs Item-Level Core-5 (4Q)")
    ax.legend(loc="lower right", fontsize=7.6)
    fig.savefig(out_dir / "roc_item_core5_comparison.png", dpi=200)
    fig.savefig(out_dir / "roc_item_core5_comparison.pdf")
    plt.close(fig)

    # Stability figure
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.6), dpi=200, constrained_layout=True)
    panel_cfg = [
        ("Domain_PCL_B", "PCL-5 Cluster B\n(Intrusion Item)", "#1d4ed8"),
        ("Domain_PTCI_Self", "PTCI Self\n(Neg-Self Item)", "#0f766e"),
        ("Domain_PTCI_World", "PTCI World\n(Contrast Item)", "#7c3aed"),
        ("CrossPair_Top1", "Top-1 Cross-Scale Pair\n(PCL × PTCI)", "#b45309"),
    ]
    for ax, (role, ttl, col) in zip(axes, panel_cfg):
        top_it = stab_counters[role].most_common(7)
        if top_it:
            lbls = [k for k, _ in top_it][::-1]
            vals = [v for _, v in top_it][::-1]
            bars = ax.barh(lbls, vals, color=col, alpha=0.88)
            for bar, v in zip(bars, vals):
                ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2.0, f"{v}%", va="center", fontsize=8.2)
            ax.set_xlim(0, min(118, max(vals) + 18))
        ax.set_xlabel("Folds selected (of 100)")
        ax.set_title(ttl, fontweight="bold", fontsize=9.8)
    fig.suptitle("In-Fold Single-Item Selection Stability Across 100 CV Folds (Repeated 5×20, Target_4Q)", fontweight="bold", fontsize=11.5)
    fig.savefig(out_dir / "item_core5_stability_100folds.png", dpi=200)
    fig.savefig(out_dir / "item_core5_stability_100folds.pdf")
    plt.close(fig)

    return summary_df, audit_df, stab_df


# =============================================================================
# 5. 1,000-Iteration Monte Carlo CCP-Pruning Audit
# =============================================================================

def _prune_entropy_tree(X_fit, y_fit, X_val, y_val, val_metric, seed):
    base = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=1, random_state=seed)
    path = base.cost_complexity_pruning_path(X_fit, y_fit)
    alphas = np.unique(np.maximum(path.ccp_alphas, 0.0))
    best_sc, best_clf = -1.0, None
    both_val = len(np.unique(y_val)) == 2
    for a in alphas:
        clf = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=1, ccp_alpha=float(a), random_state=seed).fit(X_fit, y_fit)
        pv = clf.predict(X_val)
        sc = balanced_accuracy_score(y_val, pv) if (val_metric == "balanced_accuracy" and both_val) else accuracy_score(y_val, pv)
        if sc >= best_sc - 1e-12:
            best_sc, best_clf = sc, clf
    return best_clf


def run_item_core5_mc_1000(df, out_dir, n_iter=N_ITER_MC):
    X_pcl, X_ptci, meds, hosp, chron = _get_normalized_item_matrices(df)
    y4 = df["Target_4Q"].values.astype(int)
    n = len(y4)
    n_train, n_fit = int(round(0.80 * n)), int(round(0.80 * round(0.80 * n)))

    configs = [
        ("Item-Core-5 Domain (3 items) | Unstrat 80/20 (Val=Acc)", "domain", "unstrat", "accuracy"),
        ("Item-Core-5 Domain (3 items) | Strat 80/20 (Val=BalAcc)", "domain", "strat", "balanced_accuracy"),
        ("Item-Core-5 Cross-Pair (2 items) | Unstrat 80/20 (Val=Acc)", "crosspair", "unstrat", "accuracy"),
        ("Item-Core-5 Cross-Pair (2 items) | Strat 80/20 (Val=BalAcc)", "crosspair", "strat", "balanced_accuracy"),
    ]

    rows = []
    for label, kind, samp, vmet in configs:
        rng = np.random.default_rng(RANDOM_STATE)
        accs, bals, senss, specs, aucs, depths = [], [], [], [], [], []
        for i in range(n_iter):
            seed_i = RANDOM_STATE + i
            if samp == "unstrat":
                perm = rng.permutation(n)
                tr_pool, te_idx = perm[:n_train], perm[n_train:]
                in_perm = rng.permutation(len(tr_pool))
                fit_idx, val_idx = tr_pool[in_perm[:n_fit]], tr_pool[in_perm[n_fit:]]
            else:
                sss_o = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed_i)
                tr_pool, te_idx = next(sss_o.split(X_pcl, y4))
                sss_i = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed_i + 10000)
                f_rel, v_rel = next(sss_i.split(X_pcl[tr_pool], y4[tr_pool]))
                fit_idx, val_idx = tr_pool[f_rel], tr_pool[v_rel]

            if kind == "domain":
                b_i, s_i, w_i = _select_domain_anchored_items_infold(X_pcl[fit_idx], X_ptci[fit_idx], y4[fit_idx])
                X_fit, _ = _build_domain_core5_matrix(X_pcl[fit_idx], X_ptci[fit_idx], meds[fit_idx], hosp[fit_idx], chron[fit_idx], b_i, s_i, w_i, mode="diff")
                X_val, _ = _build_domain_core5_matrix(X_pcl[val_idx], X_ptci[val_idx], meds[val_idx], hosp[val_idx], chron[val_idx], b_i, s_i, w_i, mode="diff")
                X_te, _ = _build_domain_core5_matrix(X_pcl[te_idx], X_ptci[te_idx], meds[te_idx], hosp[te_idx], chron[te_idx], b_i, s_i, w_i, mode="diff")
            else:
                (p_i, q_i) = _select_top_cross_pairs_infold(X_pcl[fit_idx], X_ptci[fit_idx], y4[fit_idx], top_k=1)[0]
                X_fit, _ = _build_cross_pair_core5_matrix(X_pcl[fit_idx], X_ptci[fit_idx], meds[fit_idx], hosp[fit_idx], chron[fit_idx], p_i, q_i, mode="core5")
                X_val, _ = _build_cross_pair_core5_matrix(X_pcl[val_idx], X_ptci[val_idx], meds[val_idx], hosp[val_idx], chron[val_idx], p_i, q_i, mode="core5")
                X_te, _ = _build_cross_pair_core5_matrix(X_pcl[te_idx], X_ptci[te_idx], meds[te_idx], hosp[te_idx], chron[te_idx], p_i, q_i, mode="core5")

            clf = _prune_entropy_tree(X_fit, y4[fit_idx], X_val, y4[val_idx], val_metric=vmet, seed=seed_i)
            pr = clf.predict(X_te)
            sc = clf.predict_proba(X_te)[:, 1]
            accs.append(accuracy_score(y4[te_idx], pr) * 100.0)
            depths.append(int(clf.get_depth()))
            if len(np.unique(y4[te_idx])) == 2:
                tn, fp, fn, tp = confusion_matrix(y4[te_idx], pr, labels=[0, 1]).ravel()
                se = tp / (tp + fn) * 100.0
                sp = tn / (tn + fp) * 100.0
                senss.append(se)
                specs.append(sp)
                bals.append(0.5 * (se + sp))
                aucs.append(roc_auc_score(y4[te_idx], sc))

        acc_arr, bal_arr, auc_arr = np.array(accs), np.array(bals), np.array(aucs)
        am, asd = float(acc_arr.mean()), float(acc_arr.std(ddof=1))
        rows.append({
            "Protocol": label,
            "Acc_Mean_SD": f"{am:.1f} ± {asd:.1f}",
            "Acc_196SD_Raw": f"[{am - 1.96*asd:.1f}, {am + 1.96*asd:.1f}]",
            "Acc_Emp95_Pct": f"[{np.percentile(acc_arr, 2.5):.1f}, {np.percentile(acc_arr, 97.5):.1f}]",
            "Bal_Mean_SD": f"{bal_arr.mean():.1f} ± {bal_arr.std(ddof=1):.1f}",
            "Sens_Mean_SD": f"{np.mean(senss):.1f} ± {np.std(senss, ddof=1):.1f}",
            "Spec_Mean_SD": f"{np.mean(specs):.1f} ± {np.std(specs, ddof=1):.1f}",
            "AUC_Mean_SD": f"{auc_arr.mean():.3f} ± {auc_arr.std(ddof=1):.3f}",
            "Depth0_Count": int(depths.count(0)),
            "Depth_Mean_Med": f"{np.mean(depths):.2f} / {np.median(depths):.1f}",
        })

    mc_df = pd.DataFrame(rows)
    mc_df.to_csv(out_dir / "item_core5_mc_1000_summary.csv", index=False, encoding="utf-8-sig")
    return mc_df


# =============================================================================
# 6. Dedicated Exportable Dataset (CSV + Multi-Sheet Excel) & Exploratory Trees
# =============================================================================

def build_and_save_item_core5_dataset(
    df, uni_df, pairs_df, summary_df, out_dir,
    ratios_df=None, ratios_meta=None, ratio_uni_df=None,
):
    X_pcl, X_ptci, meds, hosp, chron = _get_normalized_item_matrices(df)
    y4 = df["Target_4Q"].values.astype(int)
    cvs = get_cv_splitters()

    b_i, s_i, w_i = _select_domain_anchored_items_infold(X_pcl, X_ptci, y4)
    X_dom, dom_names = _build_domain_core5_matrix(X_pcl, X_ptci, meds, hosp, chron, b_i, s_i, w_i, mode="diff")
    X_dom_lr, dom_lr_names = _build_domain_core5_matrix(X_pcl, X_ptci, meds, hosp, chron, b_i, s_i, w_i, mode="logratio")

    top5_pairs = _select_top_cross_pairs_infold(X_pcl, X_ptci, y4, top_k=5, enforce_item_diversity=True)
    p_i, q_i = top5_pairs[0]
    X_cp, cp_names = _build_cross_pair_core5_matrix(X_pcl, X_ptci, meds, hosp, chron, p_i, q_i, mode="core5")
    X_top5, top5_names = _build_top5_cross_pairs_matrix(X_pcl, X_ptci, top5_pairs)

    # Theoretical ratios (compute if not provided)
    if ratios_df is None or ratios_meta is None:
        ratios_df, ratios_meta = _make_theoretical_ratios(df)
    if ratio_uni_df is None:
        ratio_uni_df = _compute_theoretical_ratio_univariate(df, ratios_df, ratios_meta)

    ds = pd.DataFrame(index=df.index)
    ds["Participant_ID"] = np.arange(1, len(df) + 1)
    for col in ["Target_4Q", "Target_4Q_Score", "Target_3Q", "Target_3Q_Score", "Psych_Meds", "Psych_Hosp", "Chronicity_Index"]:
        ds[col] = df[col].values

    for col in CORE_5:
        ds[f"Subscale_{col}"] = df[col].values

    # Theoretical subscale ratios (reference framework)
    for col in ratios_df.columns:
        ds[col] = np.round(ratios_df[col].values, 5)

    for k, name in enumerate(dom_names):
        ds[f"ItemCore5_Dom__{name}"] = np.round(X_dom[:, k], 5)
    ds[f"ItemCore5_Dom__{dom_lr_names[-1]}"] = np.round(X_dom_lr[:, -1], 5)

    for k, name in enumerate(cp_names):
        ds[f"ItemCore5_CrossPair__{name}"] = np.round(X_cp[:, k], 5)

    for k, name in enumerate(top5_names):
        ds[f"Top5_CrossInt__{name}"] = np.round(X_top5[:, k], 5)

    for idx, c in enumerate(PCL_20):
        ds[f"{c}_Norm"] = np.round(X_pcl[:, idx], 5)
    for idx, c in enumerate(PTCI_33):
        ds[f"{c}_Norm"] = np.round(X_ptci[:, idx], 5)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    csv_proc = DATA_PROCESSED_DIR / "core5_item_level_dataset.csv"
    csv_out = out_dir / "core5_item_level_dataset.csv"
    ds.to_csv(csv_proc, index=False, encoding="utf-8-sig")
    ds.to_csv(csv_out, index=False, encoding="utf-8-sig")

    metadata_rows = [
        {"Section": "Methodological Scope", "Detail": "Standard 4-cluster PCL-5 and 3-subscale official PTCI structures are preserved unchanged."},
        {"Section": "Psychometric Clarification", "Detail": "Cross-questionnaire terms are exploratory statistical predictor interactions (normalized [0,1] item products), NOT summed scale scores or new psychometric subscales."},
        {"Section": "Leak-Free Validation Note", "Detail": "Full-sample derived columns in this file are for descriptive exploration only; all reported CV and 1,000-iter MC metrics re-select items strictly inside each training fold."},
        {"Section": "Full-Sample Domain Item-Core-5", "Detail": f"PCL_B={PCL_20[b_i]}, PTCI_Self={PTCI_33[s_i]}, PTCI_World={PTCI_33[w_i]} (3 questionnaire items + Psych_Meds + Psych_Hosp; 94.3% item reduction vs 53 items)."},
        {"Section": "Full-Sample Cross-Pair Item-Core-5", "Detail": f"Top cross-questionnaire pair: {PCL_20[p_i]} × {PTCI_33[q_i]} (2 questionnaire items + Psych_Meds + Psych_Hosp; 96.2% item reduction vs 53 items)."},
        {"Section": "Full-Sample Top-5 Cross-Scale Pairs", "Detail": ", ".join(top5_names)},
        {"Section": "Theoretical Prior — Item Pairs (10)",
         "Detail": ", ".join(f"{k[0]}×{k[1]}" for k in THEORETICAL_ITEM_PAIRS.keys())
                   + " — see Theoretical_Rationale column in Top50_CrossScale_Pairs sheet (also in full 660-pair CSV with Theoretical_Prior flag)"},
        {"Section": "Theoretical Prior — Subscale Ratios (10)",
         "Detail": ", ".join(ratios_meta.keys())
                   + " — see Theoretical_Ratios sheet for univariate stats and FDR-corrected p-values"},
        {"Section": "Theoretical Ratio Note",
         "Detail": "Subscale ratios (TR_*) use intact subscale scores as a REFERENCE FRAMEWORK (not replacements for the single-item Core-5 analysis). Single-item analogs are the Diff_/LogRatio_ columns above."},
    ]
    meta_df = pd.DataFrame(metadata_rows)

    for xlsx_path in (DATA_PROCESSED_DIR / "core5_item_level_dataset.xlsx", out_dir / "core5_item_level_dataset.xlsx"):
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            meta_df.to_excel(writer, sheet_name="Metadata_Scope", index=False)
            summary_df.to_excel(writer, sheet_name="LeakFree_Model_Summary", index=False)
            ds.to_excel(writer, sheet_name="Item_Core5_Dataset", index=False)
            uni_df.to_excel(writer, sheet_name="Univariate_Items_56", index=False)
            pairs_df.head(50).to_excel(writer, sheet_name="Top50_CrossScale_Pairs", index=False)
            ratio_uni_df.to_excel(writer, sheet_name="Theoretical_Ratios", index=False)

    tree_texts = []
    for slug, title_prefix, X_mat, f_names in [
        ("item_core5_domain_4Q", f"Exploratory Full-Sample Item-Core-5 Domain ({PCL_20[b_i]}, {PTCI_33[s_i]}, {PTCI_33[w_i]})", X_dom, dom_names),
        ("item_core5_crosspair_4Q", f"Exploratory Full-Sample Item-Core-5 Cross-Pair ({PCL_20[p_i]} × {PTCI_33[q_i]})", X_cp, cp_names),
    ]:
        bp_vis = _tune_dt_infold(X_mat, y4, cvs["gs"])
        clf_vis = _make_dt(bp_vis).fit(X_mat, y4)
        app_acc = accuracy_score(y4, clf_vis.predict(X_mat)) * 100.0
        t_dict, n_pruned = plot_collapsed_tree(
            clf_vis, f_names, X_mat, y4,
            title=f"{title_prefix}\nApparent full-sample composition (Acc={app_acc:.1f}%; NOT validated CV) | merged={{merged}}",
            save_base=out_dir / f"tree_{slug}",
            class_names=CLASS_LABELS,
        )
        tree_texts.append(f"=== {title_prefix} (apparent_acc={app_acc:.1f}%, merged={n_pruned}) ===\n" + collapsed_tree_to_text(t_dict))

    (out_dir / "collapsed_trees_step6_item_core5.txt").write_text("\n".join(tree_texts), encoding="utf-8")
    return ds


# =============================================================================
# 7. Main Entry Point
# =============================================================================

def _load_or_prepare_df(rebuild_data=False):
    processed_csv = DATA_PROCESSED_DIR / "ptsd_pipeline_data.csv"
    if not rebuild_data and processed_csv.exists():
        df = pd.read_csv(processed_csv)
        if len(df) == 80 and all(c in df.columns for c in (PCL_20 + PTCI_33 + CORE_5 + ["Target_4Q", "Target_4Q_Score"])):
            print(f"[Step 6] Loaded existing processed dataset: {processed_csv} ({df.shape[0]} rows x {df.shape[1]} cols)")
            return df
    print("[Step 6] Preparing dataset from raw Excel via step1_prepare_data...")
    return prepare_dataset(save=True)


def run_step6(df=None, run_mc_1000=True, n_iter_mc=N_ITER_MC):
    """Execute Step 6: Exploratory Item-Level Core-5 & Cross-Questionnaire Item Interaction Analysis."""
    t0 = time.time()
    if df is None:
        df = _load_or_prepare_df(rebuild_data=False)

    out_dir = OUT_ROOT / "step6_item_level_core5"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 6A: Item relationships (univariate + 660 cross-pairs) ----
    print("\n=== Step 6A: Extracting Univariate & 660 Cross-Questionnaire Single-Item Relationships ===")
    uni_df, pairs_df, within_df = extract_item_relationships(df, out_dir)
    print("Top-10 Cross-Questionnaire Item Pairs (PCL_i x PTCI_j):")
    print(pairs_df[["PCL_Item", "PTCI_Item", "Pair_AUC_4Q", "Max_Single_AUC", "Synergy_Delta_AUC",
                     "Pair_Spearman_r_4QScore", "CoEndorse_N_PCLge3_PTCIge5", "CoEndorse_ScreenPos_Pct",
                     "Theoretical_Prior"]].head(10).to_string(index=False))

    # ---- 6A-2: Theoretical ratios (subscale reference framework) ----
    print("\n=== Step 6A-2: Computing 10 Theoretical Subscale Ratios (Reference Framework) ===")
    ratios_df, ratios_meta = _make_theoretical_ratios(df)
    ratio_uni_df = _compute_theoretical_ratio_univariate(df, ratios_df, ratios_meta)
    ratio_uni_df.to_csv(out_dir / "theoretical_ratios_univariate.csv", index=False, encoding="utf-8-sig")

    with open(out_dir / "theoretical_priors_metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "item_pairs_10": {f"{k[0]}×{k[1]}": {"theory": v[0], "reference": v[1]}
                              for k, v in THEORETICAL_ITEM_PAIRS.items()},
            "subscale_ratios_10": ratios_meta,
            "note": (
                "10 cross-questionnaire item pairs (Theoretical_Prior=YES in 660-pair CSV) and "
                "10 subscale ratios (TR_* in theoretical_ratios_univariate.csv) are pre-specified "
                "theoretically. All other 650 cross-questionnaire item products and 718 within-scale "
                "pairs are exploratory and FDR-controlled (Benjamini-Hochberg)."
            ),
        }, f, indent=2, ensure_ascii=False)

    print("Top-10 Theoretical Subscale Ratios (reference framework):")
    print(ratio_uni_df[["Ratio_Name", "Theory", "ROC_AUC_4Q", "Spearman_r_4QScore",
                         "Spearman_FDR_q"]].to_string(index=False))

    print("\nTheoretical cross-questionnaire item pairs (10 flagged 'YES' in pairs_df):")
    theo_mask = pairs_df["Theoretical_Prior"] == "YES"
    if theo_mask.any():
        print(pairs_df.loc[theo_mask, [
            "PCL_Item", "PTCI_Item", "Pair_AUC_4Q", "Synergy_Delta_AUC",
            "Theoretical_Rationale"
        ]].to_string(index=False))
    else:
        print("  (None of the 10 pre-specified pairs appear in the top-10 rows — check full 660-pair CSV)")

    # ---- 6B: Leak-free evaluation ----
    print("\n=== Step 6B: Leak-Free Evaluation of Item-Level Core-5 vs Subscale Core-5 (4Q) ===")
    summary_df, audit_df, stab_df = evaluate_item_core5_models(df, out_dir)
    print(summary_df[["Model", "Items_Required", "Acc_5F", "Bal_5F", "AUC_5F",
                       "Nested_Acc", "Nested_Bal", "Nested_AUC"]].to_string(index=False))

    # ---- 6C: MC audit ----
    mc_df = None
    if run_mc_1000:
        print(f"\n=== Step 6C: Running {n_iter_mc}-Iteration Leak-Free MC CCP-Pruning Audit on Item-Core-5 ===")
        mc_df = run_item_core5_mc_1000(df, out_dir, n_iter=n_iter_mc)
        print(mc_df[["Protocol", "Acc_Mean_SD", "Acc_Emp95_Pct", "Bal_Mean_SD",
                      "AUC_Mean_SD", "Depth0_Count"]].to_string(index=False))

    # ---- 6D: Dedicated dataset + Excel + exploratory trees ----
    print("\n=== Step 6D: Building Dedicated Item-Level Core-5 Dataset (CSV + XLSX) & Exploratory Trees ===")
    ds = build_and_save_item_core5_dataset(
        df, uni_df, pairs_df, summary_df, out_dir,
        ratios_df=ratios_df, ratios_meta=ratios_meta, ratio_uni_df=ratio_uni_df,
    )
    print(f"Dedicated dataset saved: {DATA_PROCESSED_DIR / 'core5_item_level_dataset.xlsx'} ({ds.shape[0]} rows x {ds.shape[1]} cols)")
    print(f"All Step 6 outputs saved to: {out_dir} (total time: {time.time() - t0:.1f}s)")

    return {
        "summary": summary_df,
        "audit": audit_df,
        "stability": stab_df,
        "univariate": uni_df,
        "cross_pairs_660": pairs_df,
        "within_pairs": within_df,
        "theoretical_ratios": ratio_uni_df,
        "mc_1000": mc_df,
        "dataset": ds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Step 6: Exploratory Item-Level Core-5 & Cross-Questionnaire Interactions (Standalone).")
    parser.add_argument("--rebuild-data", action="store_true", help="Re-read raw Excel via step1 instead of loading processed CSV.")
    parser.add_argument("--skip-mc", action="store_true", help="Skip 1,000-iteration MC pruning audit for a faster quick run.")
    parser.add_argument("--mc-iters", type=int, default=N_ITER_MC, help="Number of Monte Carlo iterations (default: 1000).")
    args = parser.parse_args()

    df_in = _load_or_prepare_df(rebuild_data=args.rebuild_data)
    run_step6(df_in, run_mc_1000=(not args.skip_mc), n_iter_mc=args.mc_iters)