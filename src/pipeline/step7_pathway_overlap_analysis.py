# -*- coding: utf-8 -*-
"""
step7_pathway_overlap_analysis.py
=================================
Standalone & pipeline-integrable module for evaluating whether distinct shallow
Decision Tree pathways represent:
  (1) Equivalent / Surrogate pathways capturing the same latent risk construct
      and the same patients (Rashomon / surrogate-split hypothesis), OR
  (2) Distinct clinical phenotypes / subgroups capturing complementary patient
      profiles (clinical heterogeneity / equifinality hypothesis).

Key Analyses (strictly leak-free, identical Out-of-Fold CV splits):
  1. Individual pathway OOF performance (Stratified K-Fold or LOOCV).
  2. Pairwise agreement & patient-level overlap:
     - Cohen's Kappa (binary predictions)
     - Spearman rank correlation (predicted OOF probabilities)
     - Jaccard Index on True Positives (TP), False Negatives (FN), and Positive Calls
     - Exact McNemar's Test (overall correctness & positive-call discordance)
  3. Root & pathway feature redundancy (Spearman correlation + Mutual Information).
  4. Discordant case profiling (Only-A TP vs. Only-B TP; Shared TP vs. Consensus FN)
     across PCL-5 & PTCI subscales using Mann-Whitney U tests.
  5. Ensemble complementarity check (Soft Voting & Logical OR across pathways).
  6. Publication-ready figures (300 DPI) + formatted multi-sheet Excel report.

Standalone Usage:
    python step7_pathway_overlap_analysis.py ^
        --data dataset_processed.xlsx ^
        --target Target_4Q ^
        --cv stratified_5fold ^
        --out outputs_step7_overlap

Pipeline Integration (run_all.py):
    from step7_pathway_overlap_analysis import run_step7_pathway_overlap
    results = run_step7_pathway_overlap(
        data_path="dataset_processed.xlsx",
        target_col="Target_4Q",
        output_dir="outputs_step7_overlap",
    )
"""

from __future__ import annotations

import argparse
import os
import warnings
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from scipy.stats import binomtest, mannwhitneyu, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore", category=UserWarning)


# =============================================================================
# 1. DEFAULT CONFIGURATION (Edit pathways or pass custom dict to run_step7)
# =============================================================================

DEFAULT_PATHWAYS: Dict[str, List[str]] = {
    "P1_PCL3_PTCI32": ["PCL_3", "PTCI_32"],
    "P2_PsychMeds_PTCI16": ["Psych_Meds", "PTCI_16"],
    "P3_PCL2_PCL15": ["PCL_2", "PCL_15"],
    "P4_PCL15_PTCI16": ["PCL_15", "PTCI_16"],
    "P5_PCL20_PTCI16": ["PCL_20", "PTCI_16"],
    "P6_3Item_Heuristic": ["PCL_3", "PTCI_32", "PTCI_4"],
}

DEFAULT_PROFILE_COLS: List[str] = [
    "PTSD_B",
    "PTSD_C",
    "PTSD_D",
    "PTSD_E",
    "PTSD_Total",
    "PTCI_Self_Official",
    "PTCI_World_Official",
    "PTCI_Self_blame_Official",
    "PTCI_Total_Official",
    "Psych_Meds",
    "Psych_Hosp",
    "Has_Comorb",
    "Comorb_Mood",
    "Comorb_Addiction",
    "Trauma_War",
    "Trauma_Interpersonal",
    "SBQ_2",
    "Target_4Q_Score",
]


# =============================================================================
# 2. CORE STATISTICAL HELPERS
# =============================================================================

def load_dataset(
    data_path: str | Path,
    sheet_name: str | int = 0,
    target_col: str = "Target_4Q",
    sbqr_col: Optional[str] = None,
    cut_score: float = 8.0,
) -> pd.DataFrame:
    """Load Excel or CSV dataset and ensure binary target column exists."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=sheet_name)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    if target_col not in df.columns:
        if sbqr_col and sbqr_col in df.columns:
            df[target_col] = (pd.to_numeric(df[sbqr_col], errors="coerce") >= cut_score).astype(int)
        else:
            raise KeyError(
                f"Target column '{target_col}' not found in dataset. "
                f"Available columns: {list(df.columns)[:20]}..."
            )

    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    df[target_col] = pd.to_numeric(df[target_col], errors="raise").astype(int)
    unique_vals = set(df[target_col].unique())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(f"Target column '{target_col}' must be binary (0/1). Found: {unique_vals}")

    return df


def build_cv_splits(
    y: np.ndarray,
    cv_mode: str = "stratified_5fold",
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate identical deterministic CV splits shared across all pathways."""
    if cv_mode.lower() == "loocv":
        splitter = LeaveOneOut()
        return list(splitter.split(np.zeros(len(y)), y))
    elif cv_mode.lower() in {"stratified_5fold", "stratified_kfold", "kfold"}:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(splitter.split(np.zeros(len(y)), y))
    else:
        raise ValueError(f"Unknown cv_mode='{cv_mode}'. Use 'stratified_5fold' or 'loocv'.")


def run_pathway_oof(
    df: pd.DataFrame,
    features: List[str],
    y: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    max_depth: int = 2,
    min_samples_leaf: int = 5,
    ccp_alpha: float = 0.0,
    class_weight: Optional[str] = "balanced",
    threshold: float = 0.5,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fit a leak-free shallow Decision Tree using ONLY `features` on shared CV splits.
    Returns OOF predicted probabilities (class 1) and OOF binary predictions.
    """
    X = df[features].apply(pd.to_numeric, errors="coerce").values
    oof_prob = np.zeros(len(y), dtype=float)
    oof_pred = np.zeros(len(y), dtype=int)

    for train_idx, test_idx in splits:
        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "dt",
                    DecisionTreeClassifier(
                        max_depth=max_depth,
                        min_samples_leaf=min_samples_leaf,
                        ccp_alpha=ccp_alpha,
                        class_weight=class_weight,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        pipe.fit(X[train_idx], y[train_idx])
        probs = pipe.predict_proba(X[test_idx])[:, 1]
        oof_prob[test_idx] = probs
        oof_pred[test_idx] = (probs >= threshold).astype(int)

    return oof_prob, oof_pred


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict[str, float]:
    """Compute standard clinical screening metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = precision_score(y_true, y_pred, zero_division=0)
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_prob)

    return {
        "ROC_AUC": round(float(auc), 4),
        "Balanced_Acc": round(float(bal_acc), 4),
        "Sensitivity": round(float(sensitivity), 4),
        "Specificity": round(float(specificity), 4),
        "PPV_Precision": round(float(ppv), 4),
        "NPV": round(float(npv), 4),
        "F1": round(float(f1), 4),
        "Brier_Score": round(float(brier), 4),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


def jaccard_index(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Jaccard similarity |A ∩ B| / |A ∪ B| for boolean masks."""
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return np.nan
    inter = np.logical_and(mask_a, mask_b).sum()
    return float(inter / union)


def exact_mcnemar(bin_a: np.ndarray, bin_b: np.ndarray) -> Dict[str, Any]:
    """
    Exact two-sided McNemar's test using exact binomial test on discordant counts.
    b = (A == 1 and B == 0), c = (A == 0 and B == 1).
    """
    a = np.asarray(bin_a, dtype=int)
    b_arr = np.asarray(bin_b, dtype=int)
    n10 = int(np.sum((a == 1) & (b_arr == 0)))
    n01 = int(np.sum((a == 0) & (b_arr == 1)))
    n_disc = n10 + n01

    if n_disc == 0:
        return {
            "n10_A_only": 0,
            "n01_B_only": 0,
            "n_discordant": 0,
            "chi2_cc": 0.0,
            "p_exact": 1.0,
        }

    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / n_disc if abs(n10 - n01) > 0 else 0.0
    p_exact = float(binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "n10_A_only": n10,
        "n01_B_only": n01,
        "n_discordant": n_disc,
        "chi2_cc": round(float(chi2_cc), 4),
        "p_exact": round(p_exact, 4),
    }


def classify_pair_hypothesis(kappa: float, tp_jacc: float, r_prob: float) -> str:
    """Rule-of-thumb diagnostic label supporting Discussion framing."""
    if pd.isna(kappa) or pd.isna(tp_jacc):
        return "Insufficient Data"
    if kappa >= 0.70 and tp_jacc >= 0.75:
        return "Hypothesis 1: Equivalent / Surrogate Pathways"
    if kappa <= 0.45 or tp_jacc <= 0.55:
        return "Hypothesis 2: Distinct / Complementary Subtypes"
    return "Hybrid: Shared Core + Pathway-Specific Fringe"


# =============================================================================
# 3. PAIRWISE OVERLAP, REDUNDANCY, DISCORDANT PROFILING & ENSEMBLE
# =============================================================================

def compute_pairwise_overlap(
    y: np.ndarray,
    oof_preds: Dict[str, np.ndarray],
    oof_probs: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute pairwise overlap stats table and symmetric Kappa, TP-Jaccard, Spearman matrices."""
    names = list(oof_preds.keys())
    kappa_mat = pd.DataFrame(1.0, index=names, columns=names, dtype=float)
    tp_jacc_mat = pd.DataFrame(1.0, index=names, columns=names, dtype=float)
    prob_r_mat = pd.DataFrame(1.0, index=names, columns=names, dtype=float)

    rows = []
    for a, b in combinations(names, 2):
        pred_a, pred_b = oof_preds[a], oof_preds[b]
        prob_a, prob_b = oof_probs[a], oof_probs[b]

        kappa = float(cohen_kappa_score(pred_a, pred_b))
        agree_pct = float(np.mean(pred_a == pred_b))
        r_stat, r_p = spearmanr(prob_a, prob_b)
        r_stat = float(r_stat) if not np.isnan(r_stat) else np.nan
        r_p = float(r_p) if not np.isnan(r_p) else np.nan

        tp_a = (y == 1) & (pred_a == 1)
        tp_b = (y == 1) & (pred_b == 1)
        fn_a = (y == 1) & (pred_a == 0)
        fn_b = (y == 1) & (pred_b == 0)
        pos_a = pred_a == 1
        pos_b = pred_b == 1

        tp_jacc = jaccard_index(tp_a, tp_b)
        fn_jacc = jaccard_index(fn_a, fn_b)
        pos_jacc = jaccard_index(pos_a, pos_b)

        # McNemar on overall correctness (1 = correct, 0 = error)
        corr_a = (pred_a == y).astype(int)
        corr_b = (pred_b == y).astype(int)
        mcn_corr = exact_mcnemar(corr_a, corr_b)

        # McNemar on raw high-risk calls (1 = flagged high-risk, 0 = low-risk)
        mcn_pos = exact_mcnemar(pred_a, pred_b)

        kappa_mat.loc[a, b] = kappa_mat.loc[b, a] = round(kappa, 4)
        tp_jacc_mat.loc[a, b] = tp_jacc_mat.loc[b, a] = round(tp_jacc, 4) if not np.isnan(tp_jacc) else np.nan
        prob_r_mat.loc[a, b] = prob_r_mat.loc[b, a] = round(r_stat, 4) if not np.isnan(r_stat) else np.nan

        rows.append(
            {
                "Pathway_A": a,
                "Pathway_B": b,
                "Raw_Agreement": round(agree_pct, 4),
                "Cohens_Kappa": round(kappa, 4),
                "Spearman_Prob_r": round(r_stat, 4) if not np.isnan(r_stat) else np.nan,
                "Spearman_Prob_p": round(r_p, 4) if not np.isnan(r_p) else np.nan,
                "TP_Jaccard": round(tp_jacc, 4) if not np.isnan(tp_jacc) else np.nan,
                "FN_Jaccard": round(fn_jacc, 4) if not np.isnan(fn_jacc) else np.nan,
                "PosCall_Jaccard": round(pos_jacc, 4) if not np.isnan(pos_jacc) else np.nan,
                "Both_TP": int(np.sum(tp_a & tp_b)),
                "Only_A_TP": int(np.sum(tp_a & ~tp_b)),
                "Only_B_TP": int(np.sum(~tp_a & tp_b)),
                "Both_FN": int(np.sum(fn_a & fn_b)),
                "McNemar_Correct_Aonly": mcn_corr["n10_A_only"],
                "McNemar_Correct_Bonly": mcn_corr["n01_B_only"],
                "McNemar_Correct_p_exact": mcn_corr["p_exact"],
                "McNemar_PosCall_p_exact": mcn_pos["p_exact"],
                "Empirical_Verdict": classify_pair_hypothesis(kappa, tp_jacc, r_stat),
            }
        )

    pairwise_df = pd.DataFrame(rows)
    return pairwise_df, kappa_mat, tp_jacc_mat, prob_r_mat


def compute_feature_redundancy(
    df: pd.DataFrame,
    pathways: Dict[str, List[str]],
    y: np.ndarray,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Spearman correlation matrix & target mutual information for pathway features."""
    unique_feats = []
    for cols in pathways.values():
        for c in cols:
            if c not in unique_feats:
                unique_feats.append(c)

    sub = df[unique_feats].apply(pd.to_numeric, errors="coerce")
    corr_mat = sub.corr(method="spearman").round(4)

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(sub)
    mi_vals = mutual_info_classif(X_imp, y, random_state=random_state)

    summary_rows = []
    for i, f1 in enumerate(unique_feats):
        for j in range(i + 1, len(unique_feats)):
            f2 = unique_feats[j]
            valid = sub[[f1, f2]].dropna()
            r_val, p_val = spearmanr(valid[f1], valid[f2])
            summary_rows.append(
                {
                    "Feature_1": f1,
                    "Feature_2": f2,
                    "Spearman_r": round(float(r_val), 4),
                    "p_value": round(float(p_val), 4),
                    "MI_Target_F1": round(float(mi_vals[i]), 4),
                    "MI_Target_F2": round(float(mi_vals[j]), 4),
                    "Surrogate_Signal": (
                        "Strong Redundancy (|r|>=0.50)"
                        if abs(r_val) >= 0.50
                        else "Moderate (0.30<=|r|<0.50)"
                        if abs(r_val) >= 0.30
                        else "Low / Independent (|r|<0.30)"
                    ),
                }
            )

    return corr_mat, pd.DataFrame(summary_rows)


def profile_discordant_cases(
    df: pd.DataFrame,
    y: np.ndarray,
    oof_preds: Dict[str, np.ndarray],
    profile_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compare clinical profiles of:
      1) Pairwise discordant True Positives (Only_A_TP vs. Only_B_TP)
      2) Consensus High-Risk Caught (>=50% pathways TP) vs. Consensus Missed (all pathways FN)
    """
    avail_profile = [c for c in profile_cols if c in df.columns]
    if not avail_profile:
        return pd.DataFrame(), pd.DataFrame()

    names = list(oof_preds.keys())
    stat_rows = []

    # 1. Pairwise Only_A_TP vs. Only_B_TP
    for a, b in combinations(names, 2):
        only_a = (y == 1) & (oof_preds[a] == 1) & (oof_preds[b] == 0)
        only_b = (y == 1) & (oof_preds[a] == 0) & (oof_preds[b] == 1)
        n_a, n_b = int(only_a.sum()), int(only_b.sum())

        for col in avail_profile:
            vals_a = pd.to_numeric(df.loc[only_a, col], errors="coerce").dropna()
            vals_b = pd.to_numeric(df.loc[only_b, col], errors="coerce").dropna()
            if len(vals_a) >= 2 and len(vals_b) >= 2:
                u_stat, p_val = mannwhitneyu(vals_a, vals_b, alternative="two-sided")
                p_out = round(float(p_val), 4)
            else:
                u_stat, p_out = np.nan, np.nan

            stat_rows.append(
                {
                    "Comparison": f"Only_{a}_TP vs Only_{b}_TP",
                    "Clinical_Feature": col,
                    "n_Group1": n_a,
                    "Group1_Median": round(float(vals_a.median()), 3) if len(vals_a) else np.nan,
                    "Group1_Mean": round(float(vals_a.mean()), 3) if len(vals_a) else np.nan,
                    "n_Group2": n_b,
                    "Group2_Median": round(float(vals_b.median()), 3) if len(vals_b) else np.nan,
                    "Group2_Mean": round(float(vals_b.mean()), 3) if len(vals_b) else np.nan,
                    "MannWhitney_p": p_out,
                }
            )

    # 2. Global high-risk cases: Consensus TP vs. Partial TP vs. Missed by All (FN)
    pred_mat = np.column_stack([oof_preds[n] for n in names])
    pos_votes = pred_mat.sum(axis=1)
    n_models = len(names)

    group_labels = np.full(len(y), "True_LowRisk", dtype=object)
    group_labels[(y == 1) & (pos_votes == n_models)] = "All_Pathways_TP"
    group_labels[(y == 1) & (pos_votes > 0) & (pos_votes < n_models)] = "Discordant_Partial_TP"
    group_labels[(y == 1) & (pos_votes == 0)] = "All_Pathways_FN"

    summary_df = df[avail_profile].apply(pd.to_numeric, errors="coerce").copy()
    summary_df["Risk_Detection_Group"] = group_labels
    group_summary = (
        summary_df.groupby("Risk_Detection_Group")[avail_profile]
        .agg(["count", "mean", "median", "std"])
        .round(3)
    )
    # Flatten multi-index columns for clean Excel export
    group_summary.columns = [f"{col}_{stat}" for col, stat in group_summary.columns]
    group_summary = group_summary.reset_index()

    return pd.DataFrame(stat_rows), group_summary


def evaluate_ensemble_complementarity(
    y: np.ndarray,
    oof_preds: Dict[str, np.ndarray],
    oof_probs: Dict[str, np.ndarray],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Compare individual pathways against Soft Voting, Majority Voting, and Logical-OR rules."""
    names = list(oof_preds.keys())
    prob_mat = np.column_stack([oof_probs[n] for n in names])
    pred_mat = np.column_stack([oof_preds[n] for n in names])

    rows = []
    # Soft Voting (mean OOF probability)
    soft_prob = prob_mat.mean(axis=1)
    soft_pred = (soft_prob >= threshold).astype(int)
    rows.append({"Strategy": "Ensemble_SoftVoting_All", **compute_classification_metrics(y, soft_pred, soft_prob)})

    # Majority Vote (>= 50% of pathways flag high-risk)
    maj_prob = pred_mat.mean(axis=1)
    maj_pred = (maj_prob >= 0.5).astype(int)
    rows.append({"Strategy": "Ensemble_MajorityVote_All", **compute_classification_metrics(y, maj_pred, soft_prob)})

    # Logical OR (at least 1 pathway flags high-risk -> high-sensitivity safety net)
    or_pred = (pred_mat.sum(axis=1) >= 1).astype(int)
    rows.append({"Strategy": "Ensemble_LogicalOR_Any1", **compute_classification_metrics(y, or_pred, soft_prob)})

    # At least 2 pathways flag high-risk
    if len(names) >= 2:
        at2_pred = (pred_mat.sum(axis=1) >= 2).astype(int)
        rows.append({"Strategy": "Ensemble_AtLeast2_Pathways", **compute_classification_metrics(y, at2_pred, soft_prob)})

    # Core-3 ensemble if the first 3 pathways exist
    if len(names) >= 3:
        core3_prob = prob_mat[:, :3].mean(axis=1)
        core3_soft = (core3_prob >= threshold).astype(int)
        core3_or = (pred_mat[:, :3].sum(axis=1) >= 1).astype(int)
        rows.append({"Strategy": "Core3_SoftVoting", **compute_classification_metrics(y, core3_soft, core3_prob)})
        rows.append({"Strategy": "Core3_LogicalOR", **compute_classification_metrics(y, core3_or, core3_prob)})

    return pd.DataFrame(rows)


# =============================================================================
# 4. VISUALIZATION (PUBLICATION-READY 300 DPI FIGURES)
# =============================================================================

def plot_patient_pathway_heatmap(
    y: np.ndarray,
    oof_preds: Dict[str, np.ndarray],
    oof_probs: Dict[str, np.ndarray],
    out_path: Path,
    patient_ids: Optional[List[Any]] = None,
) -> None:
    """
    Generate Patient × Pathway Outcome Heatmap:
      Codes: 0 = TN (light grey-blue), 1 = FP (amber), 2 = FN (crimson), 3 = TP (emerald)
    Sorted by True Label (High-Risk first) then by number of pathways flagging high-risk.
    """
    names = list(oof_preds.keys())
    n_patients = len(y)
    n_paths = len(names)

    outcome_mat = np.zeros((n_patients, n_paths), dtype=int)
    for j, name in enumerate(names):
        p = oof_preds[name]
        outcome_mat[(y == 0) & (p == 0), j] = 0  # TN
        outcome_mat[(y == 0) & (p == 1), j] = 1  # FP
        outcome_mat[(y == 1) & (p == 0), j] = 2  # FN
        outcome_mat[(y == 1) & (p == 1), j] = 3  # TP

    votes = np.column_stack([oof_preds[n] for n in names]).sum(axis=1)
    mean_prob = np.column_stack([oof_probs[n] for n in names]).mean(axis=1)

    # Sort: High-risk (y=1) on top, descending by agreement votes, then Low-risk (y=0)
    order = np.lexsort((-mean_prob, -votes, -y))
    sorted_mat = outcome_mat[order]
    sorted_y = y[order]

    fig_height = max(7.5, min(16.0, n_patients * 0.14))
    fig, ax = plt.subplots(figsize=(max(8.5, n_paths * 1.45), fig_height))

    cmap = ListedColormap(["#DCE4EC", "#F0AD4E", "#D9534F", "#2E8B57"])
    ax.imshow(sorted_mat, aspect="auto", cmap=cmap, vmin=0, vmax=3, interpolation="nearest")

    # Separator line between High-Risk (y=1) and Low-Risk (y=0)
    n_pos = int(np.sum(sorted_y == 1))
    if 0 < n_pos < n_patients:
        ax.axhline(n_pos - 0.5, color="#1F2937", linewidth=2.2, linestyle="--")
        ax.text(
            n_paths - 0.35,
            (n_pos - 1) / 2,
            f"True High-Risk\n(n={n_pos})",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#991B1B",
            clip_on=False,
        )
        ax.text(
            n_paths - 0.35,
            n_pos + (n_patients - n_pos - 1) / 2,
            f"True Low-Risk\n(n={n_patients - n_pos})",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#334155",
            clip_on=False,
        )

    # Subtle gridlines
    ax.set_xticks(np.arange(n_paths))
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=10, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, n_paths, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_patients, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    if patient_ids is not None and n_patients <= 90:
        sorted_ids = [str(patient_ids[i]) for i in order]
        ax.set_yticks(np.arange(n_patients))
        ax.set_yticklabels(sorted_ids, fontsize=6.8)
    else:
        ax.set_ylabel("Patients (sorted by true risk & consensus votes)", fontsize=10.5)

    ax.set_title(
        "Patient × Pathway Out-of-Fold Diagnostic Overlap Heatmap\n"
        "(Sorted by True Risk Class and Cross-Pathway Consensus)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )

    legend_handles = [
        Patch(facecolor="#2E8B57", edgecolor="white", label="TP (High-Risk Caught)"),
        Patch(facecolor="#D9534F", edgecolor="white", label="FN (High-Risk Missed)"),
        Patch(facecolor="#F0AD4E", edgecolor="white", label="FP (False Alarm)"),
        Patch(facecolor="#DCE4EC", edgecolor="#CBD5E1", label="TN (Low-Risk Correct)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=4,
        frameon=True,
        fontsize=9.5,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_overlap_matrices(
    kappa_mat: pd.DataFrame,
    tp_jacc_mat: pd.DataFrame,
    prob_r_mat: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot 3-panel heatmap of Cohen's Kappa, TP Jaccard, and Spearman Probability r."""
    matrices = [
        (kappa_mat, "Cohen's Kappa (Binary OOF)", "YlGnBu", 0.0, 1.0),
        (tp_jacc_mat, "True-Positive Jaccard Index", "YlOrRd", 0.0, 1.0),
        (prob_r_mat, "Spearman r (OOF Probabilities)", "PuBuGn", -0.2, 1.0),
    ]

    n = len(kappa_mat)
    fig, axes = plt.subplots(1, 3, figsize=(max(14.5, n * 2.5), max(4.8, n * 0.85)))

    for ax, (mat, title, cmap, vmin, vmax) in zip(axes, matrices):
        vals = mat.values.astype(float)
        im = ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(mat.columns, rotation=35, ha="right", fontsize=8.8)
        ax.set_yticklabels(mat.index, fontsize=8.8)

        for i in range(n):
            for j in range(n):
                v = vals[i, j]
                txt = "NA" if np.isnan(v) else f"{v:.2f}"
                color = "white" if (not np.isnan(v) and v > (vmin + 0.62 * (vmax - vmin))) else "#111827"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=color)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle("Cross-Pathway Agreement & Patient-Level Overlap Matrices", fontsize=13.5, fontweight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_redundancy(corr_mat: pd.DataFrame, out_path: Path) -> None:
    """Plot Spearman correlation matrix across unique pathway features."""
    n = len(corr_mat)
    fig, ax = plt.subplots(figsize=(max(6.5, n * 0.85), max(5.5, n * 0.75)))
    vals = corr_mat.values.astype(float)

    im = ax.imshow(vals, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(corr_mat.columns, rotation=35, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(corr_mat.index, fontsize=9.5, fontweight="bold")

    for i in range(n):
        for j in range(n):
            v = vals[i, j]
            color = "white" if abs(v) >= 0.55 else "#111827"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color=color)

    ax.set_title("Feature Redundancy Check (Spearman Correlation Across Pathway Items)", fontsize=12, fontweight="bold", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman r")
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_clinical_profiles(
    df: pd.DataFrame,
    y: np.ndarray,
    oof_preds: Dict[str, np.ndarray],
    profile_cols: List[str],
    out_path: Path,
) -> None:
    """Plot standardized (z-score) mean subscale profiles across detection groups."""
    avail = [c for c in profile_cols if c in df.columns]
    if len(avail) < 2:
        return

    names = list(oof_preds.keys())
    votes = np.column_stack([oof_preds[n] for n in names]).sum(axis=1)
    n_models = len(names)

    groups = np.full(len(y), "Low-Risk (y=0)", dtype=object)
    groups[(y == 1) & (votes == n_models)] = "All Pathways TP"
    groups[(y == 1) & (votes > 0) & (votes < n_models)] = "Discordant / Partial TP"
    groups[(y == 1) & (votes == 0)] = "All Pathways FN (Missed)"

    sub = df[avail].apply(pd.to_numeric, errors="coerce")
    z_sub = (sub - sub.mean()) / sub.std(ddof=0).replace(0, np.nan)
    z_sub["Group"] = groups

    order_groups = [
        g
        for g in ["All Pathways TP", "Discordant / Partial TP", "All Pathways FN (Missed)", "Low-Risk (y=0)"]
        if (z_sub["Group"] == g).any()
    ]
    means = z_sub.groupby("Group")[avail].mean().reindex(order_groups)

    fig, ax = plt.subplots(figsize=(max(9.5, len(avail) * 1.1), 5.5))
    x = np.arange(len(avail))
    width = 0.8 / max(1, len(order_groups))
    colors = {
        "All Pathways TP": "#2E8B57",
        "Discordant / Partial TP": "#F0AD4E",
        "All Pathways FN (Missed)": "#D9534F",
        "Low-Risk (y=0)": "#64748B",
    }

    for idx, grp in enumerate(order_groups):
        n_grp = int((z_sub["Group"] == grp).sum())
        offset = (idx - (len(order_groups) - 1) / 2) * width
        ax.bar(
            x + offset,
            means.loc[grp].values,
            width=width,
            label=f"{grp} (n={n_grp})",
            color=colors.get(grp, "#3B82F6"),
            edgecolor="white",
            linewidth=0.6,
        )

    ax.axhline(0, color="#1F2937", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(avail, rotation=28, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Standardized Clinical Score (z-score)", fontsize=10.5)
    ax.set_title("Clinical Subscale Profiles Across Cross-Pathway Consensus & Discordant Groups", fontsize=12, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5. FORMATTED MULTI-SHEET EXCEL EXPORT
# =============================================================================

def export_excel_report(sheets: Dict[str, pd.DataFrame], out_xlsx: Path) -> None:
    """Export dictionary of DataFrames to a professionally styled Excel workbook."""
    header_fill = PatternFill(start_color="1F3864", end_color="1F3864", fill_type="solid")
    zebra_fill = PatternFill(start_color="F4F7FB", end_color="F4F7FB", fill_type="solid")
    header_font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="111827")
    thin_side = Side(style="thin", color="D1D5DB")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for sheet_name, df_sheet in sheets.items():
            safe_name = sheet_name[:31]
            if df_sheet is None or df_sheet.empty:
                pd.DataFrame({"Note": ["No applicable records for this analysis."]}).to_excel(
                    writer, sheet_name=safe_name, index=False
                )
            else:
                df_sheet.to_excel(writer, sheet_name=safe_name, index=False)

            ws = writer.sheets[safe_name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions

            for row_idx, row in enumerate(ws.iter_rows(), start=1):
                for cell in row:
                    cell.border = border
                    if row_idx == 1:
                        cell.fill = header_fill
                        cell.font = header_font
                        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    else:
                        cell.font = body_font
                        if row_idx % 2 == 1:
                            cell.fill = zebra_fill
                        cell.alignment = Alignment(vertical="center")

            for col_idx in range(1, ws.max_column + 1):
                col_letter = get_column_letter(col_idx)
                max_len = max(
                    len(str(ws.cell(row=r, column=col_idx).value or ""))
                    for r in range(1, min(ws.max_row + 1, 200))
                )
                ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 42)


# =============================================================================
# 6. MAIN PIPELINE ENTRY POINT (For both standalone & run_all.py integration)
# =============================================================================

def run_step7_pathway_overlap(
    data_path: str | Path = "data/processed/ptsd_pipeline_data.csv",
    target_col: str = "Target_4Q",
    id_col: Optional[str] = None,
    pathways: Optional[Dict[str, List[str]]] = None,
    profile_cols: Optional[List[str]] = None,
    cv_mode: str = "stratified_5fold",
    n_splits: int = 5,
    max_depth: int = 2,
    min_samples_leaf: int = 5,
    ccp_alpha: float = 0.0,
    class_weight: Optional[str] = "balanced",
    threshold: float = 0.5,
    random_state: int = 42,
    output_dir: str | Path = "outputs_step7_pathway_overlap",
    sheet_name: str | int = 0,
    sbqr_col: Optional[str] = None,
    cut_score: float = 8.0,
) -> Dict[str, Any]:
    """
    Execute the complete leak-free Pathway Overlap & Clinical Heterogeneity Analysis.
    Returns a dictionary of all resulting DataFrames and output file paths.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(
        data_path=data_path,
        sheet_name=sheet_name,
        target_col=target_col,
        sbqr_col=sbqr_col,
        cut_score=cut_score,
    )
    y = df[target_col].values

    if id_col and id_col in df.columns:
        patient_ids = df[id_col].tolist()
    else:
        patient_ids = [f"PT_{i + 1:03d}" for i in range(len(df))]

    req_pathways = pathways if pathways is not None else DEFAULT_PATHWAYS
    active_pathways: Dict[str, List[str]] = {}
    for pname, cols in req_pathways.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"[WARNING] Skipping pathway '{pname}' — missing columns: {missing}")
        else:
            active_pathways[pname] = cols

    if len(active_pathways) < 2:
        raise ValueError(
            f"At least 2 valid pathways are required for overlap analysis. "
            f"Valid found: {list(active_pathways.keys())}"
        )

    prof_cols = profile_cols if profile_cols is not None else DEFAULT_PROFILE_COLS
    splits = build_cv_splits(y=y, cv_mode=cv_mode, n_splits=n_splits, random_state=random_state)

    # 1. Run OOF predictions per pathway on identical splits
    oof_probs: Dict[str, np.ndarray] = {}
    oof_preds: Dict[str, np.ndarray] = {}
    perf_rows = []

    for pname, cols in active_pathways.items():
        prob, pred = run_pathway_oof(
            df=df,
            features=cols,
            y=y,
            splits=splits,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            ccp_alpha=ccp_alpha,
            class_weight=class_weight,
            threshold=threshold,
            random_state=random_state,
        )
        oof_probs[pname] = prob
        oof_preds[pname] = pred
        perf_rows.append(
            {
                "Pathway": pname,
                "Features": " + ".join(cols),
                "CV_Mode": cv_mode,
                **compute_classification_metrics(y, pred, prob),
            }
        )

    perf_df = pd.DataFrame(perf_rows)

    # 2. Pairwise overlap & McNemar tests
    pairwise_df, kappa_mat, tp_jacc_mat, prob_r_mat = compute_pairwise_overlap(y, oof_preds, oof_probs)

    # 3. Feature redundancy check
    feat_corr_mat, feat_redundancy_df = compute_feature_redundancy(df, active_pathways, y, random_state)

    # 4. Ensemble complementarity check
    ensemble_df = evaluate_ensemble_complementarity(y, oof_preds, oof_probs, threshold=threshold)

    # 5. Discordant case profiling
    discordant_stats_df, group_profile_df = profile_discordant_cases(df, y, oof_preds, prof_cols)

    # 6. Patient-level master OOF table
    patient_df = pd.DataFrame({"Patient_ID": patient_ids, target_col: y})
    votes = np.zeros(len(y), dtype=int)
    for pname in active_pathways:
        patient_df[f"{pname}_Prob"] = np.round(oof_probs[pname], 4)
        patient_df[f"{pname}_Pred"] = oof_preds[pname]
        votes += oof_preds[pname]
    patient_df["HighRisk_Pathway_Votes"] = votes
    patient_df["All_Pathways_Agree"] = (votes == 0) | (votes == len(active_pathways))

    for col in prof_cols:
        if col in df.columns and col not in patient_df.columns:
            patient_df[col] = df[col].values

    # 7. Auto-interpretation table for quick manuscript reference
    mean_kappa = pairwise_df["Cohens_Kappa"].mean()
    mean_tp_jacc = pairwise_df["TP_Jaccard"].mean()
    best_single_auc = perf_df["ROC_AUC"].max()
    best_single_sens = perf_df["Sensitivity"].max()
    soft_row = ensemble_df.loc[ensemble_df["Strategy"] == "Ensemble_SoftVoting_All"].iloc[0]
    or_row = ensemble_df.loc[ensemble_df["Strategy"] == "Ensemble_LogicalOR_Any1"].iloc[0]

    interp_df = pd.DataFrame(
        [
            {"Metric": "Sample Size (N)", "Value": len(y), "Interpretation": f"High-risk={int(y.sum())}, Low-risk={int((y==0).sum())}"},
            {"Metric": "CV Scheme", "Value": cv_mode, "Interpretation": "Identical folds shared across all pathways (leak-free)"},
            {"Metric": "Mean Pairwise Cohen's Kappa", "Value": round(float(mean_kappa), 4), "Interpretation": ">=0.70 supports equivalent/surrogate; <=0.45 supports distinct subtypes"},
            {"Metric": "Mean Pairwise TP Jaccard", "Value": round(float(mean_tp_jacc), 4), "Interpretation": "Proportion of high-risk patients jointly caught across pathways"},
            {"Metric": "Best Single Pathway AUC", "Value": round(float(best_single_auc), 4), "Interpretation": f"Soft-Voting Ensemble AUC = {soft_row['ROC_AUC']:.4f}"},
            {"Metric": "Best Single Pathway Sensitivity", "Value": round(float(best_single_sens), 4), "Interpretation": f"Logical-OR Sensitivity = {or_row['Sensitivity']:.4f} (Specificity = {or_row['Specificity']:.4f})"},
        ]
    )

    # 8. Generate Figures
    fig1_path = out_dir / "Fig1_Patient_Pathway_Heatmap.png"
    fig2_path = out_dir / "Fig2_Overlap_Matrices.png"
    fig3_path = out_dir / "Fig3_Feature_Redundancy.png"
    fig4_path = out_dir / "Fig4_Clinical_Subscale_Profiles.png"

    plot_patient_pathway_heatmap(y, oof_preds, oof_probs, fig1_path, patient_ids=patient_ids)
    plot_overlap_matrices(kappa_mat, tp_jacc_mat, prob_r_mat, fig2_path)
    plot_feature_redundancy(feat_corr_mat, fig3_path)
    fig4_cols = [
        c for c in [
            "PTSD_B", "PTSD_C", "PTSD_D", "PTSD_E", "PTSD_Total",
            "PTCI_Self_Official", "PTCI_World_Official", "PTCI_Self_blame_Official",
            "Psych_Meds", "Psych_Hosp", "SBQ_2", "Target_4Q_Score"
        ] if c in df.columns
    ]
    plot_clinical_profiles(df, y, oof_preds, fig4_cols if len(fig4_cols) >= 2 else prof_cols, fig4_path)

    # 9. Export Excel workbook
    excel_path = out_dir / "Pathway_Overlap_Analysis_Results.xlsx"
    sheets = {
        "01_Pathway_Performance": perf_df,
        "02_Pairwise_Overlap_Stats": pairwise_df,
        "03_Kappa_Matrix": kappa_mat.reset_index().rename(columns={"index": "Pathway"}),
        "04_TP_Jaccard_Matrix": tp_jacc_mat.reset_index().rename(columns={"index": "Pathway"}),
        "05_Spearman_Prob_Matrix": prob_r_mat.reset_index().rename(columns={"index": "Pathway"}),
        "06_Feature_Redundancy": feat_redundancy_df,
        "07_Ensemble_Complementarity": ensemble_df,
        "08_Patient_Level_OOF": patient_df,
        "09_Discordant_Profile_Stats": discordant_stats_df,
        "10_Consensus_Group_Profiles": group_profile_df,
        "11_Auto_Interpretation": interp_df,
    }
    export_excel_report(sheets, excel_path)

    print("=" * 72)
    print(f"[Step 7 Complete] Pathway Overlap Analysis saved to: {out_dir.resolve()}")
    print(f"  - Excel Report : {excel_path.name}")
    print(f"  - Figures      : {fig1_path.name}, {fig2_path.name}, {fig3_path.name}, {fig4_path.name}")
    print("-" * 72)
    print(perf_df[["Pathway", "ROC_AUC", "Balanced_Acc", "Sensitivity", "Specificity", "TP", "FN"]].to_string(index=False))
    print("-" * 72)
    print(
        pairwise_df[
            ["Pathway_A", "Pathway_B", "Cohens_Kappa", "TP_Jaccard", "McNemar_Correct_p_exact", "Empirical_Verdict"]
        ].to_string(index=False)
    )
    print("=" * 72)

    return {
        "performance": perf_df,
        "pairwise": pairwise_df,
        "kappa_matrix": kappa_mat,
        "tp_jaccard_matrix": tp_jacc_mat,
        "spearman_prob_matrix": prob_r_mat,
        "feature_redundancy": feat_redundancy_df,
        "ensemble": ensemble_df,
        "patient_oof": patient_df,
        "discordant_stats": discordant_stats_df,
        "group_profiles": group_profile_df,
        "excel_path": str(excel_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leak-free Pathway Overlap & Clinical Subtype Analysis for Shallow Decision Trees."
    )
    parser.add_argument("--data", type=str, default="data/processed/ptsd_pipeline_data.csv", help="Path to Excel/CSV dataset.")
    parser.add_argument("--sheet", type=str, default="0", help="Excel sheet name or 0-based index (default: 0).")
    parser.add_argument("--target", type=str, default="Target_4Q", help="Binary target column (default: Target_4Q).")
    parser.add_argument("--id-col", type=str, default=None, help="Optional patient ID column.")
    parser.add_argument("--cv", type=str, default="stratified_5fold", choices=["stratified_5fold", "loocv"])
    parser.add_argument("--n-splits", type=int, default=5, help="Number of folds if cv=stratified_5fold.")
    parser.add_argument("--max-depth", type=int, default=2, help="Max depth of each pathway tree (default: 2).")
    parser.add_argument("--min-leaf", type=int, default=5, help="min_samples_leaf for pathway trees (default: 5).")
    parser.add_argument("--ccp-alpha", type=float, default=0.0, help="Cost-complexity pruning alpha (default: 0.0).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binary calls.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible CV splits & trees.")
    parser.add_argument("--out", type=str, default="outputs_step7_pathway_overlap", help="Output directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sheet_arg: str | int = int(args.sheet) if args.sheet.isdigit() else args.sheet
    run_step7_pathway_overlap(
        data_path=args.data,
        sheet_name=sheet_arg,
        target_col=args.target,
        id_col=args.id_col,
        cv_mode=args.cv,
        n_splits=args.n_splits,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_leaf,
        ccp_alpha=args.ccp_alpha,
        threshold=args.threshold,
        random_state=args.seed,
        output_dir=args.out,
    )
