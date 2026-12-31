"""Shared paths, constants, feature definitions, and evaluation helpers."""

from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold, StratifiedKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT_DIR / "data" / "ptsd-suicide-risk-dataset.xlsx"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUT_ROOT = ROOT_DIR / "outputs" / "pipeline"

RANDOM_STATE = 42
N_FOLDS = 5
N_REPEATS = 20
CLASSIFICATION_CUTOFF = 8.0
CLASS_LABELS = ["SBQ-R screen-negative", "SBQ-R screen-positive"]

# Base feature sets
DEMO_11 = [
    "Age",
    "Male",
    "Education_Ord",
    "Job_Ord",
    "Marital_Ord",
    "Children",
    "Own_Home",
    "Insured",
    "Income_Ord",
    "Psych_Meds",
    "Psych_Hosp",
]
PCL_20 = [f"PCL_{i}" for i in range(1, 21)]
PTCI_33 = [f"PTCI_{i}" for i in range(1, 34)]

PAPER_8 = [
    "PCL_B_Norm",
    "PCL_C_Norm",
    "PCL_D_Norm",
    "PCL_E_Norm",
    "PTCI_Self_Norm",
    "PTCI_World_Norm",
    "PTCI_Blame_Norm",
    "Comorbidity_Count",
]

PAPER_9 = [
    "PCL_B_Norm",
    "PCL_C_Norm",
    "PCL_D_Norm",
    "PCL_E_Norm",
    "PTCI_Self_Norm",
    "PTCI_World_Norm",
    "PTCI_Blame_Norm",
    "Has_Comorb",
    "SBQ_Q1_Attempt",
]

# DT full 20 (4Q): 3 PTCI subscales + 4 PCL clusters + 1 Trauma type + 1 Comorbidity (binary) + 11 demographics
DT_FULL_20 = [
    "PTCI_Self_Norm",
    "PTCI_World_Norm",
    "PTCI_Blame_Norm",
    "PCL_B_Norm",
    "PCL_C_Norm",
    "PCL_D_Norm",
    "PCL_E_Norm",
    "Trauma_War",
    "Has_Comorb",
] + DEMO_11

CORE_5 = [
    "Intrusion_x_NegSelf_x_Chron",
    "Intrusion_x_NegSelf_x_Meds",
    "PCL_B_Norm",
    "PTCI_Self_Norm",
    "Self_to_World_Ratio",
]

ENG_19 = [
    "PCL_B_Norm",
    "PCL_C_Norm",
    "PCL_D_Norm",
    "PCL_E_Norm",
    "PCL_Total_Norm",
    "PTCI_Self_Norm",
    "PTCI_World_Norm",
    "PTCI_Blame_Norm",
    "PTCI_Total_Norm",
    "Chronicity_Index",
    "Comorbidity_Count",
    "Intrusion_x_NegSelf",
    "Intrusion_x_PTCITot",
    "Intrusion_x_NegSelf_x_Meds",
    "Intrusion_x_NegSelf_x_Chron",
    "Self_to_World_Ratio",
    "Intrusion_Avoid_Ratio",
    "PCL_B_minus_C",
    "PTCI_Self_minus_Blame",
]

ITEMS_54 = PTCI_33 + PCL_20 + ["Has_Comorb"]
ITEMS_55 = ITEMS_54 + ["SBQ_Q1_Attempt"]
FULL_65 = DEMO_11 + PTCI_33 + PCL_20 + ["Has_Comorb"]
FULL_66 = FULL_65 + ["SBQ_Q1_Attempt"]

# Article Table 2 and Table 3 reference values (BMC Psychology, 2026)
ARTICLE_TABLE3 = pd.DataFrame(
    [
        {"Block": 1, "Article_R2": 0.22, "Article_Delta_R2": 0.22, "Article_F": 22.31, "Article_Delta_F": 22.31},
        {"Block": 2, "Article_R2": 0.28, "Article_Delta_R2": 0.05, "Article_F": 14.70, "Article_Delta_F": 5.73},
        {"Block": 3, "Article_R2": 0.41, "Article_Delta_R2": 0.13, "Article_F": 8.40, "Article_Delta_F": 4.08},
        {"Block": 4, "Article_R2": 0.55, "Article_Delta_R2": 0.14, "Article_F": 9.60, "Article_Delta_F": 7.50},
    ]
)

ARTICLE_MEAN_CHECKS = {
    "PTCI_Self_Thesis": 59.69,
    "PTCI_World_Thesis": 30.05,
    "PTCI_Self_blame_Thesis": 18.81,
    "PTCI_Total_Thesis": 108.55,
}


def safe_slug(name: str) -> str:
    """Return filesystem-safe slug for model/plot filenames."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def get_cv_splitters():
    """Return consistent CV splitters shared across all pipeline steps."""
    return {
        "oof": StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        "rep": RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=RANDOM_STATE),
        "gs": StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        "outer": StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        "inner": StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=1),
        "loo": LeaveOneOut(),
    }


def compute_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute percentage classification metrics, PPV, NPV, PR-AUC, and ROC-AUC for one fold."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "acc": accuracy_score(y_true, y_pred) * 100.0,
        "bal": balanced_accuracy_score(y_true, y_pred) * 100.0,
        "sens": (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0,
        "spec": (tn / (tn + fp) * 100.0) if (tn + fp) else 0.0,
        "ppv": (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0,
        "npv": (tn / (tn + fn) * 100.0) if (tn + fn) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0) * 100.0,
        "pr_auc": average_precision_score(y_true, y_score) * 100.0 if len(set(y_true)) > 1 else np.nan,
        "auc": roc_auc_score(y_true, y_score) * 100.0 if len(set(y_true)) > 1 else np.nan,
    }


def summarize_folds(folds: list[dict]) -> dict:
    """Aggregate fold metrics into mean and standard deviation."""
    out = {}
    for k in folds[0]:
        vals = [f[k] for f in folds]
        out[f"{k}_mean"] = float(np.nanmean(vals))
        out[f"{k}_std"] = float(np.nanstd(vals))
    return out
