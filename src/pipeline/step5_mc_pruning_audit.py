"""Step 5: 1,000-Iteration Monte Carlo CCP-Pruning & Feature Stability Audit (FULL_65, 4Q)
plus Supplementary Statistical Checks for Steps 2, 3, and 4 (Decision Trees only; no RF/LogReg).
"""

from collections import Counter, defaultdict
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CORE_5,
    DT_FULL_20,
    FULL_65,
    ITEMS_54,
    ITEMS_55,
    N_FOLDS,
    OUT_ROOT,
    PAPER_8,
    PAPER_9,
    PCL_20,
    PTCI_33,
    RANDOM_STATE,
    compute_fold_metrics,
    get_cv_splitters,
    summarize_folds,
)
from .step3_item_and_baseline_dts import _make_dt, _tune_dt_infold
from .step4_feature_selection_mi import FS_SPECS, PARAM_GRID_FS, _make_fs_pipe

N_ITER_MC = 1000
N_BOOT_CI = 2000
KEY_ITEMS_TO_TRACK = ["PCL_3", "PTCI_32", "PTCI_4", "PTCI_25", "PTCI_16", "PCL_2", "PCL_5", "Psych_Meds", "Age"]


# =============================================================================
# Helper Functions: Metrics, DeLong Test, Bootstrap CI, Tree-Level Extraction
# =============================================================================

def _safe_eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute classification metrics safely even when an unstratified split lacks one class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2
    sens = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else np.nan
    spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else np.nan
    bal = (0.5 * (sens + spec)) if (not np.isnan(sens) and not np.isnan(spec)) else np.nan
    ppv = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else np.nan
    npv = (tn / (tn + fn) * 100.0) if (tn + fn) > 0 else np.nan
    return {
        "acc": accuracy_score(y_true, y_pred) * 100.0,
        "bal": bal,
        "sens": sens,
        "spec": spec,
        "ppv": ppv,
        "npv": npv,
        "f1": f1_score(y_true, y_pred, zero_division=0) * 100.0 if (tp + fn) > 0 else np.nan,
        "pr_auc": average_precision_score(y_true, y_score) * 100.0 if both_classes else np.nan,
        "auc": roc_auc_score(y_true, y_score) * 100.0 if both_classes else np.nan,
        "single_class": int(not both_classes),
    }


def _extract_tree_levels(clf: DecisionTreeClassifier, feature_names: list[str], max_level: int = 3) -> dict:
    """Extract split features and thresholds at Level 1 (root/depth 0), Level 2 (depth 1), Level 3 (depth 2)."""
    t = clf.tree_
    levels = {lvl: [] for lvl in range(1, max_level + 1)}

    def dfs(node_id: int, depth: int):
        if t.children_left[node_id] == -1:  # leaf
            return
        lvl = depth + 1
        if lvl <= max_level:
            feat = feature_names[int(t.feature[node_id])]
            thr = float(t.threshold[node_id])
            levels[lvl].append((feat, thr))
        if lvl < max_level:
            dfs(int(t.children_left[node_id]), depth + 1)
            dfs(int(t.children_right[node_id]), depth + 1)

    dfs(0, 0)
    return levels


def _prune_on_internal_val(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_metric: str,
    seed: int,
) -> tuple[DecisionTreeClassifier, float, int]:
    """Fit full unpruned entropy tree (min_samples_leaf=1) and prune via ccp_alpha on internal val."""
    base = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=1, random_state=seed)
    path = base.cost_complexity_pruning_path(X_fit, y_fit)
    alphas = np.unique(np.maximum(path.ccp_alphas, 0.0))

    best_score = -1.0
    best_alpha = 0.0
    best_clf = None
    val_has_both = len(np.unique(y_val)) == 2

    for a in alphas:
        clf = DecisionTreeClassifier(
            criterion="entropy",
            min_samples_leaf=1,
            ccp_alpha=float(a),
            random_state=seed,
        ).fit(X_fit, y_fit)
        pred_v = clf.predict(X_val)
        if val_metric == "balanced_accuracy" and val_has_both:
            sc = balanced_accuracy_score(y_val, pred_v)
        else:
            sc = accuracy_score(y_val, pred_v)
        # Tie-breaking: >= selects the LARGEST ccp_alpha (simplest tree) among equal max validation scores
        if sc >= best_score - 1e-12:
            best_score = sc
            best_alpha = float(a)
            best_clf = clf

    return best_clf, best_alpha, len(alphas)


def delong_roc_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> dict:
    """Exact paired DeLong test (DeLong et al., 1988) comparing two correlated ROC-AUCs."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=float)
    sb = np.asarray(score_b, dtype=float)
    pos, neg = (y == 1), (y == 0)
    m, n = int(pos.sum()), int(neg.sum())

    def _structural(scores):
        sp = scores[pos][:, None]
        sn = scores[neg][None, :]
        psi = (sp > sn).astype(float) + 0.5 * (sp == sn).astype(float)
        return float(psi.mean()), psi.mean(axis=1), psi.mean(axis=0)

    auc_a, v10_a, v01_a = _structural(sa)
    auc_b, v10_b, v01_b = _structural(sb)
    s10 = np.cov(np.vstack([v10_a, v10_b]), ddof=1)
    s01 = np.cov(np.vstack([v01_a, v01_b]), ddof=1)
    cov = s10 / m + s01 / n

    diff = auc_b - auc_a
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se_diff = float(np.sqrt(max(var_diff, 0.0)))
    z = (diff / se_diff) if se_diff > 0 else 0.0
    p_val = float(2.0 * stats.norm.sf(abs(z))) if se_diff > 0 else 1.0
    return {
        "AUC_Reference": round(auc_a, 4),
        "AUC_Standardized": round(auc_b, 4),
        "Delta_AUC": round(diff, 4),
        "SE_Delta": round(se_diff, 4),
        "DeLong_z": round(z, 3),
        "DeLong_p": round(p_val, 4),
        "DeLong_CI95_Low": round(diff - 1.96 * se_diff, 4),
        "DeLong_CI95_High": round(diff + 1.96 * se_diff, 4),
    }


def _bootstrap_oof_ci(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray, n_boot: int = N_BOOT_CI, seed: int = RANDOM_STATE) -> dict:
    """Stratified percentile bootstrap 95% CIs on pooled out-of-fold predictions."""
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


# =============================================================================
# PART A: 1,000-Iteration Monte Carlo CCP-Pruning & Feature Stability Audit
# =============================================================================

def _run_mc_variant(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    variant_name: str,
    sampling: str,        # "unstrat_80_20" | "strat_80_20" | "bootstrap_80" | "bootstrap_64"
    val_metric: str,      # "accuracy" | "balanced_accuracy"
    refit_on_pool: bool,
    n_iter: int = N_ITER_MC,
    seed: int = RANDOM_STATE,
) -> dict:
    """Run 1,000 iterations of split -> unpruned entropy tree -> inner ccp_alpha pruning -> held-out test."""
    rng = np.random.default_rng(seed)
    n = len(y)
    n_train = int(round(0.80 * n))  # 64
    n_fit = int(round(0.80 * n_train))  # 51 (and 13 val)

    metrics_list = []
    depths, n_leaves_list, alphas_chosen, test_sizes = [], [], [], []
    level_tree_counts = {1: Counter(), 2: Counter(), 3: Counter()}
    level_node_counts = {1: Counter(), 2: Counter(), 3: Counter()}
    level_thresholds = {1: defaultdict(list), 2: defaultdict(list), 3: defaultdict(list)}
    trees_reaching = {1: 0, 2: 0, 3: 0}

    for i in range(n_iter):
        iter_seed = seed + i
        if sampling == "unstrat_80_20":
            perm = rng.permutation(n)
            tr_pool, te_idx = perm[:n_train], perm[n_train:]
            in_perm = rng.permutation(len(tr_pool))
            fit_idx = tr_pool[in_perm[:n_fit]]
            val_idx = tr_pool[in_perm[n_fit:]]

        elif sampling == "strat_80_20":
            sss_out = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=iter_seed)
            tr_pool, te_idx = next(sss_out.split(X, y))
            sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=iter_seed + 10000)
            fit_rel, val_rel = next(sss_in.split(X[tr_pool], y[tr_pool]))
            fit_idx, val_idx = tr_pool[fit_rel], tr_pool[val_rel]

        elif sampling in ("bootstrap_80", "bootstrap_64"):
            m_draw = n if sampling == "bootstrap_80" else n_train
            while True:
                boot_idx = rng.integers(0, n, size=m_draw)
                uniq_tr = np.unique(boot_idx)
                te_idx = np.setdiff1d(np.arange(n), uniq_tr)
                if len(te_idx) >= 5 and len(uniq_tr) >= 10:
                    break
            # Group-aware inner 80/20 split on UNIQUE patients (prevents duplicate-patient leakage!)
            u_perm = rng.permutation(len(uniq_tr))
            n_u_fit = max(1, int(round(0.80 * len(uniq_tr))))
            fit_patients = set(uniq_tr[u_perm[:n_u_fit]].tolist())
            val_patients = set(uniq_tr[u_perm[n_u_fit:]].tolist())
            fit_idx = np.array([idx for idx in boot_idx if idx in fit_patients], dtype=int)
            val_idx = np.array(sorted(val_patients), dtype=int)  # unique validation patients
            tr_pool = boot_idx
        else:
            raise ValueError(f"Unknown sampling mode: {sampling}")

        pruned_clf, best_alpha, _ = _prune_on_internal_val(
            X[fit_idx], y[fit_idx], X[val_idx], y[val_idx], val_metric=val_metric, seed=iter_seed
        )

        if refit_on_pool:
            eval_clf = DecisionTreeClassifier(
                criterion="entropy",
                min_samples_leaf=1,
                ccp_alpha=best_alpha,
                random_state=iter_seed,
            ).fit(X[tr_pool], y[tr_pool])
        else:
            eval_clf = pruned_clf

        pr = eval_clf.predict(X[te_idx])
        sc = eval_clf.predict_proba(X[te_idx])[:, 1]
        metrics_list.append(_safe_eval_metrics(y[te_idx], pr, sc))

        depths.append(int(eval_clf.get_depth()))
        n_leaves_list.append(int(eval_clf.get_n_leaves()))
        alphas_chosen.append(best_alpha)
        test_sizes.append(len(te_idx))

        lvls = _extract_tree_levels(eval_clf, feature_names, max_level=3)
        for lvl in (1, 2, 3):
            if lvls[lvl]:
                trees_reaching[lvl] += 1
                seen_in_tree = set()
                for feat, thr in lvls[lvl]:
                    level_node_counts[lvl][feat] += 1
                    level_thresholds[lvl][feat].append(thr)
                    if feat not in seen_in_tree:
                        level_tree_counts[lvl][feat] += 1
                        seen_in_tree.add(feat)

    mdf = pd.DataFrame(metrics_list)
    acc_vals = mdf["acc"].dropna().values
    bal_vals = mdf["bal"].dropna().values
    auc_vals = mdf["auc"].dropna().values / 100.0

    acc_mean, acc_sd = float(np.mean(acc_vals)), float(np.std(acc_vals, ddof=1))
    bal_mean, bal_sd = float(np.mean(bal_vals)), float(np.std(bal_vals, ddof=1))
    auc_mean, auc_sd = float(np.mean(auc_vals)), float(np.std(auc_vals, ddof=1))

    summary_row = {
        "Variant": variant_name,
        "Sampling": sampling,
        "Val_Metric": val_metric,
        "Refit_64": refit_on_pool,
        "Mean_Test_N": round(float(np.mean(test_sizes)), 1),
        "Single_Class_Tests": int(mdf["single_class"].sum()),
        "Acc_Mean_SD": f"{acc_mean:.1f} ± {acc_sd:.1f}",
        "Acc_196SD_Raw": f"[{acc_mean - 1.96*acc_sd:.1f}, {acc_mean + 1.96*acc_sd:.1f}]",
        "Acc_Emp95_Pct": f"[{np.percentile(acc_vals, 2.5):.1f}, {np.percentile(acc_vals, 97.5):.1f}]",
        "Acc_Median_IQR": f"{np.median(acc_vals):.1f} ({np.percentile(acc_vals, 25):.1f}–{np.percentile(acc_vals, 75):.1f})",
        "Bal_Mean_SD": f"{bal_mean:.1f} ± {bal_sd:.1f}",
        "Bal_Emp95_Pct": f"[{np.percentile(bal_vals, 2.5):.1f}, {np.percentile(bal_vals, 97.5):.1f}]",
        "Sens_Mean_SD": f"{mdf['sens'].mean():.1f} ± {mdf['sens'].std(ddof=1):.1f}",
        "Spec_Mean_SD": f"{mdf['spec'].mean():.1f} ± {mdf['spec'].std(ddof=1):.1f}",
        "AUC_Mean_SD": f"{auc_mean:.3f} ± {auc_sd:.3f}",
        "AUC_Emp95_Pct": f"[{np.percentile(auc_vals, 2.5):.3f}, {np.percentile(auc_vals, 97.5):.3f}]",
        "Depth0_Count": int(depths.count(0)),
        "Depth_Mean_Med": f"{np.mean(depths):.2f} / {np.median(depths):.1f}",
        "Leaves_Mean_Med": f"{np.mean(n_leaves_list):.2f} / {np.median(n_leaves_list):.1f}",
        "Trees_L1_L2_L3": f"{trees_reaching[1]} / {trees_reaching[2]} / {trees_reaching[3]}",
    }

    return {
        "summary": summary_row,
        "mdf": mdf,
        "depths": depths,
        "level_tree_counts": level_tree_counts,
        "level_node_counts": level_node_counts,
        "level_thresholds": level_thresholds,
        "trees_reaching": trees_reaching,
    }


def _save_level_histograms(mc_res: dict, out_dir, prefix: str, label_suffix: str, top_n: int = 15):
    """Save 3 separate histograms (Level 1, Level 2, Level 3) plus a combined 3-panel figure."""
    colors = {1: "#1d4ed8", 2: "#0f766e", 3: "#b45309"}
    titles = {
        1: "Level 1 (Root Node)",
        2: "Level 2 (Depth 1 Splits)",
        3: "Level 3 (Depth 2 Splits)",
    }

    # Export full stability + threshold CSV across all 3 levels
    rows = []
    for lvl in (1, 2, 3):
        n_reach = mc_res["trees_reaching"][lvl]
        for feat, cnt in mc_res["level_tree_counts"][lvl].most_common():
            thrs = mc_res["level_thresholds"][lvl][feat]
            rows.append(
                {
                    "Level": lvl,
                    "Feature": feat,
                    "Trees_Count_of_1000": cnt,
                    "Pct_of_All_1000": round(cnt / N_ITER_MC * 100.0, 2),
                    "Pct_of_Reaching_Trees": round(cnt / n_reach * 100.0, 2) if n_reach > 0 else 0.0,
                    "Total_Node_Occurrences": mc_res["level_node_counts"][lvl][feat],
                    "Trees_Reaching_Level": n_reach,
                    "Thresh_Median": round(float(np.median(thrs)), 2),
                    "Thresh_IQR": f"[{np.percentile(thrs, 25):.2f}, {np.percentile(thrs, 75):.2f}]",
                    "Thresh_Min_Max": f"[{np.min(thrs):.2f}, {np.max(thrs):.2f}]",
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / f"{prefix}_feature_stability_levels.csv", index=False, encoding="utf-8-sig")

    # Save 3 separate figures
    for lvl in (1, 2, 3):
        top_items = mc_res["level_tree_counts"][lvl].most_common(top_n)
        n_reach = mc_res["trees_reaching"][lvl]
        fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=200, constrained_layout=True)
        if top_items:
            feats = [f for f, _ in top_items][::-1]
            cnts = [c for _, c in top_items][::-1]
            bars = ax.barh(feats, cnts, color=colors[lvl], alpha=0.88)
            for bar, c in zip(bars, cnts):
                pct_all = c / N_ITER_MC * 100.0
                pct_reach = (c / n_reach * 100.0) if n_reach > 0 else 0.0
                ax.text(
                    c + max(cnts) * 0.015,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{c} ({pct_all:.1f}% all | {pct_reach:.1f}% non-empty)",
                    va="center",
                    fontsize=8.2,
                )
            ax.set_xlim(0, max(cnts) * 1.42)
        ax.set_xlabel("Number of pruned trees (out of 1,000)")
        ax.set_title(
            f"{titles[lvl]} — Top-{top_n} Features ({label_suffix})\n"
            f"Trees reaching Level {lvl}: {n_reach} / {N_ITER_MC} ({n_reach / N_ITER_MC * 100:.1f}%)",
            fontweight="bold",
            fontsize=10.5,
        )
        fig.savefig(out_dir / f"{prefix}_hist_level{lvl}.png", dpi=200)
        fig.savefig(out_dir / f"{prefix}_hist_level{lvl}.pdf")
        plt.close(fig)

    # Combined 1x3 figure for manuscript inclusion
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5), dpi=200, constrained_layout=True)
    for ax, lvl in zip(axes, (1, 2, 3)):
        top_items = mc_res["level_tree_counts"][lvl].most_common(12)
        n_reach = mc_res["trees_reaching"][lvl]
        if top_items:
            feats = [f for f, _ in top_items][::-1]
            cnts = [c for _, c in top_items][::-1]
            bars = ax.barh(feats, cnts, color=colors[lvl], alpha=0.88)
            for bar, c in zip(bars, cnts):
                ax.text(
                    c + max(cnts) * 0.02,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{c} ({c/N_ITER_MC*100:.1f}%)",
                    va="center",
                    fontsize=8.0,
                )
            ax.set_xlim(0, max(cnts) * 1.32)
        ax.set_xlabel("Trees (of 1,000)")
        ax.set_title(f"{titles[lvl]}\n(n={n_reach}/1000 trees)", fontweight="bold", fontsize=10.2)
    fig.suptitle(f"Feature Selection Stability Across 1,000 Pruned Trees — {label_suffix}", fontweight="bold", fontsize=12.2)
    fig.savefig(out_dir / f"{prefix}_hist_levels_combined.png", dpi=200)
    fig.savefig(out_dir / f"{prefix}_hist_levels_combined.pdf")
    plt.close(fig)


# =============================================================================
# PART B: Supplementary Statistical Audits for Steps 2, 3, and 4
# =============================================================================

def _run_step2_auc_tests(df: pd.DataFrame, out_dir) -> pd.DataFrame:
    """Paired DeLong + Bootstrap test comparing Block-4 5-fold CV AUC (Reference vs Standardized PTCI)."""
    y_reg = df["Target_3Q_Score"].values.astype(float)
    y_clf = df["Target_3Q"].values.astype(int)
    strat_cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(strat_cv.split(df, y_clf))

    base_cols = ["SBQ_Q1_Attempt", "Has_Comorb", "PTSD_B", "PTSD_C", "PTSD_D", "PTSD_E"]
    cols_ref = base_cols + ["PTCI_Self_Thesis", "PTCI_World_Thesis", "PTCI_Self_blame_Thesis"]
    cols_off = base_cols + ["PTCI_Self_Official", "PTCI_World_Official", "PTCI_Self_blame_Official"]

    oof_ref, oof_off = np.zeros(len(y_reg)), np.zeros(len(y_reg))
    X_ref, X_off = df[cols_ref].values.astype(float), df[cols_off].values.astype(float)
    for tr, te in splits:
        oof_ref[te] = LinearRegression().fit(X_ref[tr], y_reg[tr]).predict(X_ref[te])
        oof_off[te] = LinearRegression().fit(X_off[tr], y_reg[tr]).predict(X_off[te])

    dl = delong_roc_test(y_clf, oof_ref, oof_off)

    # Paired stratified bootstrap (B=2000)
    rng = np.random.default_rng(RANDOM_STATE)
    pos_idx, neg_idx = np.where(y_clf == 1)[0], np.where(y_clf == 0)[0]
    diffs = []
    for _ in range(N_BOOT_CI):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        diffs.append(roc_auc_score(y_clf[idx], oof_off[idx]) - roc_auc_score(y_clf[idx], oof_ref[idx]))
    diffs = np.array(diffs)
    p_boot = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))

    dl["Boot_CI95_Low"] = round(float(np.percentile(diffs, 2.5)), 4)
    dl["Boot_CI95_High"] = round(float(np.percentile(diffs, 97.5)), 4)
    dl["Boot_p_twosided"] = round(min(p_boot, 1.0), 4)
    out_df = pd.DataFrame([dl])
    out_df.to_csv(out_dir / "step2_ptci_auc_comparison_test.csv", index=False, encoding="utf-8-sig")
    return out_df


def _run_step3_step4_nested_full_metrics(df: pd.DataFrame, out_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute complete Nested 5x5 metrics (Acc, Bal_Acc, Sens, Spec, PPV, NPV, PR-AUC, ROC-AUC)
    + pooled outer-OOF bootstrap 95% CIs + outer-fold tree audit for Steps 3 and 4.
    """
    raw_plus_cats_80 = list(
        dict.fromkeys(
            ["Age", "Male", "Education_Ord", "Children", "Own_Home", "Insured", "Income_Ord", "Psych_Meds", "Psych_Hosp"]
            + ["Mar_Married", "Mar_Single", "Mar_Divorced", "Mar_Other"]
            + ["Job_Unemployed", "Job_Employee", "Job_Master", "Job_Worker_Other"]
            + ["Trauma_War", "Trauma_Interpersonal", "Trauma_DomViol", "Trauma_Sexual", "Trauma_DeathWit"]
            + ["Has_Comorb", "Comorb_Mood", "Comorb_Anxiety", "Comorb_Addiction", "Comorbidity_Count"]
            + PCL_20
            + PTCI_33
        )
    )
    raw_75 = (
        [
            "Male", "Age", "Education_Ord", "Unemployed", "Employed_Gov",
            "Married", "Single", "Divorced", "Children", "Own_Home",
            "Insured", "Income_Ord", "Psych_Meds", "Psych_Hosp",
            "War_Trauma", "Ev_SexualAssault", "Ev_DomesticViol", "Ev_DeathWitness",
        ]
        + PCL_20
        + PTCI_33
        + ["Has_Comorb", "Comorb_Mood", "Comorb_Anxiety", "Comorb_Addiction"]
    )

    y3 = df["Target_3Q"].values.astype(int)
    y4 = df["Target_4Q"].values.astype(int)
    cvs = get_cv_splitters()

    specs3 = [
        ("Paper DT 8 (4Q)", "4Q", PAPER_8, y4),
        ("Paper DT 9 (3Q)", "3Q", PAPER_9, y3),
        ("DT full 20 (4Q)", "4Q", DT_FULL_20, y4),
        ("55 item (3Q)", "3Q", ITEMS_55, y3),
        ("54 item (4Q)", "4Q", ITEMS_54, y4),
        ("Core-5 (4Q)", "4Q", CORE_5, y4),
        ("Full 65 (4Q)", "4Q", FULL_65, y4),
        ("Raw + Categories (4Q)", "4Q", raw_plus_cats_80, y4),
    ]

    nested_rows = []
    audit_rows = []

    # Step 3 models
    for name, tgt, cols, y in specs3:
        X = df[cols].values.astype(float)
        oof_p = np.zeros(len(y), dtype=int)
        oof_s = np.zeros(len(y), dtype=float)
        fold_metrics = []

        for f_num, (tr_o, te_o) in enumerate(cvs["outer"].split(X, y), start=1):
            bp_in = _tune_dt_infold(X[tr_o], y[tr_o], cvs["inner"])
            m = _make_dt(bp_in).fit(X[tr_o], y[tr_o])
            pr = m.predict(X[te_o])
            sc = m.predict_proba(X[te_o])[:, 1]
            oof_p[te_o], oof_s[te_o] = pr, sc
            fm = compute_fold_metrics(y[te_o], pr, sc)
            fold_metrics.append(fm)

            if name in ("54 item (4Q)", "Full 65 (4Q)", "Raw + Categories (4Q)", "Core-5 (4Q)"):
                t = m.tree_
                root_f = cols[int(t.feature[0])] if t.feature[0] >= 0 else "LEAF"
                root_thr = round(float(t.threshold[0]), 2) if t.feature[0] >= 0 else np.nan
                used = sorted({cols[int(f)] for f in t.feature if f >= 0})
                audit_rows.append(
                    {
                        "Model": name,
                        "Outer_Fold": f_num,
                        "Depth": int(m.get_depth()),
                        "Active_Count": len(used),
                        "Root_Feature": root_f,
                        "Root_Thresh": root_thr,
                        "Active_Features": ", ".join(used),
                        "Fold_Acc": round(fm["acc"], 1),
                        "Fold_Bal": round(fm["bal"], 1),
                        "Fold_AUC": round(fm["auc"] / 100.0, 3),
                    }
                )

        st = summarize_folds(fold_metrics)
        cis = _bootstrap_oof_ci(y, oof_p, oof_s)
        nested_rows.append(
            {
                "Stage": "Step 3",
                "Model": name,
                "Target": tgt,
                "Cols": len(cols),
                "Nested_Acc": f"{st['acc_mean']:.1f} ± {st['acc_std']:.1f}",
                "Nested_Bal": f"{st['bal_mean']:.1f} ± {st['bal_std']:.1f}",
                "Nested_Sens": f"{st['sens_mean']:.1f} ± {st['sens_std']:.1f}",
                "Nested_Spec": f"{st['spec_mean']:.1f} ± {st['spec_std']:.1f}",
                "Nested_PR_AUC": f"{st['pr_auc_mean']/100:.3f} ± {st['pr_auc_std']/100:.3f}",
                "Nested_ROC_AUC": f"{st['auc_mean']/100:.3f} ± {st['auc_std']/100:.3f}",
                "Pooled_OOF_Acc_CI95": f"{accuracy_score(y, oof_p)*100:.1f} {cis['Acc_CI95']}",
                "Pooled_OOF_Bal_CI95": f"{balanced_accuracy_score(y, oof_p)*100:.1f} {cis['Bal_CI95']}",
                "Pooled_OOF_AUC_CI95": f"{roc_auc_score(y, oof_s):.3f} {cis['AUC_CI95']}",
            }
        )

    # Step 4 MI models
    X75 = df[raw_75].values.astype(float)
    cache_dir = tempfile.mkdtemp(prefix="mi_nested_audit_")
    try:
        for name, k in FS_SPECS:
            oof_p = np.zeros(len(y4), dtype=int)
            oof_s = np.zeros(len(y4), dtype=float)
            fold_metrics = []
            for f_num, (tr_o, te_o) in enumerate(cvs["outer"].split(X75, y4), start=1):
                gs_in = GridSearchCV(
                    _make_fs_pipe(k, memory=cache_dir),
                    PARAM_GRID_FS,
                    cv=cvs["inner"],
                    scoring="balanced_accuracy",
                    n_jobs=1,
                ).fit(X75[tr_o], y4[tr_o])
                est = gs_in.best_estimator_
                pr = est.predict(X75[te_o])
                sc = est.predict_proba(X75[te_o])[:, 1]
                oof_p[te_o], oof_s[te_o] = pr, sc
                fold_metrics.append(compute_fold_metrics(y4[te_o], pr, sc))

            st = summarize_folds(fold_metrics)
            cis = _bootstrap_oof_ci(y4, oof_p, oof_s)
            nested_rows.append(
                {
                    "Stage": "Step 4",
                    "Model": name,
                    "Target": "4Q",
                    "Cols": k,
                    "Nested_Acc": f"{st['acc_mean']:.1f} ± {st['acc_std']:.1f}",
                    "Nested_Bal": f"{st['bal_mean']:.1f} ± {st['bal_std']:.1f}",
                    "Nested_Sens": f"{st['sens_mean']:.1f} ± {st['sens_std']:.1f}",
                    "Nested_Spec": f"{st['spec_mean']:.1f} ± {st['spec_std']:.1f}",
                    "Nested_PR_AUC": f"{st['pr_auc_mean']/100:.3f} ± {st['pr_auc_std']/100:.3f}",
                    "Nested_ROC_AUC": f"{st['auc_mean']/100:.3f} ± {st['auc_std']/100:.3f}",
                    "Pooled_OOF_Acc_CI95": f"{accuracy_score(y4, oof_p)*100:.1f} {cis['Acc_CI95']}",
                    "Pooled_OOF_Bal_CI95": f"{balanced_accuracy_score(y4, oof_p)*100:.1f} {cis['Bal_CI95']}",
                    "Pooled_OOF_AUC_CI95": f"{roc_auc_score(y4, oof_s):.3f} {cis['AUC_CI95']}",
                }
            )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    nested_df = pd.DataFrame(nested_rows)
    audit_df = pd.DataFrame(audit_rows)
    nested_df.to_csv(out_dir / "steps3_4_nested_full_metrics_and_ci.csv", index=False, encoding="utf-8-sig")
    audit_df.to_csv(out_dir / "step3_outer_fold_tree_audit.csv", index=False, encoding="utf-8-sig")
    return nested_df, audit_df


def _run_core5_ratio_sensitivity(df: pd.DataFrame, out_dir) -> pd.DataFrame:
    """Sensitivity analysis for Self_to_World_Ratio in Core-5 (ratio vs regularized log-ratio vs diff)."""
    df_sens = df.copy()
    df_sens["Self_to_World_LogRatio"] = np.log((df["PTCI_Self_Norm"] + 0.05) / (df["PTCI_World_Norm"] + 0.05))
    df_sens["Self_minus_World_Diff"] = df["PTCI_Self_Norm"] - df["PTCI_World_Norm"]

    base4 = [c for c in CORE_5 if c != "Self_to_World_Ratio"]
    variants = [
        ("Core-5 (Original Ratio, eps=1e-4)", base4 + ["Self_to_World_Ratio"]),
        ("Core-5 (Reg. Log-Ratio, eps=0.05)", base4 + ["Self_to_World_LogRatio"]),
        ("Core-5 (Normalized Diff: Self - World)", base4 + ["Self_minus_World_Diff"]),
    ]

    y4 = df_sens["Target_4Q"].values.astype(int)
    cvs = get_cv_splitters()
    rows = []
    for label, cols in variants:
        X = df_sens[cols].values.astype(float)
        rep_folds = []
        for tr, te in cvs["rep"].split(X, y4):
            bp = _tune_dt_infold(X[tr], y4[tr], cvs["inner"])
            m = _make_dt(bp).fit(X[tr], y4[tr])
            rep_folds.append(compute_fold_metrics(y4[te], m.predict(X[te]), m.predict_proba(X[te])[:, 1]))
        rs = summarize_folds(rep_folds)

        nest_folds = []
        for tr_o, te_o in cvs["outer"].split(X, y4):
            bp = _tune_dt_infold(X[tr_o], y4[tr_o], cvs["inner"])
            m = _make_dt(bp).fit(X[tr_o], y4[tr_o])
            nest_folds.append(compute_fold_metrics(y4[te_o], m.predict(X[te_o]), m.predict_proba(X[te_o])[:, 1]))
        ns = summarize_folds(nest_folds)

        rows.append(
            {
                "Core5_Variant": label,
                "Rep5x20_Acc": f"{rs['acc_mean']:.1f} ± {rs['acc_std']:.1f}",
                "Rep5x20_Bal": f"{rs['bal_mean']:.1f} ± {rs['bal_std']:.1f}",
                "Rep5x20_AUC": f"{rs['auc_mean']/100:.3f} ± {rs['auc_std']/100:.3f}",
                "Nested5x5_Acc": f"{ns['acc_mean']:.1f} ± {ns['acc_std']:.1f}",
                "Nested5x5_Bal": f"{ns['bal_mean']:.1f} ± {ns['bal_std']:.1f}",
                "Nested5x5_AUC": f"{ns['auc_mean']/100:.3f} ± {ns['auc_std']/100:.3f}",
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_dir / "core5_ratio_sensitivity.csv", index=False, encoding="utf-8-sig")
    return out_df


# =============================================================================
# Main Entry Point
# =============================================================================

def run_step5_mc_audit(df: pd.DataFrame) -> dict:
    """Execute Part A (1,000-iteration MC pruning audit) and Part B (Steps 2-4 statistical checks)."""
    t0 = time.time()
    out_dir = OUT_ROOT / "step5_mc_pruning_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    X65 = df[FULL_65].values.astype(float)
    y4 = df["Target_4Q"].values.astype(int)

    mc_specs = [
        ("Primary: Unstrat randperm 80/20 (Val=Acc, Direct 51-fit)", "unstrat_80_20", "accuracy", False),
        ("Sensitivity 1: Unstrat randperm 80/20 (Val=Acc, Refit-64)", "unstrat_80_20", "accuracy", True),
        ("Sensitivity 2: Unstrat randperm 80/20 (Val=BalAcc, Direct)", "unstrat_80_20", "balanced_accuracy", False),
        ("Sensitivity 3: Stratified 80/20 (Val=Acc, Direct)", "strat_80_20", "accuracy", False),
        ("Sensitivity 4: Stratified 80/20 (Val=BalAcc, Direct)", "strat_80_20", "balanced_accuracy", False),
        ("Bootstrap m=80 OOB (Group-aware inner, Val=Acc, Direct)", "bootstrap_80", "accuracy", False),
        ("Bootstrap m=64 OOB (Group-aware inner, Val=Acc, Direct)", "bootstrap_64", "accuracy", False),
    ]

    mc_summary_rows = []
    mc_results = {}
    print(f"\n=== Step 5A: Running {N_ITER_MC}-Iteration Monte Carlo CCP-Pruning Audit on FULL_65 (Target_4Q) ===")
    for label, samp, vmet, refit in mc_specs:
        t_v = time.time()
        res = _run_mc_variant(X65, y4, FULL_65, label, samp, vmet, refit, n_iter=N_ITER_MC, seed=RANDOM_STATE)
        mc_results[label] = res
        mc_summary_rows.append(res["summary"])
        print(f"  [done in {time.time() - t_v:.1f}s] {label} -> Acc={res['summary']['Acc_Mean_SD']}, Bal={res['summary']['Bal_Mean_SD']}, Depth0={res['summary']['Depth0_Count']}")

    mc_summary_df = pd.DataFrame(mc_summary_rows)
    mc_summary_df.to_csv(out_dir / "mc_1000_pruning_summary.csv", index=False, encoding="utf-8-sig")

    # Save 3-level histograms + full level stability tables for Primary, Stratified BalAcc, and Bootstrap m=80
    primary_key = mc_specs[0][0]
    strat_bal_key = mc_specs[4][0]
    boot80_key = mc_specs[5][0]

    _save_level_histograms(mc_results[primary_key], out_dir, prefix="mc_primary_unstrat_acc", label_suffix="Primary Unstratified 80/20 (Val=Acc)")
    _save_level_histograms(mc_results[strat_bal_key], out_dir, prefix="mc_strat_balacc", label_suffix="Stratified 80/20 (Val=BalAcc)")
    _save_level_histograms(mc_results[boot80_key], out_dir, prefix="mc_bootstrap80_oob", label_suffix="Bootstrap m=80 OOB (Group-Aware)")

    # Focused comparison table of previously highlighted items across Primary, Strat+BalAcc, and Bootstrap
    key_rows = []
    for feat in KEY_ITEMS_TO_TRACK:
        row = {"Feature": feat}
        for short_name, key in [("Primary", primary_key), ("StratBal", strat_bal_key), ("Boot80", boot80_key)]:
            r = mc_results[key]
            for lvl in (1, 2, 3):
                row[f"{short_name}_L{lvl}"] = r["level_tree_counts"][lvl].get(feat, 0)
        key_rows.append(row)
    key_df = pd.DataFrame(key_rows)
    key_df.to_csv(out_dir / "mc_key_items_cross_check.csv", index=False, encoding="utf-8-sig")

    # Plot empirical test-accuracy distribution (Primary vs Stratified BalAcc vs Bootstrap m=80)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), dpi=200, constrained_layout=True)
    for ax, (title, key, col) in zip(
        axes,
        [
            ("Primary: Unstrat 80/20 (Val=Acc)", primary_key, "#1d4ed8"),
            ("Stratified 80/20 (Val=BalAcc)", strat_bal_key, "#0f766e"),
            ("Bootstrap m=80 OOB (Val=Acc)", boot80_key, "#7c3aed"),
        ],
    ):
        vals = mc_results[key]["mdf"]["acc"].dropna().values
        m_v, s_v = np.mean(vals), np.std(vals, ddof=1)
        p25, p975 = np.percentile(vals, [2.5, 97.5])
        ax.hist(vals, bins=16, color=col, alpha=0.78, edgecolor="white")
        ax.axvline(m_v, color="#0f172a", lw=2.0, label=f"Mean = {m_v:.1f}% (SD={s_v:.1f}%)")
        ax.axvline(p25, color="#dc2626", ls="--", lw=1.4, label=f"Emp. 95% = [{p25:.1f}%, {p975:.1f}%]")
        ax.axvline(p975, color="#dc2626", ls="--", lw=1.4)
        ax.axvline(68.75, color="#64748b", ls=":", lw=1.4, label="Majority class (68.8%)")
        ax.set(xlabel="Held-out Test Accuracy (%)", ylabel="Iterations (of 1,000)", title=title)
        ax.legend(fontsize=7.8, loc="upper left")
    fig.suptitle("Empirical Held-Out Accuracy Distributions Across 1,000 Pruned Trees (FULL_65, Target_4Q)", fontweight="bold")
    fig.savefig(out_dir / "mc_accuracy_distributions.png", dpi=200)
    fig.savefig(out_dir / "mc_accuracy_distributions.pdf")
    plt.close(fig)

    # Part B: Supplementary Statistical Checks for Steps 2, 3, and 4
    print("\n=== Step 5B: Running Supplementary Statistical Checks (Steps 2, 3, 4) ===")
    s2_test = _run_step2_auc_tests(df, out_dir)
    print("\n--- Step 2 PTCI Dual-Branch AUC Test (DeLong + Bootstrap) ---")
    print(s2_test.to_string(index=False))

    nested_df, audit_df = _run_step3_step4_nested_full_metrics(df, out_dir)
    print("\n--- Steps 3 & 4 Complete Nested 5x5 Metrics + Bootstrap 95% CIs ---")
    print(nested_df[["Model", "Nested_Acc", "Nested_Bal", "Nested_ROC_AUC", "Pooled_OOF_AUC_CI95"]].to_string(index=False))

    core5_sens = _run_core5_ratio_sensitivity(df, out_dir)
    print("\n--- Core-5 Self/World Ratio Sensitivity ---")
    print(core5_sens.to_string(index=False))

    print("\n=== Step 5A Summary (1,000-Iteration MC Pruning Audit) ===")
    print(mc_summary_df[["Variant", "Acc_Mean_SD", "Acc_Emp95_Pct", "Bal_Mean_SD", "AUC_Mean_SD", "Depth0_Count", "Trees_L1_L2_L3"]].to_string(index=False))
    print("\n=== Key Previously Highlighted Items Across 1,000 Pruned Trees ===")
    print(key_df.to_string(index=False))
    print(f"\nAll Step 5 outputs saved to: {out_dir} (total time: {time.time() - t0:.1f}s)")

    return {
        "mc_summary": mc_summary_df,
        "key_items": key_df,
        "step2_auc_test": s2_test,
        "nested_full": nested_df,
        "step3_audit": audit_df,
        "core5_sensitivity": core5_sens,
    }


if __name__ == "__main__":
    from .step1_prepare_data import prepare_dataset
    run_step5_mc_audit(prepare_dataset(save=True))
