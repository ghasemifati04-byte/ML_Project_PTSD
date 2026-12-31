"""Step 2: Dual-branch replication of the reference BMC Psychology (2026) article.

Runs block-by-block hierarchical OLS, correlations, and 4-algorithm block comparison
under BOTH:
  Branch 1 ('article_ptci'): erroneous PTCI scoring used in the published paper/thesis
  Branch 2 ('official_ptci'): corrected 33-item PTCI scoring
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, r2_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .config import (
    ARTICLE_TABLE3,
    CLASS_LABELS,
    N_FOLDS,
    OUT_ROOT,
    RANDOM_STATE,
)
from .tree_viz import collapsed_tree_to_text, plot_collapsed_tree

REG_DEPTH_LADDER = {1: 1, 2: 2, 3: 3, 4: 4}
REG_TREE_FIXED = {"min_samples_split": 10, "min_samples_leaf": 5, "ccp_alpha": 0.0}
LR_GRID = {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]}


def _get_blocks(ptci_suffix: str) -> dict[int, list[str]]:
    return {
        1: ["SBQ_Q1_Attempt"],
        2: ["Has_Comorb"],
        3: ["PTSD_B", "PTSD_C", "PTSD_D", "PTSD_E"],
        4: [f"PTCI_Self_{ptci_suffix}", f"PTCI_World_{ptci_suffix}", f"PTCI_Self_blame_{ptci_suffix}"],
    }


def _cumulative_features(blocks: dict[int, list[str]], block_no: int) -> list[str]:
    feats = []
    for b in range(1, block_no + 1):
        feats.extend(blocks[b])
    return feats


def _fit_hierarchical_ols(df: pd.DataFrame, blocks: dict[int, list[str]], branch_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = df["Target_3Q_Score"].astype(float)
    summary_rows = []
    coef_rows = []
    prev_r2 = 0.0
    prev_p = 0

    for b in range(1, 5):
        cols = _cumulative_features(blocks, b)
        X = sm.add_constant(df[cols].astype(float))
        model = sm.OLS(y, X).fit()
        r2 = float(model.rsquared)
        delta_r2 = r2 - prev_r2
        n = len(y)
        p_cur = len(cols)
        df_add = p_cur - prev_p
        df_resid = n - p_cur - 1
        delta_f = ((delta_r2 / df_add) / ((1.0 - r2) / df_resid)) if (1.0 - r2) > 0 else np.nan

        summary_rows.append(
            {
                "Branch": branch_name,
                "Block": b,
                "OLS_R2_insample": round(r2, 4),
                "OLS_Delta_R2": round(delta_r2, 4),
                "OLS_F": round(float(model.fvalue), 2),
                "OLS_Delta_F": round(float(delta_f), 2),
                "OLS_p": float(model.f_pvalue),
            }
        )

        # Standardized betas
        y_std = (y - y.mean()) / y.std(ddof=0)
        X_std = (df[cols].astype(float) - df[cols].mean()) / df[cols].std(ddof=0)
        beta_model = sm.OLS(y_std, X_std).fit()

        X_vif = X.values
        for idx, col in enumerate(cols, start=1):
            vif = float(variance_inflation_factor(X_vif, idx))
            coef_rows.append(
                {
                    "Branch": branch_name,
                    "Block": b,
                    "Predictor": col,
                    "B": round(float(model.params[col]), 4),
                    "SE": round(float(model.bse[col]), 4),
                    "Beta": round(float(beta_model.params[col]), 4),
                    "p": float(model.pvalues[col]),
                    "Tolerance": round(1.0 / vif, 4),
                    "VIF": round(vif, 4),
                }
            )
        prev_r2 = r2
        prev_p = p_cur

    return pd.DataFrame(summary_rows), pd.DataFrame(coef_rows)


def _run_block_algorithms(df: pd.DataFrame, blocks: dict[int, list[str]], branch_name: str, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    y_reg = df["Target_3Q_Score"].values.astype(float)
    y_clf = df["Target_3Q"].values.astype(int)
    strat_cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(strat_cv.split(df, y_clf))

    rows = []
    oof_clf_preds = {}
    tree_texts = []

    for b in range(1, 5):
        cols = _cumulative_features(blocks, b)
        X = df[cols].values.astype(float)

        # 1) OLS out-of-fold
        ols_oof = np.zeros(len(y_reg))
        # 2) Decision Tree Regressor (fixed depth ladder)
        reg_oof = np.zeros(len(y_reg))
        # 3) Logistic Regression (5-fold nested GS)
        lr_oof_prob = np.zeros(len(y_clf))
        # 4) Decision Tree Classifier (fixed depth ladder, class_weight tuned)
        clf_oof_prob = np.zeros(len(y_clf))
        clf_oof_pred = np.zeros(len(y_clf), dtype=int)

        dt_reg_base = DecisionTreeRegressor(max_depth=REG_DEPTH_LADDER[b], random_state=RANDOM_STATE, **REG_TREE_FIXED)
        lr_pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))])
        dt_clf_grid = {
            "model__max_depth": [REG_DEPTH_LADDER[b]],
            "model__min_samples_split": [10],
            "model__min_samples_leaf": [5],
            "model__class_weight": [None, "balanced"],
        }
        dt_clf_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))])

        for tr, te in splits:
            ols_m = LinearRegression().fit(X[tr], y_reg[tr])
            ols_oof[te] = ols_m.predict(X[te])

            reg_m = clone(dt_reg_base).fit(X[tr], y_reg[tr])
            reg_oof[te] = reg_m.predict(X[te])

            inner_cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=1)
            lr_gs = GridSearchCV(lr_pipe, LR_GRID, cv=inner_cv, scoring="roc_auc", n_jobs=1).fit(X[tr], y_clf[tr])
            lr_oof_prob[te] = lr_gs.best_estimator_.predict_proba(X[te])[:, 1]

            dt_gs = GridSearchCV(dt_clf_pipe, dt_clf_grid, cv=inner_cv, scoring="roc_auc", n_jobs=1).fit(X[tr], y_clf[tr])
            clf_oof_prob[te] = dt_gs.best_estimator_.predict_proba(X[te])[:, 1]
            clf_oof_pred[te] = dt_gs.best_estimator_.predict(X[te])

        rows.append(
            {
                "Branch": branch_name,
                "Block": b,
                "N_Features": len(cols),
                "OLS_R2_CV": round(float(r2_score(y_reg, ols_oof)), 4),
                "TreeReg_R2_CV": round(float(r2_score(y_reg, reg_oof)), 4),
                "AUC_OLS_CV": round(float(roc_auc_score(y_clf, ols_oof)), 4),
                "AUC_TreeReg_CV": round(float(roc_auc_score(y_clf, reg_oof)), 4),
                "AUC_LogReg_CV": round(float(roc_auc_score(y_clf, lr_oof_prob)), 4),
                "AUC_TreeClf_CV": round(float(roc_auc_score(y_clf, clf_oof_prob)), 4),
            }
        )
        oof_clf_preds[b] = (clf_oof_pred, clf_oof_prob)

        # Fit final classifier tree on full data for collapsed visualization
        dt_full_gs = GridSearchCV(dt_clf_pipe, dt_clf_grid, cv=strat_cv, scoring="roc_auc", n_jobs=1).fit(X, y_clf)
        final_clf = dt_full_gs.best_estimator_.named_steps["model"]
        t_dict, n_pruned = plot_collapsed_tree(
            final_clf,
            cols,
            X,
            y_clf,
            title=f"{branch_name} — Classifier Tree Block {b} (depth={REG_DEPTH_LADDER[b]}, merged={{merged}})",
            save_base=out_dir / "trees" / f"tree_clf_{branch_name}_block{b}",
            class_names=CLASS_LABELS,
        )
        tree_texts.append(f"=== {branch_name} Block {b} (merged={n_pruned}) ===\n" + collapsed_tree_to_text(t_dict))

    # Save percentage confusion matrices for all 4 blocks of this branch
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), dpi=180, constrained_layout=True)
    for idx, b in enumerate(range(1, 5)):
        pred_b, prob_b = oof_clf_preds[b]
        cm_pct = confusion_matrix(y_clf, pred_b, labels=[0, 1], normalize="true") * 100.0
        ConfusionMatrixDisplay(cm_pct, display_labels=CLASS_LABELS).plot(
            ax=axes[idx], cmap="Blues", colorbar=False, values_format=".1f"
        )
        for txt in axes[idx].texts:
            txt.set_text(txt.get_text() + "%")
        auc_b = roc_auc_score(y_clf, prob_b)
        axes[idx].set_title(f"Block {b}\nAUC={auc_b:.3f}", fontweight="bold")
    fig.suptitle(f"Block-wise Classifier Confusion Matrices (%) — {branch_name}", fontweight="bold")
    fig.savefig(out_dir / f"cm_pct_blocks_{branch_name}.png", dpi=180)
    fig.savefig(out_dir / f"cm_pct_blocks_{branch_name}.pdf")
    plt.close(fig)

    (out_dir / f"collapsed_trees_{branch_name}.txt").write_text("\n".join(tree_texts), encoding="utf-8")
    return pd.DataFrame(rows), oof_clf_preds


def run_step2(df: pd.DataFrame) -> dict:
    """Execute dual-branch replication and comparison."""
    out_dir = OUT_ROOT / "step2_replication"
    out_dir.mkdir(parents=True, exist_ok=True)

    blocks_art = _get_blocks("Thesis")
    blocks_off = _get_blocks("Official")

    ols_art, coef_art = _fit_hierarchical_ols(df, blocks_art, "article_ptci")
    ols_off, coef_off = _fit_hierarchical_ols(df, blocks_off, "official_ptci")

    # Side-by-side hierarchical R2 comparison
    ols_cmp = (
        ARTICLE_TABLE3[["Block", "Article_R2", "Article_Delta_R2", "Article_F"]]
        .merge(
            ols_art.rename(columns={"OLS_R2_insample": "Rep_ArticlePTCI_R2", "OLS_Delta_R2": "Rep_ArticlePTCI_DeltaR2", "OLS_F": "Rep_ArticlePTCI_F"})[
                ["Block", "Rep_ArticlePTCI_R2", "Rep_ArticlePTCI_DeltaR2", "Rep_ArticlePTCI_F"]
            ],
            on="Block",
        )
        .merge(
            ols_off.rename(columns={"OLS_R2_insample": "Corrected_OfficialPTCI_R2", "OLS_Delta_R2": "Corrected_OfficialPTCI_DeltaR2", "OLS_F": "Corrected_OfficialPTCI_F"})[
                ["Block", "Corrected_OfficialPTCI_R2", "Corrected_OfficialPTCI_DeltaR2", "Corrected_OfficialPTCI_F"]
            ],
            on="Block",
        )
    )
    ols_cmp.to_csv(out_dir / "hierarchical_regression_r2_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat([coef_art, coef_off], ignore_index=True).to_csv(
        out_dir / "hierarchical_regression_coefficients.csv", index=False, encoding="utf-8-sig"
    )

    # Correlations with Target_3Q_Score for both branches
    corr_vars = [
        "SBQ_Q1_Attempt",
        "Has_Comorb",
        "PTSD_B",
        "PTSD_C",
        "PTSD_D",
        "PTSD_E",
        "PTCI_Self_Thesis",
        "PTCI_World_Thesis",
        "PTCI_Self_blame_Thesis",
        "PTCI_Self_Official",
        "PTCI_World_Official",
        "PTCI_Self_blame_Official",
    ]
    corr_rows = []
    for v in corr_vars:
        r_val = float(df[v].corr(df["Target_3Q_Score"]))
        corr_rows.append({"Variable": v, "r_with_3Q_Score": round(r_val, 4)})
    pd.DataFrame(corr_rows).to_csv(out_dir / "correlations_dual_branch.csv", index=False, encoding="utf-8-sig")

    # 4-algorithm block comparison under both branches
    alg_art, _ = _run_block_algorithms(df, blocks_art, "article_ptci", out_dir)
    alg_off, _ = _run_block_algorithms(df, blocks_off, "official_ptci", out_dir)
    alg_all = pd.concat([alg_art, alg_off], ignore_index=True)
    alg_all.to_csv(out_dir / "block_algorithms_comparison.csv", index=False, encoding="utf-8-sig")

    # Comparison figure: Article vs Replication (Article PTCI) vs Corrected (Official PTCI)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180, constrained_layout=True)
    x = np.arange(1, 5)
    w = 0.26
    axes[0].bar(x - w, ols_cmp["Article_R2"], w, label="Published Paper (Table 3)", color="#64748b")
    axes[0].bar(x, ols_cmp["Rep_ArticlePTCI_R2"], w, label="Replication (Reference PTCI)", color="#0f766e")
    axes[0].bar(x + w, ols_cmp["Corrected_OfficialPTCI_R2"], w, label="Standardized (Official PTCI)", color="#2563eb")
    axes[0].set_xticks(x, [f"Block {b}" for b in x])
    axes[0].set_ylim(0, 0.72)
    axes[0].set_ylabel("In-sample R²")
    axes[0].set_title("Hierarchical OLS R²: Reference vs Standardized PTCI", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    for b_idx, row in ols_cmp.iterrows():
        bx = x[b_idx]
        axes[0].text(bx - w, row["Article_R2"] + 0.012, f"{row['Article_R2']:.2f}", ha="center", fontsize=8)
        axes[0].text(bx, row["Rep_ArticlePTCI_R2"] + 0.012, f"{row['Rep_ArticlePTCI_R2']:.3f}", ha="center", fontsize=8)
        axes[0].text(bx + w, row["Corrected_OfficialPTCI_R2"] + 0.012, f"{row['Corrected_OfficialPTCI_R2']:.3f}", ha="center", fontsize=8)

    # Right panel: 5-fold CV AUC for Decision Tree Classifier across blocks
    axes[1].plot(x, alg_art["AUC_TreeClf_CV"], marker="o", lw=2.2, color="#d97706", label="DT Classifier (Article PTCI)")
    axes[1].plot(x, alg_off["AUC_TreeClf_CV"], marker="s", lw=2.2, color="#2563eb", label="DT Classifier (Official PTCI)")
    axes[1].plot(x, alg_art["AUC_OLS_CV"], marker="^", ls="--", lw=1.8, color="#64748b", label="OLS (Article PTCI)")
    axes[1].plot(x, alg_off["AUC_OLS_CV"], marker="d", ls="--", lw=1.8, color="#059669", label="OLS (Official PTCI)")
    axes[1].set_xticks(x, [f"Block {b}" for b in x])
    axes[1].set_ylim(0.55, 0.90)
    axes[1].set_ylabel("5-Fold CV ROC-AUC")
    axes[1].set_title("Block-wise 5-Fold CV AUC: Both PTCI Branches", fontweight="bold")
    axes[1].legend(fontsize=8.5)

    fig.savefig(out_dir / "dual_branch_replication_comparison.png", dpi=180)
    fig.savefig(out_dir / "dual_branch_replication_comparison.pdf")
    fig.savefig(out_dir / "dual_branch_replication_comparison.svg")
    plt.close(fig)

    print("\n=== Step 2: Dual-Branch Hierarchical OLS Comparison ===")
    print(ols_cmp.to_string(index=False))
    return {"ols_cmp": ols_cmp, "alg_all": alg_all}


if __name__ == "__main__":
    from .step1_prepare_data import prepare_dataset
    run_step2(prepare_dataset(save=True))
