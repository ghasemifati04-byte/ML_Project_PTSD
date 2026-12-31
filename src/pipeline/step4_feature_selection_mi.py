"""Step 4: Mutual-Information Feature Selection series (FS Top-3 / Top-5 / Top-7 / Top-10 on 4Q)."""

from functools import partial
import json
import tempfile
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CLASS_LABELS,
    OUT_ROOT,
    PCL_20,
    PTCI_33,
    RANDOM_STATE,
    compute_fold_metrics,
    get_cv_splitters,
    safe_slug,
    summarize_folds,
)
from .tree_viz import collapsed_tree_to_text, plot_collapsed_tree

FS_SPECS = [
    ("FS Top-3 (4Q)", 3),
    ("FS Top-5 (4Q)", 5),
    ("FS Top-7 (4Q)", 7),
    ("FS Top-10 (4Q)", 10),
]

PARAM_GRID_FS = {
    "dt__criterion": ["gini", "entropy"],
    "dt__max_depth": [2, 3, 4, 5],
    "dt__min_samples_leaf": [0.05, 0.08, 0.10, 0.15, 0.20],
    "dt__class_weight": [None, "balanced"],
}


def _make_fs_pipe(k: int, params: dict | None = None, memory=None) -> Pipeline:
    pipe = Pipeline(
        [
            ("select", SelectKBest(partial(mutual_info_classif, random_state=RANDOM_STATE), k=k)),
            ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ],
        memory=memory,
    )
    if params:
        pipe.set_params(**params)
    return pipe


def run_step4(df: pd.DataFrame) -> dict:
    """Run leak-free in-fold SelectKBest MI feature selection for k=3, 5, 7, 10 on Target_4Q."""
    out_dir = OUT_ROOT / "step4_feature_selection"
    ind_dir = out_dir / "individual"
    out_dir.mkdir(parents=True, exist_ok=True)
    ind_dir.mkdir(parents=True, exist_ok=True)

    # Raw 75 feature pool (14 demo + 4 trauma + 20 PCL + 33 PTCI + 4 comorbidity)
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
    assert len(raw_75) == 75, f"Expected 75 raw features, got {len(raw_75)}"

    X = df[raw_75].values.astype(float)
    y4 = df["Target_4Q"].values.astype(int)
    cvs = get_cv_splitters()

    summary_rows = []
    fs_cms = {}
    fs_selected = {}
    trees_json = []
    tree_texts = []

    cache_dir = tempfile.mkdtemp(prefix="mi_cache_")
    try:
        for name, k in FS_SPECS:
            # Full-data tuning ONLY for descriptive full-sample tree display (NOT for CV metrics)
            gs_full = GridSearchCV(
                _make_fs_pipe(k, memory=cache_dir), PARAM_GRID_FS,
                cv=cvs["gs"], scoring="balanced_accuracy", n_jobs=1
            ).fit(X, y4)
            bp_full = gs_full.best_params_

            # Repeated 5-Fold (5x20) — leak-free: SelectKBest + DT tuning both inside fold
            folds = []
            for tr, te in cvs["rep"].split(X, y4):
                gs_in = GridSearchCV(
                    _make_fs_pipe(k, memory=cache_dir), PARAM_GRID_FS,
                    cv=cvs["inner"], scoring="balanced_accuracy", n_jobs=1
                ).fit(X[tr], y4[tr])
                m = gs_in.best_estimator_
                folds.append(compute_fold_metrics(y4[te], m.predict(X[te]), m.predict_proba(X[te])[:, 1]))
            rep_stats = summarize_folds(folds)

            # Single 5-Fold OOF — leak-free
            oof_p = np.zeros(len(y4), dtype=int)
            oof_s = np.zeros(len(y4), dtype=float)
            for tr, te in cvs["oof"].split(X, y4):
                gs_in = GridSearchCV(
                    _make_fs_pipe(k, memory=cache_dir), PARAM_GRID_FS,
                    cv=cvs["inner"], scoring="balanced_accuracy", n_jobs=1
                ).fit(X[tr], y4[tr])
                m = gs_in.best_estimator_
                oof_p[te] = m.predict(X[te])
                oof_s[te] = m.predict_proba(X[te])[:, 1]
            oof_cm_pct = confusion_matrix(y4, oof_p, labels=[0, 1], normalize="true") * 100.0
            fs_cms[name] = (oof_cm_pct, accuracy_score(y4, oof_p) * 100.0, roc_auc_score(y4, oof_s))



            # Nested 5x5 CV (strictly leak-free per inner fold with caching)
            nest_accs = []
            for tr_o, te_o in cvs["outer"].split(X, y4):
                gs_in = GridSearchCV(
                    _make_fs_pipe(k, memory=cache_dir), PARAM_GRID_FS, cv=cvs["inner"], scoring="balanced_accuracy", n_jobs=1
                ).fit(X[tr_o], y4[tr_o])
                pr = gs_in.best_estimator_.predict(X[te_o])
                nest_accs.append(accuracy_score(y4[te_o], pr) * 100.0)
            nest_m, nest_s = float(np.mean(nest_accs)), float(np.std(nest_accs))

            # LOOCV reference


            # Final fit on full data for reporting selected items & collapsed tree display
            full_pipe = _make_fs_pipe(k, bp_full).fit(X, y4)
            mask = full_pipe.named_steps["select"].get_support()
            sel_cols = [c for c, flag in zip(raw_75, mask) if flag]
            fs_selected[name] = sel_cols
            dt_clf = full_pipe.named_steps["dt"]
            X_sel = full_pipe.named_steps["select"].transform(X)

            slug = safe_slug(name)
            t_dict, n_pruned = plot_collapsed_tree(
                dt_clf,
                sel_cols,
                X_sel,
                y4,
                title=f"{name} | 5F={rep_stats['acc_mean']:.1f}% | Nested={nest_m:.1f}% | merged={{merged}}",
                save_base=ind_dir / f"tree_{slug}",
                class_names=CLASS_LABELS,
            )
            trees_json.append({"model": name, "selected_features": sel_cols, "n_pruned_same_class": n_pruned, "tree": t_dict})
            tree_texts.append(f"=== {name} ({sel_cols}, merged={n_pruned}) ===\n" + collapsed_tree_to_text(t_dict))

            summary_rows.append(
                {
                    "Model": name,
                    "k": k,
                    "Acc_5F": f"{rep_stats['acc_mean']:.1f} ± {rep_stats['acc_std']:.1f}",
                    "Bal_5F": f"{rep_stats['bal_mean']:.1f} ± {rep_stats['bal_std']:.1f}",
                    "Sens_5F": f"{rep_stats['sens_mean']:.1f} ± {rep_stats['sens_std']:.1f}",
                    "Spec_5F": f"{rep_stats['spec_mean']:.1f} ± {rep_stats['spec_std']:.1f}",
                    "PPV_5F": f"{rep_stats['ppv_mean']:.1f} ± {rep_stats['ppv_std']:.1f}",
                    "NPV_5F": f"{rep_stats['npv_mean']:.1f} ± {rep_stats['npv_std']:.1f}",
                    "PR_AUC_5F": f"{rep_stats['pr_auc_mean']/100:.3f} ± {rep_stats['pr_auc_std']/100:.3f}",
                    "AUC_5F": f"{rep_stats['auc_mean']/100:.3f} ± {rep_stats['auc_std']/100:.3f}",
                    "Nested_5F": f"{nest_m:.1f} ± {nest_s:.1f}",
                    "acc_m": rep_stats["acc_mean"],
                    "acc_s": rep_stats["acc_std"],
                    "auc_m": rep_stats["auc_mean"] / 100.0,
                    "auc_s": rep_stats["auc_std"] / 100.0,
                    "Selected_Features": ", ".join(sel_cols),
                    "Best_Params": str(bp_full),
                }
            )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.drop(columns=["acc_m", "acc_s", "auc_m", "auc_s"]).to_csv(
        out_dir / "fs_series_summary.csv", index=False, encoding="utf-8-sig"
    )

    # Accuracy and AUC vs k figure
    ks = summary_df["k"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180, constrained_layout=True)
    axes[0].errorbar(ks, summary_df["acc_m"], yerr=summary_df["acc_s"], marker="o", lw=2, capsize=4, color="#2563eb", label="Acc 5-Fold (Mean ± Std)")
    axes[0].axhline(100.0 * y4.mean(), ls="--", color="#64748b", lw=1.2, label=f"Majority class ({100*y4.mean():.1f}%)")
    axes[0].set(xticks=ks, xlabel="k (selected features)", ylabel="Accuracy (%)", title="FS Series (Raw-75 Pool): Accuracy vs k")
    axes[0].legend(fontsize=8.5)

    axes[1].errorbar(ks, summary_df["auc_m"], yerr=summary_df["auc_s"], marker="o", lw=2, capsize=4, color="#059669", label="AUC 5-Fold (Mean ± Std)")
    axes[1].set(xticks=ks, xlabel="k (selected features)", ylabel="ROC-AUC", title="FS Series (Raw-75 Pool): AUC vs k")
    axes[1].legend(fontsize=8.5)
    fig.savefig(out_dir / "fs_series_vs_k.png", dpi=180)
    fig.savefig(out_dir / "fs_series_vs_k.pdf")
    plt.close(fig)

    # 1x4 percentage confusion matrices
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=180, constrained_layout=True)
    for ax, (name, _) in zip(axes, FS_SPECS):
        cm_pct, oof_acc, oof_auc = fs_cms[name]
        ConfusionMatrixDisplay(cm_pct, display_labels=CLASS_LABELS).plot(ax=ax, cmap="Blues", colorbar=False, values_format=".1f")
        for txt in ax.texts:
            txt.set_text(txt.get_text() + "%")
        ax.set_title(f"{name}\nOOF Acc={oof_acc:.1f}% | AUC={oof_auc:.3f}", fontweight="bold")
    fig.suptitle("Percentage Confusion Matrices (%) — MI Feature Selection Series (Target_4Q)", fontweight="bold")
    fig.savefig(out_dir / "confusion_matrices_pct_fs.png", dpi=180)
    fig.savefig(out_dir / "confusion_matrices_pct_fs.pdf")
    plt.close(fig)

    json.dump(trees_json, open(out_dir / "collapsed_trees_step4_fs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    (out_dir / "collapsed_trees_step4_fs.txt").write_text("\n".join(tree_texts), encoding="utf-8")

    print("\n=== Step 4: MI Feature Selection (4Q) Summary ===")
    print(summary_df[["Model", "k", "Acc_5F", "Bal_5F", "AUC_5F", "Nested_5F", "Selected_Features"]].to_string(index=False))
    return {"summary": summary_df, "fs_selected": fs_selected}

if __name__ == "__main__":
    from .step1_prepare_data import prepare_dataset
    run_step4(prepare_dataset(save=True))
