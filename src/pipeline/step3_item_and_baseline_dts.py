"""Step 3: Paper DTs, DT full 20 (4Q), item-level models, Core-5, Full 65, and Raw + Categories."""

import itertools
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CLASS_LABELS,
    CORE_5,
    DT_FULL_20,
    FULL_65,
    ITEMS_54,
    ITEMS_55,
    OUT_ROOT,
    PAPER_8,
    PAPER_9,
    PCL_20,
    PTCI_33,
    RANDOM_STATE,
    compute_fold_metrics,
    get_cv_splitters,
    safe_slug,
    summarize_folds,
)
from .tree_viz import collapsed_tree_to_text, plot_collapsed_tree

PARAM_GRID = list(
    itertools.product(
        ["gini", "entropy"],
        [2, 3, 4, 5],
        [0.05, 0.08, 0.10, 0.15],
        ["balanced", None],
    )
)


def _make_dt(params) -> DecisionTreeClassifier:
    crit, md, msl, cw = params
    return DecisionTreeClassifier(
        criterion=crit,
        max_depth=md,
        min_samples_leaf=msl,
        class_weight=cw,
        random_state=RANDOM_STATE,
    )


def _grid_search_oof(X: np.ndarray, y: np.ndarray, cv_splitter) -> tuple:
    best_score, best_params = None, None
    splits = list(cv_splitter.split(X, y))
    for params in PARAM_GRID:
        p = np.zeros(len(y), dtype=int)
        s = np.zeros(len(y), dtype=float)
        for tr, te in splits:
            m = _make_dt(params).fit(X[tr], y[tr])
            p[te] = m.predict(X[te])
            s[te] = m.predict_proba(X[te])[:, 1]
        key = (
            balanced_accuracy_score(y, p),
            accuracy_score(y, p),
            roc_auc_score(y, s),
        )
        if best_score is None or key > best_score:
            best_score, best_params = key, params
    return best_params

def _tune_dt_infold(X_tr: np.ndarray, y_tr: np.ndarray, inner_cv) -> tuple:
    """Leak-free tuning: grid search ONLY on the training fold."""
    best_score, best_params = None, None
    splits = list(inner_cv.split(X_tr, y_tr))
    for params in PARAM_GRID:
        p = np.zeros(len(y_tr), dtype=int)
        s = np.zeros(len(y_tr), dtype=float)
        for tr, te in splits:
            m = _make_dt(params).fit(X_tr[tr], y_tr[tr])
            p[te] = m.predict(X_tr[te])
            s[te] = m.predict_proba(X_tr[te])[:, 1]
        key = (
            balanced_accuracy_score(y_tr, p),
            accuracy_score(y_tr, p),
            roc_auc_score(y_tr, s),
        )
        if best_score is None or key > best_score:
            best_score, best_params = key, params
    return best_params

def _nested_cv_dt(X: np.ndarray, y: np.ndarray, outer_cv, inner_cv) -> tuple[float, float, np.ndarray]:
    outer_preds = np.zeros(len(y), dtype=int)
    accs = []
    for tr_out, te_out in outer_cv.split(X, y):
        X_tr, y_tr = X[tr_out], y[tr_out]
        best_p = _grid_search_oof(X_tr, y_tr, inner_cv)
        m = _make_dt(best_p).fit(X_tr, y_tr)
        pr = m.predict(X[te_out])
        outer_preds[te_out] = pr
        accs.append(accuracy_score(y[te_out], pr) * 100.0)
    cm_pct = confusion_matrix(y, outer_preds, labels=[0, 1], normalize="true") * 100.0
    return float(np.mean(accs)), float(np.std(accs)), cm_pct


def run_step3(df: pd.DataFrame) -> dict:
    """Run Paper DTs, DT full 20 (4Q), 55 item 3Q, 54 item 4Q, Core-5, Full 65, and Raw+Categories."""
    out_dir = OUT_ROOT / "step3_trees_and_items"
    ind_dir = out_dir / "individual"
    out_dir.mkdir(parents=True, exist_ok=True)
    ind_dir.mkdir(parents=True, exist_ok=True)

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
    assert len(raw_plus_cats_80) == 80, f"Expected 80 cols in Raw+Categories, got {len(raw_plus_cats_80)}"
    assert len(DT_FULL_20) == 20, f"Expected 20 cols in DT_FULL_20, got {len(DT_FULL_20)}"

    y3 = df["Target_3Q"].values.astype(int)
    y4 = df["Target_4Q"].values.astype(int)
    cvs = get_cv_splitters()

    specs = [
        ("Paper DT 8 (4Q)", "4Q", PAPER_8, y4),
        ("Paper DT 9 (3Q)", "3Q", PAPER_9, y3),
        ("DT full 20 (4Q)", "4Q", DT_FULL_20, y4),
        ("55 item (3Q)", "3Q", ITEMS_55, y3),
        ("54 item (4Q)", "4Q", ITEMS_54, y4),
        ("Core-5 (4Q)", "4Q", CORE_5, y4),
        ("Full 65 (4Q)", "4Q", FULL_65, y4),
        ("Raw + Categories (4Q)", "4Q", raw_plus_cats_80, y4),
    ]

    summary_rows = []
    results = {}
    trees_json = []
    tree_texts = []

    for name, tgt, cols, y in specs:
        X = df[cols].values.astype(float)
        # Full-data params: ONLY for descriptive full-sample tree display (NOT for CV metrics)
        bp_full = _grid_search_oof(X, y, cvs["gs"])

        # Repeated 5-Fold (5x20) — leak-free: tune inside each training fold
        folds = []
        for tr, te in cvs["rep"].split(X, y):
            bp_in = _tune_dt_infold(X[tr], y[tr], cvs["inner"])
            m = _make_dt(bp_in).fit(X[tr], y[tr])
            folds.append(compute_fold_metrics(y[te], m.predict(X[te]), m.predict_proba(X[te])[:, 1]))
        rep_stats = summarize_folds(folds)

        # Single 5-Fold OOF — leak-free: tune inside each training fold
        oof_p = np.zeros(len(y), dtype=int)
        oof_s = np.zeros(len(y), dtype=float)
        for tr, te in cvs["oof"].split(X, y):
            bp_in = _tune_dt_infold(X[tr], y[tr], cvs["inner"])
            m = _make_dt(bp_in).fit(X[tr], y[tr])
            oof_p[te] = m.predict(X[te])
            oof_s[te] = m.predict_proba(X[te])[:, 1]
        oof_cm_pct = confusion_matrix(y, oof_p, labels=[0, 1], normalize="true") * 100.0


        # Nested 5x5 CV
        nest_m, nest_s, nest_cm_pct = _nested_cv_dt(X, y, cvs["outer"], cvs["inner"])



        # Fit full-data collapsed tree for display
        full_clf = _make_dt(bp_full).fit(X, y)
        slug = safe_slug(name)
        t_dict, n_pruned = plot_collapsed_tree(
            full_clf,
            cols,
            X,
            y,
            title=f"{name} | 5F={rep_stats['acc_mean']:.1f}% | Nested={nest_m:.1f}% | merged={{merged}}",
            save_base=ind_dir / f"tree_{slug}",
            class_names=CLASS_LABELS,
        )
        trees_json.append({"model": name, "target": tgt, "n_pruned_same_class": n_pruned, "tree": t_dict})
        tree_texts.append(f"=== {name} (merged={n_pruned}) ===\n" + collapsed_tree_to_text(t_dict))

        # Individual percentage confusion matrix
        fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=180, constrained_layout=True)
        ConfusionMatrixDisplay(oof_cm_pct, display_labels=CLASS_LABELS).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format=".1f"
        )
        for txt in ax.texts:
            txt.set_text(txt.get_text() + "%")
        ax.set_title(f"{name}\nOOF Acc={accuracy_score(y, oof_p)*100:.1f}% | AUC={roc_auc_score(y, oof_s):.3f}", fontweight="bold")
        fig.savefig(ind_dir / f"cm_pct_{slug}.png", dpi=180)
        fig.savefig(ind_dir / f"cm_pct_{slug}.pdf")
        plt.close(fig)

        summary_rows.append(
            {
                "Model": name,
                "Target": tgt,
                "Cols": len(cols),
                "Acc_5F": f"{rep_stats['acc_mean']:.1f} ± {rep_stats['acc_std']:.1f}",
                "Bal_5F": f"{rep_stats['bal_mean']:.1f} ± {rep_stats['bal_std']:.1f}",
                "Sens_5F": f"{rep_stats['sens_mean']:.1f} ± {rep_stats['sens_std']:.1f}",
                "Spec_5F": f"{rep_stats['spec_mean']:.1f} ± {rep_stats['spec_std']:.1f}",
                "PPV_5F": f"{rep_stats['ppv_mean']:.1f} ± {rep_stats['ppv_std']:.1f}",
                "NPV_5F": f"{rep_stats['npv_mean']:.1f} ± {rep_stats['npv_std']:.1f}",
                "PR_AUC_5F": f"{rep_stats['pr_auc_mean']/100:.3f} ± {rep_stats['pr_auc_std']/100:.3f}",
                "F1_5F": f"{rep_stats['f1_mean']:.1f} ± {rep_stats['f1_std']:.1f}",
                "AUC_5F": f"{rep_stats['auc_mean']/100:.3f} ± {rep_stats['auc_std']/100:.3f}",
                "Nested_5F": f"{nest_m:.1f} ± {nest_s:.1f}",
                "Best_Params": f"crit={bp_full[0]}, d={bp_full[1]}, leaf={bp_full[2]}, cw={bp_full[3]}",
            }
        )
        results[name] = {
            "y": y,
            "oof_p": oof_p,
            "oof_s": oof_s,
            "oof_cm_pct": oof_cm_pct,
            "nest_cm_pct": nest_cm_pct,
            "rep": rep_stats,
            "nested_acc": nest_m,
            "cols": cols,
        }

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "step3_models_summary.csv", index=False, encoding="utf-8-sig")

    # Combined 2x4 percentage confusion matrix grid
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.8), dpi=180, constrained_layout=True)
    for ax, (name, _, _, _) in zip(axes.ravel(), specs):
        r = results[name]
        ConfusionMatrixDisplay(r["oof_cm_pct"], display_labels=CLASS_LABELS).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format=".1f"
        )
        for txt in ax.texts:
            txt.set_text(txt.get_text() + "%")
        ax.set_title(f"{name}\n5F={r['rep']['acc_mean']:.1f}% | AUC={r['rep']['auc_mean']/100:.3f}", fontsize=9.5, fontweight="bold")
    fig.suptitle("Percentage Confusion Matrices (%) — Step 3 Models (5-Fold OOF)", fontsize=13, fontweight="bold")
    fig.savefig(out_dir / "confusion_matrices_pct_all8.png", dpi=180)
    fig.savefig(out_dir / "confusion_matrices_pct_all8.pdf")
    plt.close(fig)

    # Combined ROC curve for 4Q models
    fig, ax = plt.subplots(figsize=(7.5, 6.4), dpi=180, constrained_layout=True)
    for name, tgt, _, _ in specs:
        if tgt != "4Q":
            continue
        r = results[name]
        fpr, tpr, _ = roc_curve(r["y"], r["oof_s"])
        auc_v = roc_auc_score(r["y"], r["oof_s"])
        ax.plot(fpr, tpr, lw=2.0, label=f"{name} (AUC={auc_v:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.1, color="#94a3b8", label="Chance")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curves (5-Fold OOF) — 4Q Models")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(out_dir / "roc_curves_4Q_models.png", dpi=180)
    fig.savefig(out_dir / "roc_curves_4Q_models.pdf")
    plt.close(fig)

    json.dump(trees_json, open(out_dir / "collapsed_trees_step3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    (out_dir / "collapsed_trees_step3.txt").write_text("\n".join(tree_texts), encoding="utf-8")

    print("\n=== Step 3: Tree & Item-Level Models Summary ===")
    print(summary_df[["Model", "Target", "Cols", "Acc_5F", "Bal_5F", "AUC_5F", "Nested_5F"]].to_string(index=False))
    return {"summary": summary_df, "results": results, "raw_plus_cats_80": raw_plus_cats_80}


if __name__ == "__main__":
    from .step1_prepare_data import prepare_dataset
    run_step3(prepare_dataset(save=True))
