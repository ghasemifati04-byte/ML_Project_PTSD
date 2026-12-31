"""Step 7: Route-overlap audit -- do trees with different roots reach the same patients?

Clinical question (Dr. Zargarinejad): the pruned trees show several recurring pathways
(PCL_3 -> PTCI_32, Psych_Meds -> PTCI_16, PCL_2 -> PCL_15, ...). Are these equivalent
routes that flag the same patients / the same latent construct, or do they represent
distinct clinical sub-groups? And do the different trees classify the same patients
correctly / incorrectly?

This step does NOT change any model, metric or seed of Steps 3 and 5. It re-runs the SAME
procedures on the full 65-feature pool and RECORDS patient-level predictions:

  A. Nested 5x5 outer-fold trees (Full 65, 54 item, Raw + Categories):
     every fold's tuned tree is applied to ALL 80 patients  -> per-patient labels.
  B. Monte-Carlo CCP-pruning audit (same procedure as Step 5, 1,000 iterations,
     primary and stratified/balanced-accuracy variants): per-iteration root / 2nd /
     3rd split features + held-out prediction for every tested patient.
  C. Forced-root "canonical" trees (root fixed at the audit's median threshold,
     child subtrees tuned by 5-fold CV) for the 7 most frequent roots.
  D. Correlation structure, joint logistic model (LR drop-one + interaction tests),
     cross-validated incremental AUC with paired fold-wise Wilcoxon tests.
  E. Exit rules observed in real trees + patient membership and clinical profiles.

Usage (from the project root, e.g. C:\\pythonProject15):
    python -m src.pipeline.step7_route_overlap_audit            # full run (a few minutes)
    python -m src.pipeline.step7_route_overlap_audit --quick     # smoke test (100 MC iters)

Output folder: outputs/pipeline/step7_route_overlap_audit/   (+ .zip next to it)
Also copies the prepared 80 x 131 matrix to dataset_for_transfer.csv inside that folder.
"""

from __future__ import annotations

import sys
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier, export_text

from .config import FULL_65, ITEMS_54, N_FOLDS, OUT_ROOT, PCL_20, PTCI_33, RANDOM_STATE, get_cv_splitters
from .step1_prepare_data import prepare_dataset
from .step3_item_and_baseline_dts import _make_dt, _tune_dt_infold

try:  # the very functions used by Step 5 -> identical pruning procedure
    from .step5_mc_pruning_audit import N_ITER_MC, _extract_tree_levels, _prune_on_internal_val
except Exception:  # fallback: verbatim copies of the Step-5 functions (older local step5 file)
    N_ITER_MC = 1000

    def _extract_tree_levels(clf, feature_names, max_level: int = 3) -> dict:
        """Split features/thresholds at Level 1 (root), 2 and 3 (same as Step 5)."""
        t = clf.tree_
        levels = {lvl: [] for lvl in range(1, max_level + 1)}

        def dfs(node_id: int, depth: int) -> None:
            if t.children_left[node_id] == -1:
                return
            lvl = depth + 1
            if lvl <= max_level:
                levels[lvl].append((feature_names[int(t.feature[node_id])], float(t.threshold[node_id])))
            if lvl < max_level:
                dfs(int(t.children_left[node_id]), depth + 1)
                dfs(int(t.children_right[node_id]), depth + 1)

        dfs(0, 0)
        return levels

    def _prune_on_internal_val(X_fit, y_fit, X_val, y_val, val_metric: str, seed: int):
        """Fit unpruned entropy tree, prune via ccp_alpha chosen on the internal validation set."""
        base = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=1, random_state=seed)
        path = base.cost_complexity_pruning_path(X_fit, y_fit)
        alphas = np.unique(np.maximum(path.ccp_alphas, 0.0))
        best_score, best_alpha, best_clf = -1.0, 0.0, None
        val_has_both = len(np.unique(y_val)) == 2
        for a in alphas:
            clf = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=1, ccp_alpha=float(a), random_state=seed).fit(X_fit, y_fit)
            pred_v = clf.predict(X_val)
            if val_metric == "balanced_accuracy" and val_has_both:
                sc = balanced_accuracy_score(y_val, pred_v)
            else:
                sc = accuracy_score(y_val, pred_v)
            # tie-breaking (as in Step 5): '>=' keeps the LARGEST alpha (simplest tree)
            if sc >= best_score - 1e-12:
                best_score, best_alpha, best_clf = sc, float(a), clf
        return best_clf, best_alpha, len(alphas)


QUICK = "--quick" in sys.argv
OUT_DIR = OUT_ROOT / "step7_route_overlap_audit"
RAW_PLUS_CATS_80 = list(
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
assert len(RAW_PLUS_CATS_80) == 80, f"Raw+Categories must have 80 columns, got {len(RAW_PLUS_CATS_80)}"

ROUTE_FEATURES = [
    "PCL_3", "PCL_2", "PCL_5", "PCL_15", "PCL_16", "PCL_20",
    "PTCI_32", "PTCI_16", "PTCI_15", "PTCI_25", "PTCI_4", "PTCI_13", "PTCI_24",
    "Psych_Meds", "Psych_Hosp",
]
ANCHORS = ["PCL_3", "PTCI_32", "Psych_Meds", "PTCI_16", "PCL_2", "PCL_15"]
FORCED_ROOTS = [  # (label, root feature, audit median threshold)
    ("Flashbacks", "PCL_3", 2.5),
    ("Medication", "Psych_Meds", 0.5),
    ("Emotional-numbing", "PTCI_16", 4.5),
    ("Nightmares", "PCL_2", 3.5),
    ("Self-trust", "PTCI_32", 3.5),
    ("PTCI_15", "PTCI_15", 4.5),
    ("Helplessness", "PTCI_25", 4.5),
]
# thresholds for the per-patient held-out analyses, defined for the full 1,000-iteration run and
# scaled down proportionally in --quick mode (so that every code path is exercised)
MIN_TESTS_FULL = 15  # per patient per family
MIN_FAMILY_TREES_FULL = 60  # a family needs >= 60 trees (6%) for per-patient catch-rate analyses
MIN_FAMILY_TESTS_FULL = 400  # a family needs >= ~25 trees for performance reporting
OFF_BLAME = [1, 14, 18, 21, 30]
OFF_WORLD = [7, 8, 10, 11, 17, 22, 26]
OFF_SELF = [i for i in range(1, 34) if i not in OFF_BLAME and i not in OFF_WORLD]

_LOG: list[str] = []


def log(msg: object = "") -> None:
    print(msg, flush=True)
    _LOG.append(str(msg))


def save_log() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run_log.txt").write_text("\n".join(_LOG), encoding="utf-8")


def _csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT_DIR / name, index=False, encoding="utf-8-sig")


def _safe_proba1(clf, X: np.ndarray) -> np.ndarray:
    """P(class = 1), robust to a tree whose training data held a single class."""
    p = clf.predict_proba(X)
    if p.shape[1] == 1:
        return np.full(len(X), float(clf.classes_[0]))
    return p[:, list(clf.classes_).index(1)]


def _pair_overlap(pa: np.ndarray, pb: np.ndarray, y: np.ndarray) -> dict:
    """Agreement of two classifiers' hard labels on the same patients."""
    a, b = pa == 1, pb == 1
    ca, cb = pa == y, pb == y
    return dict(
        Agree_pct=round(float((pa == pb).mean() * 100), 1),
        Kappa=round(float(cohen_kappa_score(pa, pb)), 3),
        BothPos=int((a & b).sum()),
        OnlyAPos=int((a & ~b).sum()),
        OnlyBPos=int((~a & b).sum()),
        JaccardPos=round((a & b).sum() / max((a | b).sum(), 1), 3),
        BothCorrect=int((ca & cb).sum()),
        OnlyA_correct=int((ca & ~cb).sum()),
        OnlyB_correct=int((~ca & cb).sum()),
        BothWrong=int((~ca & ~cb).sum()),
    )


# =============================================================================
# PART A: nested 5x5 outer-fold trees applied to all 80 patients
# =============================================================================
def part_a_nested_trees(df: pd.DataFrame, y: np.ndarray, cvs: dict) -> None:
    log("\n" + "=" * 88)
    log("PART A: nested 5x5 outer-fold trees (same tuning as Step 3) applied to ALL 80 patients")
    log("=" * 88)
    row_id = np.arange(len(y)) + 1
    specs = [("Full 65 (4Q)", FULL_65), ("54 item (4Q)", ITEMS_54), ("Raw + Categories (4Q)", RAW_PLUS_CATS_80)]
    pred_rows, summ, blocks, agree_rows = [], [], [], []
    for name, cols in specs:
        X = df[cols].values.astype(float)
        fold_pred, fold_root = {}, {}
        for f, (tr, te) in enumerate(cvs["outer"].split(X, y), start=1):
            bp = _tune_dt_infold(X[tr], y[tr], cvs["inner"])
            m = _make_dt(bp).fit(X[tr], y[tr])
            pred_all = m.predict(X)
            prob_all = _safe_proba1(m, X)
            held = np.zeros(len(y), dtype=bool)
            held[te] = True
            t = m.tree_
            root_f = cols[int(t.feature[0])] if t.feature[0] >= 0 else "LEAF"
            root_thr = float(t.threshold[0]) if t.feature[0] >= 0 else np.nan
            used = sorted({cols[int(i)] for i in t.feature if i >= 0})
            f_acc = accuracy_score(y[te], pred_all[te]) * 100
            f_auc = roc_auc_score(y[te], prob_all[te]) if len(np.unique(y[te])) == 2 else np.nan
            fold_pred[f], fold_root[f] = pred_all, root_f
            summ.append(
                dict(Model=name, Outer_Fold=f, Root_Feature=root_f, Root_Thresh=round(root_thr, 2) if root_f != "LEAF" else np.nan,
                     Depth=int(m.get_depth()), Active_Count=len(used), Active_Features=", ".join(used),
                     Best_Params=f"crit={bp[0]}, d={bp[1]}, leaf={bp[2]}, cw={bp[3]}",
                     Fold_Acc=round(f_acc, 1), Fold_AUC=round(f_auc, 3))
            )
            blocks.append(
                f"=== {name} | outer fold {f} | crit={bp[0]} d={bp[1]} leaf={bp[2]} cw={bp[3]} | held-out acc={f_acc:.1f} AUC={f_auc:.3f} ===\n"
                + export_text(m, feature_names=cols, decimals=2, show_weights=True)
            )
            for i in range(len(y)):
                pred_rows.append(
                    dict(Model=name, Outer_Fold=f, Row_ID=int(row_id[i]), Target_4Q=int(y[i]), Pred=int(pred_all[i]),
                         Proba=round(float(prob_all[i]), 4), HeldOut=int(held[i]), Correct=int(pred_all[i] == y[i]))
                )
            log(f"  {name:22s} fold {f}: root={root_f} (thr={root_thr:.2f}) depth={m.get_depth()} held-out acc={f_acc:.1f} AUC={f_auc:.3f}")
        for a in range(1, N_FOLDS + 1):
            for b in range(a + 1, N_FOLDS + 1):
                r = dict(Model=name, TreeA=f"fold{a} ({fold_root[a]})", TreeB=f"fold{b} ({fold_root[b]})")
                r.update(_pair_overlap(fold_pred[a], fold_pred[b], y))
                agree_rows.append(r)
    pr = pd.DataFrame(pred_rows)
    _csv(pr, "nested_fold_predictions.csv")
    _csv(pd.DataFrame(summ), "nested_fold_tree_summary.csv")
    (OUT_DIR / "nested_fold_trees.txt").write_text("\n\n".join(blocks), encoding="utf-8")
    agr = pd.DataFrame(agree_rows)
    _csv(agr, "nested_fold_pairwise_agreement.csv")
    log("\nPairwise agreement of the 5 fold trees of each model on the same 80 patients:")
    log(agr[["Model", "TreeA", "TreeB", "Agree_pct", "Kappa", "JaccardPos", "BothCorrect", "OnlyA_correct", "OnlyB_correct", "BothWrong"]].to_string(index=False))
    votes = pr.pivot_table(index=["Row_ID", "Target_4Q"], columns=["Model", "Outer_Fold"], values="Pred").astype(int)
    vote_frames = []
    for name, _ in specs:
        npos = votes[name].sum(axis=1).values
        vote_frames.append(pd.DataFrame(dict(Model=name, Row_ID=votes.index.get_level_values(0), Target_4Q=votes.index.get_level_values(1), n_flag_of_5=npos)))
    vr = pd.concat(vote_frames, ignore_index=True)
    _csv(vr, "nested_fold_votes.csv")
    for name, _ in specs:
        s = vr[vr.Model == name]
        log(f"\n{name}: number of fold trees (of 5) flagging 'positive', by true label")
        log(pd.crosstab(pd.Series(s.n_flag_of_5, name="#flag"), pd.Series(s.Target_4Q, name="label(0=neg,1=pos)")).to_string())


# =============================================================================
# PART B: Monte-Carlo pruning audit WITH per-patient held-out predictions
# =============================================================================
def run_mc_with_records(X, y, cols, sampling: str, val_metric: str, n_iter: int, seed: int):
    """Identical sampling / pruning to step5_mc_pruning_audit._run_mc_variant, plus per-iteration records."""
    rng = np.random.default_rng(seed)
    n = len(y)
    n_train = int(round(0.8 * n))
    n_fit = int(round(0.8 * n_train))
    iters, preds, accs, bals, aucs = [], [], [], [], []
    depth0 = 0
    for i in range(n_iter):
        s = seed + i
        if sampling == "unstrat_80_20":
            perm = rng.permutation(n)
            tr_pool, te_idx = perm[:n_train], perm[n_train:]
            in_perm = rng.permutation(len(tr_pool))
            fit_idx, val_idx = tr_pool[in_perm[:n_fit]], tr_pool[in_perm[n_fit:]]
        else:  # strat_80_20
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s)
            tr_pool, te_idx = next(sss.split(X, y))
            sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s + 10000)
            fit_rel, val_rel = next(sss_in.split(X[tr_pool], y[tr_pool]))
            fit_idx, val_idx = tr_pool[fit_rel], tr_pool[val_rel]
        clf, alpha, _ = _prune_on_internal_val(X[fit_idx], y[fit_idx], X[val_idx], y[val_idx], val_metric, s)
        lv = _extract_tree_levels(clf, cols, max_level=3)
        p_te = clf.predict(X[te_idx])
        s_te = _safe_proba1(clf, X[te_idx])
        depth = int(clf.get_depth())
        depth0 += depth == 0
        both = len(np.unique(y[te_idx])) == 2
        acc = accuracy_score(y[te_idx], p_te) * 100
        accs.append(acc)
        bals.append(balanced_accuracy_score(y[te_idx], p_te) * 100 if both else np.nan)
        aucs.append(roc_auc_score(y[te_idx], s_te) if both else np.nan)
        root = lv[1][0][0] if lv[1] else "STUMP"
        fmt = lambda lvl: ";".join(f"{f}:{t:.2f}" for f, t in lv[lvl])  # noqa: E731
        iters.append(dict(iter=i, root=root, root_thr=lv[1][0][1] if lv[1] else np.nan, L2=fmt(2), L3=fmt(3),
                          ccp_alpha=alpha, depth=depth, n_leaves=int(clf.get_n_leaves()), test_acc=acc))
        for j, idx in enumerate(te_idx):
            preds.append(dict(iter=i, root=root, Row_ID=int(idx) + 1, Target_4Q=int(y[idx]), Pred=int(p_te[j]),
                              Proba=round(float(s_te[j]), 4), Correct=int(p_te[j] == y[idx])))
        if (i + 1) % 250 == 0:
            log(f"    {sampling}/{val_metric}: {i + 1}/{n_iter} iterations  ({time.time() - T0[0]:.0f}s elapsed)")
    accs, bals, aucs = np.array(accs), np.array(bals, dtype=float), np.array(aucs, dtype=float)
    it = pd.DataFrame(iters)
    summary = dict(
        Acc=f"{accs.mean():.1f} ± {accs.std(ddof=1):.1f}",
        Bal=f"{np.nanmean(bals):.1f} ± {np.nanstd(bals, ddof=1):.1f}",
        AUC=f"{np.nanmean(aucs):.3f} ± {np.nanstd(aucs, ddof=1):.3f}",
        Depth0=int(depth0),
        L1_L2_L3=f"{int((it.depth >= 1).sum())} / {int((it.L2 != '').sum())} / {int((it.L3 != '').sum())}",
    )
    return it, pd.DataFrame(preds), summary


T0 = [time.time()]


def _family_arrays(pr: pd.DataFrame, family: str, n: int):
    """Per-patient held-out counts for one root family: (n_tests, n_positive, n_correct)."""
    s = pr[pr.root == family].groupby("Row_ID").agg(n=("Pred", "size"), npos=("Pred", "sum"), ncorr=("Correct", "sum"))
    nt, np_, nc = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    idx = s.index.values.astype(int) - 1
    nt[idx], np_[idx], nc[idx] = s["n"].values, s["npos"].values, s["ncorr"].values
    return nt, np_, nc


def part_b_mc(df: pd.DataFrame, y: np.ndarray) -> None:
    log("\n" + "=" * 88)
    log("PART B: Monte-Carlo CCP-pruning audit (FULL_65, Target_4Q) WITH per-patient held-out predictions")
    log("=" * 88)
    X = df[FULL_65].values.astype(float)
    n = len(y)
    pos, neg = y == 1, y == 0
    n_iter = 100 if QUICK else N_ITER_MC
    scale = n_iter / 1000.0
    min_tests = max(int(MIN_TESTS_FULL * scale), 2)
    min_family_trees = max(int(MIN_FAMILY_TREES_FULL * scale), 5)
    min_family_tests = max(int(MIN_FAMILY_TESTS_FULL * scale), 40)
    log(f"thresholds: >= {min_family_trees} trees for catch-rate analysis, >= {min_family_tests} held-out tests for performance, "
        f">= {min_tests} tests/patient")
    variants = [("primary", "unstrat_80_20", "accuracy"), ("stratbal", "strat_80_20", "balanced_accuracy")]
    fam_rows, agree_rows, spec_rows, summ_rows = [], [], [], []
    first_it = None
    for tag, sampling, vm in variants:
        T0[0] = time.time()
        log(f"\n--- variant '{tag}' ({sampling}, Val={vm}), n_iter={n_iter} ---")
        it, pr, summ = run_mc_with_records(X, y, FULL_65, sampling, vm, n_iter, RANDOM_STATE)
        _csv(it, f"mc_iterations_{tag}.csv")
        _csv(pr, f"mc_test_predictions_{tag}.csv")
        log(f"  summary: Acc={summ['Acc']}  Bal={summ['Bal']}  AUC={summ['AUC']}  Depth0={summ['Depth0']}  L1/L2/L3={summ['L1_L2_L3']}")
        summ_rows.append(dict(Variant=tag, n_iter=n_iter, Acc=summ["Acc"], Bal=summ["Bal"], AUC=summ["AUC"], Depth0=summ["Depth0"], L1_L2_L3=summ["L1_L2_L3"]))
        if first_it is None:
            first_it = it
        # ---- root -> second split (joint transitions)
        L1, L2 = Counter(), Counter()
        trans = defaultdict(Counter)
        for r in it.itertuples(index=False):
            if r.root == "STUMP":
                continue
            L1[r.root] += 1
            for item in str(r.L2).split(";"):
                if item:
                    f_ = item.split(":")[0]
                    L2[f_] += 1
                    trans[r.root][f_] += 1
        n_nonstump = max(sum(L1.values()), 1)
        rows = [dict(Level=1, Feature=f_, Trees=c, Pct_of_Iterations=round(c / n_iter * 100, 1), Pct_of_NonStump=round(c / n_nonstump * 100, 1)) for f_, c in L1.most_common()]
        rows += [dict(Level=2, Feature=f_, Trees=c, Pct_of_Iterations=round(c / n_iter * 100, 1), Pct_of_NonStump=round(c / n_nonstump * 100, 1)) for f_, c in L2.most_common()]
        _csv(pd.DataFrame(rows), f"mc_level_stability_{tag}.csv")
        trows = [dict(Root=root, Root_Trees=c, L2_Feature=f2, L2_Trees=c2, Pct_of_Root_Trees=round(c2 / c * 100, 1))
                 for root, c in L1.most_common(10) for f2, c2 in trans[root].most_common(8)]
        _csv(pd.DataFrame(trows), f"mc_root_to_L2_transitions_{tag}.csv")
        log("  Level-1 (root) features: " + str(L1.most_common(10)))
        log("  Level-2 features     : " + str(L2.most_common(10)))
        log("  Root -> second question (joint):")
        for root, c in L1.most_common(8):
            log(f"    {root:11s} (root in {c:4d} trees) -> {trans[root].most_common(5)}")
        # ---- held-out family analysis
        tree_counts = it.root.value_counts()
        all_fams = [f_ for f_ in tree_counts.index if f_ != "STUMP"]
        fams = [f_ for f_ in all_fams if int((pr.root == f_).sum()) >= min_family_tests]
        arrs = {f_: _family_arrays(pr, f_, n) for f_ in all_fams}
        for f_ in fams:
            nt, np_, nc = arrs[f_]
            fam_rows.append(dict(Variant=tag, Family=f_, Trees=int(tree_counts.get(f_, 0)), HeldOutTests=int(nt.sum()),
                                 Acc=round(float(nc.sum() / max(nt.sum(), 1) * 100), 1),
                                 Sens=round(float(np_[pos].sum() / max(nt[pos].sum(), 1) * 100), 1),
                                 Spec=round(float((1 - np_[neg].sum() / max(nt[neg].sum(), 1)) * 100), 1),
                                 PredPosRate=round(float(np_.sum() / max(nt.sum(), 1) * 100), 1)))
        top = [f_ for f_ in all_fams if int(tree_counts[f_]) >= min_family_trees]
        cr = pd.DataFrame({"Row_ID": np.arange(n) + 1, "Target_4Q": y})
        for f_ in top:
            nt, np_, _ = arrs[f_]
            cr[f_ + "_rate"] = np.divide(np_, nt, out=np.full(n, np.nan), where=nt > 0)
            cr[f_ + "_n"] = nt
        _csv(cr, f"mc_patient_catchrate_{tag}.csv")
        for i, a in enumerate(top):
            for b in top[i + 1:]:
                nt_a, np_a, _ = arrs[a]
                nt_b, np_b, _ = arrs[b]
                ok = (nt_a >= min_tests) & (nt_b >= min_tests)
                pa, pb, yy = np_a[ok] / nt_a[ok], np_b[ok] / nt_b[ok], y[ok]
                agr = pa * pb + (1 - pa) * (1 - pb)
                d = pa - pb
                rp = stats.spearmanr(pa[yy == 1], pb[yy == 1]).statistic if (yy == 1).sum() > 3 else np.nan
                rn = stats.spearmanr(pa[yy == 0], pb[yy == 0]).statistic if (yy == 0).sum() > 3 else np.nan
                agree_rows.append(dict(Variant=tag, FamilyA=a, FamilyB=b, N_compared=int(ok.sum()),
                                      ExpectedAgreement_all=round(float(agr.mean()), 3), ExpectedAgreement_pos=round(float(agr[yy == 1].mean()), 3),
                                      ExpectedAgreement_neg=round(float(agr[yy == 0].mean()), 3), Spearman_catchrate_pos=round(float(rp), 2),
                                      Spearman_catchrate_neg=round(float(rn), 2), Median_abs_diff=round(float(np.median(np.abs(d))), 3),
                                      Positives_A_not_B=int(((d > 0.5) & (yy == 1)).sum()), Positives_B_not_A=int(((d < -0.5) & (yy == 1)).sum())))
        pooled_n = sum(arrs[f_][0] for f_ in fams) if fams else np.zeros(n, int)
        pooled_p = sum(arrs[f_][1] for f_ in fams) if fams else np.zeros(n, int)
        all_rate = np.divide(pooled_p, np.maximum(pooled_n, 1))
        for i in range(n):
            if (y[i] == 1 and all_rate[i] < 0.3) or (y[i] == 0 and all_rate[i] > 0.6):
                r = dict(Variant=tag, Row_ID=i + 1, Target_4Q=int(y[i]), Pooled_heldout_positive_rate=round(float(all_rate[i]), 2))
                for f_ in top:
                    nt, np_, _ = arrs[f_]
                    r[f_ + "_rate"] = round(float(np_[i] / nt[i]), 2) if nt[i] else np.nan
                spec_rows.append(r)
    _csv(pd.DataFrame(summ_rows), "mc_variants_summary.csv")
    fp = pd.DataFrame(fam_rows)
    _csv(fp, "mc_family_performance.csv")
    log("\nHeld-out performance by root family:")
    log(fp.to_string(index=False))
    agr = pd.DataFrame(agree_rows)
    _csv(agr, "mc_family_agreement.csv")
    log(f"\nPairwise agreement between families on the SAME patient (held-out; patients with >={min_tests} tests in both):")
    log(agr.to_string(index=False))
    spec = pd.DataFrame(spec_rows)
    _csv(spec, "mc_specific_patients.csv")
    log("\nPatients consistently missed (positive, pooled held-out rate < 0.3) or consistently false-flagged (negative, > 0.6):")
    log(spec.to_string(index=False))
    # ---- reproduction check against the shipped Step-5 audit (root counts)
    ref = OUT_ROOT / "step5_mc_pruning_audit" / "mc_primary_unstrat_acc_feature_stability_levels.csv"
    if ref.exists() and first_it is not None:
        refdf = pd.read_csv(ref, encoding="utf-8-sig")
        refL1 = refdf[refdf.Level == 1].set_index("Feature")["Trees_Count_of_1000"]
        hereL1 = Counter(first_it.root.values)
        hereL1.pop("STUMP", None)
        chk = [dict(Feature=f_, Step5_shipped_L1=int(refL1.get(f_, 0)), Step7_rerun_L1=int(hereL1.get(f_, 0)),
                    Step5_pct=round(float(refL1.get(f_, 0)) / 10, 1), Step7_pct=round(hereL1.get(f_, 0) / n_iter * 100, 1))
               for f_ in sorted(set(refL1.index) | set(hereL1))]
        chk = pd.DataFrame(chk).sort_values("Step7_rerun_L1", ascending=False)
        _csv(chk, "mc_reproduction_check_vs_step5.csv")
        log("\nReproduction check (root counts / percentages, shipped Step 5 vs re-run):")
        log(chk.head(12).to_string(index=False))


# =============================================================================
# PART C: forced-root canonical trees
# =============================================================================
CHILD_GRID = [(crit, d, msl, cw) for crit in ("gini", "entropy") for d in (1, 2)
             for msl in (0.05, 0.10, 0.15, 0.20) for cw in ("balanced", None)]


class _Const:
    def __init__(self, c: int):
        self.c, self.classes_ = c, np.array([c])

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.full(len(X), self.c)

    def predict_proba(self, X):
        return np.ones((len(X), 1))


def _tune_child(X: np.ndarray, y: np.ndarray):
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) == 1:
        return ("const", int(classes[0]), 0, None)
    n_splits = int(min(5, counts.min()))
    if n_splits < 2:
        return ("const", int(np.bincount(y.astype(int)).argmax()), 0, None)  # majority class
    splits = list(StratifiedKFold(n_splits, shuffle=True, random_state=1).split(X, y))
    best, bp = None, None
    for p in CHILD_GRID:
        pr, sc = np.zeros(len(y), int), np.zeros(len(y))
        for tr, te in splits:
            m = DecisionTreeClassifier(criterion=p[0], max_depth=p[1], min_samples_leaf=p[2], class_weight=p[3], random_state=RANDOM_STATE).fit(X[tr], y[tr])
            pr[te], sc[te] = m.predict(X[te]), _safe_proba1(m, X[te])
        key = (balanced_accuracy_score(y, pr), accuracy_score(y, pr), roc_auc_score(y, sc))
        if best is None or key > best:
            best, bp = key, p
    return bp


class ForcedRootTree:
    """Root fixed to feature R at threshold t; each child gets its own CV-tuned subtree."""

    def __init__(self, R: str, t: float):
        self.R, self.t = R, t

    def fit(self, X_df: pd.DataFrame, y: np.ndarray):
        self.cols = list(X_df.columns)
        left = X_df[self.R].values <= self.t
        self.children = {}
        for side, mask in (("le", left), ("gt", ~left)):
            bp = _tune_child(X_df[mask].values, y[mask])
            m = _Const(bp[1]) if bp[0] == "const" else DecisionTreeClassifier(
                criterion=bp[0], max_depth=bp[1], min_samples_leaf=bp[2], class_weight=bp[3], random_state=RANDOM_STATE)
            self.children[side] = (bp, m.fit(X_df[mask].values, y[mask]))
        return self

    def predict(self, X_df: pd.DataFrame):
        v = X_df[self.R].values
        pr, sc = np.zeros(len(v), int), np.zeros(len(v))
        for side, mask in (("le", v <= self.t), ("gt", v > self.t)):
            _, m = self.children[side]
            if mask.sum():
                pr[mask], sc[mask] = m.predict(X_df[mask].values), _safe_proba1(m, X_df[mask].values)
        return pr, sc

    def describe(self, X_df: pd.DataFrame) -> str:
        v = X_df[self.R].values
        lines = [f"ROOT: {self.R} <= {self.t:.2f} [n={int((v <= self.t).sum())}]  |  > {self.t:.2f} [n={int((v > self.t).sum())}]"]
        for side in ("le", "gt"):
            bp, m = self.children[side]
            lines.append(f"  [{'<=' if side == 'le' else '>'} branch] params crit={bp[0]} d={bp[1]} leaf={bp[2]} cw={bp[3]}")
            if bp[0] == "const":
                lines.append(f"  |--- class: {'positive' if bp[1] == 1 else 'negative'} (pure branch)")
            else:
                lines.append(export_text(m, feature_names=self.cols, decimals=2, show_weights=True))
        return "\n".join(lines)


def part_c_forced_root(df: pd.DataFrame, y: np.ndarray) -> None:
    log("\n" + "=" * 88)
    log("PART C: forced-root canonical trees (root at audit median threshold; child subtrees tuned by 5-fold CV)")
    log("       -> in-sample: structure only, NOT a performance claim")
    log("=" * 88)
    X_df = df[FULL_65].astype(float)
    preds, texts = {}, []
    for name, R, t in FORCED_ROOTS:
        frt = ForcedRootTree(R, t).fit(X_df, y)
        pr, sc = frt.predict(X_df)
        preds[name] = (R, pr)
        tp, fp = int(((pr == 1) & (y == 1)).sum()), int(((pr == 1) & (y == 0)).sum())
        fn, tn = int(((pr == 0) & (y == 1)).sum()), int(((pr == 0) & (y == 0)).sum())
        log(f"\n##### Doctor '{name}' (first question: {R} > {t:.1f}?) apparent acc={accuracy_score(y, pr) * 100:.1f}% "
            f"AUC={roc_auc_score(y, sc):.3f}  TP={tp} FP={fp} FN={fn} TN={tn}")
        txt = frt.describe(X_df)
        log(txt)
        texts.append(f"=== Doctor '{name}' | root {R} > {t:.1f} ===\n{txt}")
    (OUT_DIR / "forced_root_trees.txt").write_text("\n\n".join(texts), encoding="utf-8")
    out = pd.DataFrame({"Row_ID": np.arange(len(y)) + 1, "Target_4Q": y})
    for name, (R, pr) in preds.items():
        out[name + "_pred"] = pr
    _csv(out, "forced_root_predictions.csv")
    names = list(preds)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = dict(DoctorA=a, RootA=preds[a][0], DoctorB=b, RootB=preds[b][0])
            r.update(_pair_overlap(preds[a][1], preds[b][1], y))
            rows.append(r)
    ov = pd.DataFrame(rows)
    _csv(ov, "forced_root_pairwise_overlap.csv")
    log("\nPairwise overlap of the doctors' decisions on the same 80 patients:")
    log(ov.to_string(index=False))
    P = np.vstack([preds[k][1] for k in names]).T
    npos = P.sum(1)
    votes = pd.DataFrame(P.astype(int), columns=names)
    votes.insert(0, "Row_ID", np.arange(len(y)) + 1)
    votes.insert(1, "Target_4Q", y)
    votes["n_flag_of_7"] = npos
    _csv(votes, "forced_root_votes.csv")
    log("\nNumber of doctors (of 7) flagging 'positive', by true label:")
    log(pd.crosstab(pd.Series(npos, name="#doctors flagging"), pd.Series(y, name="label(0=neg,1=pos)")).to_string())


# =============================================================================
# PART D: correlations, joint logistic model, interactions, incremental CV-AUC
# =============================================================================
def _loglik(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _fit_lr(X: np.ndarray, y: np.ndarray):
    m = LogisticRegression(penalty=None, max_iter=5000).fit(X, y)
    return m, _loglik(y, m.predict_proba(X)[:, 1])


def part_d_constructs(df: pd.DataFrame, y: np.ndarray) -> None:
    log("\n" + "=" * 88)
    log("PART D: construct overlap (Spearman), joint logistic model, interaction tests, incremental CV-AUC")
    log("=" * 88)
    rho = df[ROUTE_FEATURES].corr(method="spearman")
    _csv(rho.round(3), "route_feature_spearman.csv")
    log("\nSpearman correlations among route features (n=80):")
    log(rho.round(2).to_string())
    pairs = [("PCL_3", "Psych_Meds"), ("PCL_3", "PTCI_16"), ("PCL_3", "PTCI_32"), ("PCL_3", "PCL_2"),
             ("PCL_2", "PCL_15"), ("PCL_2", "PTCI_16"), ("PTCI_16", "Psych_Meds"), ("PTCI_16", "PTCI_32"),
             ("PTCI_32", "Psych_Meds"), ("PCL_15", "Psych_Meds"), ("PCL_15", "PTCI_16"), ("PCL_2", "Psych_Hosp"),
             ("PCL_15", "PCL_20"), ("PCL_20", "Psych_Meds"), ("Psych_Meds", "Psych_Hosp")]
    rows = []
    for a, b in pairs:
        r, p = stats.spearmanr(df[a], df[b])
        rows.append(dict(FeatureA=a, FeatureB=b, Spearman_rho=round(float(r), 3), p_value=float(p)))
    _csv(pd.DataFrame(rows), "route_pair_correlations.csv")
    log("\nKey cross-route pairs:")
    for r in rows:
        log(f"  rho({r['FeatureA']:10s},{r['FeatureB']:10s}) = {r['Spearman_rho']:+.2f}   p={r['p_value']:.4f}")
    uni = pd.DataFrame(
        dict(Feature=ROUTE_FEATURES,
             AUC=[round(float(roc_auc_score(y, df[f])), 3) for f in ROUTE_FEATURES],
             Mean_screen_pos=[round(float(df.loc[y == 1, f].mean()), 2) for f in ROUTE_FEATURES],
             Mean_screen_neg=[round(float(df.loc[y == 0, f].mean()), 2) for f in ROUTE_FEATURES])
    )
    _csv(uni, "route_feature_univariate_auc.csv")
    log("\nUnivariate AUC vs Target_4Q:")
    log(uni.to_string(index=False))

    # ---- joint unpenalised logistic model + likelihood-ratio drop-one
    X = df[ANCHORS].values.astype(float)
    m_full, llf = _fit_lr(X, y)
    coefs = pd.DataFrame(dict(Feature=ANCHORS, Coef=m_full.coef_[0])).round(3)
    coefs["Odds_ratio"] = np.exp(coefs.Coef).round(3)
    _csv(coefs, "joint_logistic_coefficients.csv")
    log("\nJoint unpenalised logistic regression:")
    log(coefs.to_string(index=False))
    log(f"  in-sample AUC={roc_auc_score(y, m_full.predict_proba(X)[:, 1]):.3f}  log-lik={llf:.2f}")
    lr_rows = []
    for f_ in ANCHORS:
        _, ll0 = _fit_lr(df[[a for a in ANCHORS if a != f_]].values.astype(float), y)
        lr = 2 * (llf - ll0)
        lr_rows.append(dict(Dropped=f_, LR_chi2=round(lr, 2), df=1, p=float(stats.chi2.sf(lr, 1)),
                            Nagelkerke_deltaR2=round(1 - np.exp(2 * (ll0 - llf) / len(y)), 3)))
    _csv(pd.DataFrame(lr_rows), "joint_logistic_lr_drop_one.csv")
    log("\nLikelihood-ratio test for dropping each anchor (unique contribution):")
    log(pd.DataFrame(lr_rows).to_string(index=False))
    irows = []
    for a, b in [("Psych_Meds", "PTCI_16"), ("PCL_3", "PTCI_32"), ("PCL_2", "PCL_15"), ("PCL_3", "Psych_Meds")]:
        Xb = df[[a, b]].values.astype(float)
        Xbi = np.column_stack([Xb, (df[a].values - df[a].mean()) * (df[b].values - df[b].mean())])
        m_i, ll_i = _fit_lr(Xbi, y)
        _, ll0 = _fit_lr(Xb, y)
        lr = 2 * (ll_i - ll0)
        irows.append(dict(Pair=f"{a} x {b}", Interaction_coef=round(float(m_i.coef_[0][2]), 3), LR_chi2=round(lr, 2), LR_p=float(stats.chi2.sf(lr, 1))))
    _csv(pd.DataFrame(irows), "interaction_tests.csv")
    log("\nPairwise interaction tests (the tree 'AND gates'); LR chi2(1) for adding the product term:")
    log(pd.DataFrame(irows).to_string(index=False))


def part_d_cv_auc(df: pd.DataFrame, y: np.ndarray) -> None:
    sets = {
        "A: {PCL_3}": ["PCL_3"],
        "A + self-trust {PCL_3, PTCI_32}": ["PCL_3", "PTCI_32"],
        "B: {Psych_Meds, PTCI_16}": ["Psych_Meds", "PTCI_16"],
        "C: {PCL_2, PCL_15}": ["PCL_2", "PCL_15"],
        "A+B (4 anchors)": ["PCL_3", "PTCI_32", "Psych_Meds", "PTCI_16"],
        "A+B+C (6 anchors)": ANCHORS,
    }
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=RANDOM_STATE)
    aucs = {}
    for name, cols in sets.items():
        Xf = df[cols].values.astype(float)
        aucs[name] = []
        for tr, te in rskf.split(Xf, y):
            m = LogisticRegression(C=1.0, max_iter=5000).fit(Xf[tr], y[tr])
            aucs[name].append(roc_auc_score(y[te], m.predict_proba(Xf[te])[:, 1]))
    summ = pd.DataFrame(dict(Set=list(sets), AUC_mean=[round(float(np.mean(aucs[k])), 3) for k in sets],
                             AUC_sd=[round(float(np.std(aucs[k], ddof=1)), 3) for k in sets]))
    _csv(summ, "cv_incremental_auc.csv")
    comp = []
    keys = list(sets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = np.array(aucs[b]) - np.array(aucs[a])
            p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else np.nan
            comp.append(dict(SetA=a, SetB=b, Delta_AUC=round(float(d.mean()), 3), Wilcoxon_p=p, Folds_improved_pct=round(float((d > 0).mean() * 100), 0)))
    comp = pd.DataFrame(comp)
    _csv(comp, "cv_incremental_auc_pairwise.csv")
    log("\nRepeated 5x20 CV (LogReg C=1): nested route sets")
    log(summ.to_string(index=False))
    log("\nPaired fold-wise comparisons (Wilcoxon over the 100 folds):")
    log(comp.to_string(index=False))


# =============================================================================
# PART E: exit rules observed in real trees + patient membership + profiles
# =============================================================================
R1 = "R1 flashback: PCL_3>2.5"
R2 = "R2 treated x numbing: Psych_Meds=1 & PTCI_16>4.5"
R5 = "R5 nightmares x irritability: PCL_2>3.5 & PCL_15>2.5"
R7 = "R7 self-trust loss w/o flashbacks: PTCI_32>4.5 & PCL_3<=2.5"
MAIN_RULES = [R1, R2, R5, R7]


def part_e_exit_rules(df: pd.DataFrame, y: np.ndarray) -> None:
    log("\n" + "=" * 88)
    log("PART E: exit rules observed in real trees; membership of the 55 screen-positive patients; profiles")
    log("=" * 88)
    gt = lambda col, thr: df[col].values > thr  # noqa: E731
    rules = {
        R1: gt("PCL_3", 2.5),
        R2: (df["Psych_Meds"].values == 1) & gt("PTCI_16", 4.5),
        R5: gt("PCL_2", 3.5) & gt("PCL_15", 2.5),
        R7: gt("PTCI_32", 4.5) & ~gt("PCL_3", 2.5),
        "R8 nightmares x hospitalisation: PCL_2>3.5 & Psych_Hosp=1": gt("PCL_2", 3.5) & (df["Psych_Hosp"].values == 1),
        "R9 age>58 (demographic route seen in the MI tree)": df["Age"].values > 58,
    }
    tab = pd.DataFrame(
        [dict(Rule=k, Flagged=int(m.sum()), Positives=int(y[m].sum()), Negatives=int((1 - y[m]).sum()),
              Purity_pct=round(float(y[m].mean() * 100), 1), Sensitivity_pct=round(float(y[m].sum() / (y == 1).sum() * 100), 1)) for k, m in rules.items()]
    )
    _csv(tab, "exit_rules.csv")
    log("\nExit rules (n=80):")
    log(tab.to_string(index=False))
    R = pd.DataFrame({k: m.astype(int) for k, m in rules.items()})
    _csv(R.T.dot(R), "exit_rule_cooccurrence.csv")
    log("\nCo-occurrence (patient counts):")
    log(R.T.dot(R).to_string())
    J = pd.DataFrame(index=list(rules), columns=list(rules), dtype=float)
    for a in rules:
        for b in rules:
            J.loc[a, b] = (rules[a] & rules[b]).sum() / max((rules[a] | rules[b]).sum(), 1)
    _csv(J.round(2), "exit_rule_jaccard.csv")
    log("\nJaccard of rule sets:")
    log(J.round(2).to_string())
    n_routes = R[MAIN_RULES].sum(1).values
    grp = np.full(len(y), "neg: not flagged", dtype=object)
    grp[(y == 0) & (n_routes >= 1)] = "neg: flagged"
    grp[(y == 1) & (n_routes == 0)] = "pos: no route"
    grp[(y == 1) & (n_routes == 1)] = "pos: single route"
    grp[(y == 1) & (n_routes == 2)] = "pos: two routes"
    grp[(y == 1) & (n_routes >= 3)] = "pos: >=3 routes (core)"
    sub = df[["Age", "Male", "Target_4Q_Score", "SBQ_1", "SBQ_2", "SBQ_3", "SBQ_4", "PCL_3", "PCL_2", "PCL_15",
              "PTCI_16", "PTCI_32", "PTCI_25", "Psych_Meds", "Psych_Hosp", "Has_Comorb", "Comorbidity_Count"]].copy()
    sub["PTSD_B"] = df[[f"PCL_{i}" for i in range(1, 6)]].sum(1)
    sub["PTSD_E"] = df[[f"PCL_{i}" for i in range(15, 21)]].sum(1)
    sub["PTCI_Self"] = df[[f"PTCI_{i}" for i in OFF_SELF]].sum(1)
    sub["n_routes"] = n_routes
    sub["group"] = grp
    sub.insert(0, "Row_ID", np.arange(len(y)) + 1)
    sub.insert(1, "Target_4Q", y)
    _csv(sub, "patient_route_membership.csv")
    log("\nMembership of the screen-positive patients across the 4 main exit rules (R1, R2, R5, R7):")
    log(pd.Series(n_routes[y == 1]).value_counts().sort_index().rename("n_screen_positives").to_string())
    log("\nNumber of main routes flagging each patient, by label:")
    log(pd.crosstab(pd.Series(n_routes, name="#routes flagging"), pd.Series(y, name="label(0=neg,1=pos)")).to_string())
    mean_cols = [c for c in sub.columns if c not in ("Row_ID", "Target_4Q", "group")]
    prof = sub.groupby("group").agg(n=("Row_ID", "size"), **{c: (c, "mean") for c in mean_cols}).round(1).reset_index()
    _csv(prof, "profiles_by_route_group.csv")
    log("\nMean profiles by route group:")
    log(prof.to_string())
    hard = sub[(sub.Target_4Q == 1) & (sub.n_routes == 0)]
    log("\nScreen-positive patients caught by NONE of the 4 main exit rules (with SBQ-R items):")
    log(hard[["Row_ID", "Target_4Q_Score", "SBQ_1", "SBQ_2", "SBQ_3", "SBQ_4", "PCL_3", "PCL_2", "PCL_15", "PTCI_16", "PTCI_32", "PTCI_25", "Psych_Meds", "Psych_Hosp", "Age"]].to_string(index=False))
    for a, b in [(R1, R2), (R1, R5), (R2, R5)]:
        onlyb = (y == 1) & rules[b] & ~rules[a]
        log(f"\nScreen-positive patients in [{b}] but NOT in [{a}] (n={int(onlyb.sum())}):")
        log(sub.loc[onlyb, ["Row_ID", "Target_4Q_Score", "PCL_3", "PTCI_32", "PTCI_16", "Psych_Meds", "PCL_2", "PCL_15", "Age"]].to_string(index=False))
    log("\nAge > 58 by label (crosstab):")
    log(pd.crosstab(pd.Series(df["Age"].values > 58, name="Age>58"), pd.Series(y, name="label(0=neg,1=pos)")).to_string())


README = """Step 7 - Route-overlap audit (do trees with different roots reach the same patients?)
All procedures and seeds are identical to Steps 3 and 5; only patient-level predictions are newly recorded.
Row_ID 1..80 = row order of dataset_for_transfer.csv (= data/processed/ptsd_pipeline_data.csv).

FILES
dataset_for_transfer.csv              full prepared 80 x 131 matrix
nested_fold_predictions.csv          [A] each outer-fold tree (Full 65 / 54 item / Raw+Cats) applied to all 80 patients
nested_fold_tree_summary.csv        [A] root, threshold, active features, held-out metrics of each fold tree
nested_fold_trees.txt                [A] the 15 fold trees
nested_fold_pairwise_agreement.csv  [A] agreement between the 5 fold trees of a model on the same patients
nested_fold_votes.csv                [A] how many of the 5 fold trees flag each patient
mc_iterations_*.csv                  [B] per-iteration root, 2nd/3rd split features, alpha, depth, test accuracy
mc_test_predictions_*.csv            [B] held-out prediction of every tree for every tested patient (long format)
mc_variants_summary.csv              [B] Acc/Bal/AUC/Depth0 per variant (compare to Step 5)
mc_level_stability_*.csv             [B] Level-1/2 feature counts (compare to the Step 5 audit)
mc_root_to_L2_transitions_*.csv      [B] joint root -> second-question table
mc_reproduction_check_vs_step5.csv   [B] root counts: shipped Step 5 vs re-run
mc_family_performance.csv            [B] held-out Acc/Sens/Spec per root family
mc_patient_catchrate_*.csv            [B] per-patient held-out positive-prediction rate per root family
mc_family_agreement.csv              [B] agreement between families on the same patient
mc_specific_patients.csv             [B] consistently missed positives / consistently false-flagged negatives
forced_root_trees.txt                [C] the 7 canonical forced-root trees
forced_root_predictions.csv          [C] the 7 doctors' labels for all 80 patients
forced_root_pairwise_overlap.csv     [C] pairwise agreement / kappa / Jaccard / correctness overlap
forced_root_votes.csv                [C] number of doctors flagging each patient
route_feature_spearman.csv           [D] correlation matrix of route features
route_pair_correlations.csv          [D] key cross-route correlations with p-values
route_feature_univariate_auc.csv     [D] univariate AUC of each route feature
joint_logistic_coefficients.csv      [D] joint unpenalised logistic model
joint_logistic_lr_drop_one.csv       [D] likelihood-ratio drop-one tests
interaction_tests.csv                [D] pairwise interaction ('AND-gate') tests
cv_incremental_auc.csv               [D] repeated 5x20 CV AUC of nested route sets
cv_incremental_auc_pairwise.csv      [D] paired fold-wise Wilcoxon comparisons
exit_rules.csv, exit_rule_cooccurrence.csv, exit_rule_jaccard.csv   [E]
patient_route_membership.csv         [E] every patient's route membership, group and SBQ-R items
profiles_by_route_group.csv          [E] mean clinical profile per route group
run_log.txt                           full console log
"""


def run_step7(df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    y = df["Target_4Q"].values.astype(int)
    cvs = get_cv_splitters()
    t0 = time.time()
    log(f"=== Step 7: Route-overlap audit (FULL_65, Target_4Q; n={len(y)}, {int(y.sum())} screen-positive) ===")
    log(f"QUICK mode: {QUICK}   | MC iterations per variant: {100 if QUICK else N_ITER_MC}")
    _csv(df, "dataset_for_transfer.csv")
    log(f"Prepared matrix saved for transfer: {df.shape[0]} rows x {df.shape[1]} cols")
    for name, fn in [
        ("A", lambda: part_a_nested_trees(df, y, cvs)),
        ("B", lambda: part_b_mc(df, y)),
        ("C", lambda: part_c_forced_root(df, y)),
        ("D1", lambda: part_d_constructs(df, y)),
        ("D2", lambda: part_d_cv_auc(df, y)),
        ("E", lambda: part_e_exit_rules(df, y)),
    ]:
        try:
            T0[0] = time.time()
            fn()
        except Exception:
            log(f"\n!!! PART {name} FAILED:\n{traceback.format_exc()}")
        save_log()
    (OUT_DIR / "README.txt").write_text(README, encoding="utf-8")
    log(f"\nAll Step 7 outputs saved to: {OUT_DIR}  (total time {time.time() - t0:.0f}s)")
    save_log()
    zip_path = OUT_ROOT / "step7_route_overlap_audit.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p_ in sorted(OUT_DIR.glob("*")):
            if p_.is_file():
                zf.write(p_, arcname=f"step7_route_overlap_audit/{p_.name}")
    log(f"Zip ready to send: {zip_path}")


if __name__ == "__main__":
    run_step7(prepare_dataset(save=True))
