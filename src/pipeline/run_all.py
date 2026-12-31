"""Run the complete end-to-end Suicide Risk Assessment pipeline (Steps 1 to 5)."""

import pandas as pd

from .config import OUT_ROOT
from .step1_prepare_data import prepare_dataset
from .step2_replication_and_blocks import run_step2
from .step3_item_and_baseline_dts import run_step3
from .step4_feature_selection_mi import run_step4
from .step5_mc_pruning_audit import run_step5_mc_audit


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=== Step 1: Preparing & Validating Dataset ===")
    df = prepare_dataset(save=True)
    print(f"Loaded {df.shape[0]} participants, {df.shape[1]} processed columns.")

    s2 = run_step2(df)
    s3 = run_step3(df)
    s4 = run_step4(df)
    s5 = run_step5_mc_audit(df)
    # Master unified summary table across Steps 3, 4, and 5
    common_metrics = [
        "Acc_5F",
        "Bal_5F",
        "Sens_5F",
        "Spec_5F",
        "PPV_5F",
        "NPV_5F",
        "PR_AUC_5F",
        "AUC_5F",
        "Nested_5F",
    ]

    df3 = s3["summary"][["Model", "Target", "Cols"] + common_metrics].copy()
    df3.insert(0, "Stage", "Step 3: Trees & Items")

    df4 = (
        s4["summary"][["Model", "k"] + common_metrics]
        .rename(columns={"k": "Cols"})
        .copy()
    )
    df4.insert(1, "Target", "4Q")
    df4.insert(0, "Stage", "Step 4: MI Feature Selection")

    df5 = s5["summary"][["Model", "Cols"] + common_metrics].copy()
    df5.insert(1, "Target", "4Q")
    df5.insert(0, "Stage", "Step 5: RF & Top-Feature DTs")

    master = pd.concat([df3, df4, df5], ignore_index=True)
    master.to_csv(OUT_ROOT / "master_pipeline_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== MASTER PIPELINE SUMMARY SAVED ===", OUT_ROOT / "master_pipeline_summary.csv")
    print(master.to_string(index=False))


if __name__ == "__main__":
    main()
