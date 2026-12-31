"""Step 1: Unified data loading, validation, dual-branch PTCI scoring, and feature engineering."""

import numpy as np
import pandas as pd

from .config import (
    ARTICLE_MEAN_CHECKS,
    CLASSIFICATION_CUTOFF,
    DATA_PROCESSED_DIR,
    DATA_RAW,
)

PCL_MAP = {"اصلا": 0, "کمی": 1, "تاحدودی": 2, "زیاد": 3, "خیلی زیاد": 4}
PTCI_MAP_0_6 = {
    "کاملا مخالفم": 0,
    "مخالفم": 1,
    "تقریبا مخالفم": 2,
    "نمی دانم": 3,
    "نمیدانم": 3,
    "تقریبا موافقم": 4,
    "موافقم": 5,
    "کاملا موافقم": 6,
}
EDU_MAP = {
    "فاقد تحصیلات": 0,
    "زیر سیکل": 1,
    "سیکل": 2,
    "دیپلم": 3,
    "کارشناسی": 4,
    "کارشناسی ارشد": 5,
    "دکتری": 6,
}
INCOME_MAP = {
    "زیر 5 میلیون تومان": 1,
    "بین 5 تا 10 میلیون تومان": 2,
    "بین 10 تا 15 میلیون تومان": 3,
    "بین 15 تا 20 میلیون تومان": 4,
    "بین 20 تا 30 میلیون تومان": 5,
    "بین 30 تا 50 میلیون تومان": 6,
    "بالای 50 میلیون تومان": 7,
}

# Article/Thesis (erroneous) 33-item PTCI grouping + item 1 wrongly reversed
PTCI_THESIS_SELF = [2, 3, 4, 5, 6, 9, 12, 14, 16, 17, 20, 21, 24, 25, 26, 28, 29, 30, 33]
PTCI_THESIS_WORLD = [7, 8, 10, 11, 18, 23, 27]
PTCI_THESIS_BLAME = [1, 15, 19, 22, 31]  # item 1 reversed, items 13 and 32 dropped

# Official (corrected) 33-item PTCI grouping (no reversed items)
PTCI_OFFICIAL_BLAME = [1, 14, 18, 21, 30]
PTCI_OFFICIAL_WORLD = [7, 8, 10, 11, 17, 22, 26]
PTCI_OFFICIAL_SELF = [
    i for i in range(1, 34) if i not in PTCI_OFFICIAL_BLAME and i not in PTCI_OFFICIAL_WORLD
]


def _clean_text(val):
    if pd.isna(val):
        return val
    s = str(val).strip()
    persian_digits = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    s = s.translate(persian_digits)
    s = s.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")
    while "  " in s:
        s = s.replace("  ", " ")
    return s.strip()


def _map_sbq1(val) -> int:
    s = _clean_text(val)
    if s.startswith("4"):
        return 4
    if s.startswith("3"):
        return 3
    if s.startswith("2"):
        return 2
    if s.startswith("1") or s == "هرگز":
        return 1
    raise ValueError(f"Unrecognized SBQ-R item 1 value: {val}")


def _map_sbq2(val) -> int:
    s = _clean_text(val)
    if "هرگز" in s or s.startswith("1"):
        return 1
    if "به ندرت" in s or s.startswith("2"):
        return 2
    if "گاهی" in s or s.startswith("3"):
        return 3
    if "اغلب" in s or s.startswith("4"):
        return 4
    if "خیلی زیاد" in s or s.startswith("5"):
        return 5
    raise ValueError(f"Unrecognized SBQ-R item 2 value: {val}")


def _map_sbq3(val) -> int:
    s = _clean_text(val)
    if s.startswith("خیر") or s.startswith("1"):
        return 1
    if "بیش از یک بار" in s or s.startswith("3"):
        return 3
    if s.startswith("2") or "یک بار" in s:
        return 2
    raise ValueError(f"Unrecognized SBQ-R item 3 value: {val}")


def _map_sbq4(val) -> int:
    s = _clean_text(val)
    if "هرگز" in s:
        return 0
    if "خیلی بعید" in s:
        return 1
    if "کمی بعید" in s:
        return 3
    if "بعید" in s:
        return 2
    if "کمی احتمال" in s:
        return 4
    if "خیلی احتمال" in s:
        return 6
    if "احتمال دارد" in s:
        return 5
    raise ValueError(f"Unrecognized SBQ-R item 4 value: {val}")


def prepare_dataset(save: bool = True) -> pd.DataFrame:
    """Load raw Excel dataset, encode all variables cleanly, and validate both PTCI branches."""
    raw = pd.read_excel(DATA_RAW, sheet_name="Results")
    # Valid data rows are rows where SBQ-R columns (indices 67..70) are non-null (N=80)
    df_raw = raw.loc[raw.iloc[:, 67:71].notna().all(axis=1)].copy().reset_index(drop=True)
    for col in df_raw.columns:
        if df_raw[col].dtype == object or str(df_raw[col].dtype) == "str":
            df_raw[col] = df_raw[col].apply(_clean_text)

    df_raw["شغل"] = df_raw["شغل"].replace({"استاد کار": "استادکار", "کارگرغیر ماهر": "کارگر غیر ماهر"})
    df_raw["همبودی"] = df_raw["همبودی"].replace({"ندراد": "ندارد", "خلقی-اعتیاد": "اعتیاد-خلقی"})

    assert len(df_raw) == 80, f"Expected 80 participants, got {len(df_raw)}"

    out = {}

    # 1. Demographics & Clinical History (11 ordinal/binary + full 80/80 categorical indicators)
    out["Male"] = (df_raw.iloc[:, 0] == "مرد").astype(int)
    out["Age"] = df_raw.iloc[:, 1].astype(int)
    out["Education_Ord"] = df_raw.iloc[:, 2].map(EDU_MAP).astype(int)

    job_col = df_raw.iloc[:, 3]
    out["Unemployed"] = (job_col == "بیکار").astype(int)
    out["Employed_Gov"] = (job_col == "کارمند").astype(int)
    out["Job_Ord"] = np.where(out["Unemployed"] == 1, 0, np.where(out["Employed_Gov"] == 1, 2, 1))

    out["Job_Unemployed"] = (job_col == "بیکار").astype(int)
    out["Job_Employee"] = (job_col == "کارمند").astype(int)
    out["Job_Master"] = (job_col == "استادکار").astype(int)
    out["Job_Worker_Other"] = job_col.isin(["کارگر غیر ماهر", "مغازه دار", "کشاورز", "نیمه متخصص"]).astype(int)

    mar_col = df_raw.iloc[:, 4]
    out["Married"] = (mar_col == "متاهل").astype(int)
    out["Single"] = (mar_col == "مجرد").astype(int)
    out["Divorced"] = (mar_col == "مطلقه").astype(int)
    out["Marital_Ord"] = np.where(out["Married"] == 1, 1, np.where(out["Divorced"] == 1, 2, 0))

    out["Mar_Married"] = (mar_col == "متاهل").astype(int)
    out["Mar_Single"] = (mar_col == "مجرد").astype(int)
    out["Mar_Divorced"] = (mar_col == "مطلقه").astype(int)
    out["Mar_Other"] = (mar_col == "سایر").astype(int)

    out["Children"] = df_raw.iloc[:, 5].astype(int)
    out["Own_Home"] = (df_raw.iloc[:, 6] == "منزل شخصی").astype(int)
    out["Insured"] = (df_raw.iloc[:, 7] == "بله").astype(int)
    out["Income_Ord"] = df_raw.iloc[:, 8].map(INCOME_MAP).astype(int)
    out["Psych_Meds"] = (df_raw.iloc[:, 9] == "بله").astype(int)
    out["Psych_Hosp"] = (df_raw.iloc[:, 10] == "بله").astype(int)

    # 2. Trauma type & event descriptors
    trauma_col = df_raw.iloc[:, 11]
    ev_col = df_raw.iloc[:, 12].fillna("")
    out["War_Trauma"] = (trauma_col == "جنگ").astype(int)
    out["Trauma_War"] = (trauma_col == "جنگ").astype(int)
    out["Trauma_Interpersonal"] = (trauma_col == "میان فردی").astype(int)
    out["Ev_SexualAssault"] = ev_col.str.contains("تجاوز").astype(int)
    out["Ev_DomesticViol"] = ev_col.str.contains("خشونت خانگی").astype(int)
    out["Ev_DeathWitness"] = ev_col.str.contains("مشاهده مرگ").astype(int)
    out["Trauma_DomViol"] = out["Ev_DomesticViol"]
    out["Trauma_Sexual"] = out["Ev_SexualAssault"]
    out["Trauma_DeathWit"] = out["Ev_DeathWitness"]

    out = pd.DataFrame(out, index=df_raw.index)

    # Validate 80/80 mutually exclusive categorical coverage
    for fam_cols in [
        ["Mar_Married", "Mar_Single", "Mar_Divorced", "Mar_Other"],
        ["Job_Unemployed", "Job_Employee", "Job_Master", "Job_Worker_Other"],
        ["Trauma_War", "Trauma_Interpersonal"],
    ]:
        assert (out[fam_cols].sum(axis=1) == 1).all(), f"Incomplete coverage in {fam_cols}"

    # 3. PCL-5 (columns 14..33 -> 20 items, 0..4)
    for i in range(1, 21):
        out[f"PCL_{i}"] = df_raw.iloc[:, 13 + i].map(PCL_MAP).astype(int)

    out["PTSD_B"] = out[[f"PCL_{i}" for i in range(1, 6)]].sum(axis=1)
    out["PTSD_C"] = out[["PCL_6", "PCL_7"]].sum(axis=1)
    out["PTSD_D"] = out[[f"PCL_{i}" for i in range(8, 15)]].sum(axis=1)
    out["PTSD_E"] = out[[f"PCL_{i}" for i in range(15, 21)]].sum(axis=1)
    out["PTSD_Total"] = out["PTSD_B"] + out["PTSD_C"] + out["PTSD_D"] + out["PTSD_E"]

    out["PCL_B_Norm"] = out["PTSD_B"] / 20.0
    out["PCL_C_Norm"] = out["PTSD_C"] / 8.0
    out["PCL_D_Norm"] = out["PTSD_D"] / 28.0
    out["PCL_E_Norm"] = out["PTSD_E"] / 24.0
    out["PCL_Total_Norm"] = out["PTSD_Total"] / 80.0

    # 4. PTCI (columns 34..66 -> 33 items)
    ptci_0_6 = pd.DataFrame(index=df_raw.index)
    for i in range(1, 34):
        vals_0_6 = df_raw.iloc[:, 33 + i].map(PTCI_MAP_0_6).astype(int)
        ptci_0_6[f"PTCI_{i}"] = vals_0_6
        out[f"PTCI_{i}"] = vals_0_6 + 1  # 1..7 Likert scale for item-level models

    # Branch A: Erroneous Article/Thesis PTCI scoring (0..6 sum + item 1 reversed + items 13,32 dropped)
    out["PTCI_Self_Thesis"] = ptci_0_6[[f"PTCI_{i}" for i in PTCI_THESIS_SELF]].sum(axis=1)
    out["PTCI_World_Thesis"] = ptci_0_6[[f"PTCI_{i}" for i in PTCI_THESIS_WORLD]].sum(axis=1)
    blame_thesis_cols = []
    for i in PTCI_THESIS_BLAME:
        if i == 1:
            ptci_0_6["PTCI_1_ThesisRev"] = 6 - ptci_0_6["PTCI_1"]
            blame_thesis_cols.append("PTCI_1_ThesisRev")
        else:
            blame_thesis_cols.append(f"PTCI_{i}")
    out["PTCI_Self_blame_Thesis"] = ptci_0_6[blame_thesis_cols].sum(axis=1)
    out["PTCI_Total_Thesis"] = (
        out["PTCI_Self_Thesis"] + out["PTCI_World_Thesis"] + out["PTCI_Self_blame_Thesis"]
    )

    # Verify exact match with BMC Psychology (2026) Table 1 means
    for col, expected_mean in ARTICLE_MEAN_CHECKS.items():
        actual_mean = round(float(out[col].mean()), 2)
        assert abs(actual_mean - expected_mean) <= 0.01, (
            f"Article mean mismatch for {col}: expected {expected_mean}, got {actual_mean}"
        )

    # Branch B: Official Corrected 33-item PTCI scoring (0..6 sum, no reversed items)
    out["PTCI_Self_Official"] = ptci_0_6[[f"PTCI_{i}" for i in PTCI_OFFICIAL_SELF]].sum(axis=1)
    out["PTCI_World_Official"] = ptci_0_6[[f"PTCI_{i}" for i in PTCI_OFFICIAL_WORLD]].sum(axis=1)
    out["PTCI_Self_blame_Official"] = ptci_0_6[[f"PTCI_{i}" for i in PTCI_OFFICIAL_BLAME]].sum(axis=1)
    out["PTCI_Total_Official"] = (
        out["PTCI_Self_Official"] + out["PTCI_World_Official"] + out["PTCI_Self_blame_Official"]
    )

    # Normalized [0, 1] official PTCI subscales for ML models
    out["PTCI_Self_Norm"] = out["PTCI_Self_Official"] / (len(PTCI_OFFICIAL_SELF) * 6.0)
    out["PTCI_World_Norm"] = out["PTCI_World_Official"] / (len(PTCI_OFFICIAL_WORLD) * 6.0)
    out["PTCI_Blame_Norm"] = out["PTCI_Self_blame_Official"] / (len(PTCI_OFFICIAL_BLAME) * 6.0)
    out["PTCI_Total_Norm"] = out["PTCI_Total_Official"] / (33.0 * 6.0)

    # 5. Comorbidity (col 71)
    com_col = df_raw.iloc[:, 71].fillna("ندارد")
    out["Has_Comorb"] = (com_col != "ندارد").astype(int)
    out["Comorb_Mood"] = com_col.str.contains("خلقی").astype(int)
    out["Comorb_Anxiety"] = com_col.str.contains("اضطرابی").astype(int)
    out["Comorb_Addiction"] = com_col.str.contains("اعتیاد").astype(int)
    out["Comorbidity_Count"] = out["Comorb_Mood"] + out["Comorb_Anxiety"] + out["Comorb_Addiction"]

    # 6. SBQ-R (columns 67..70) and targets
    out["SBQ_1"] = df_raw.iloc[:, 67].apply(_map_sbq1).astype(int)
    out["SBQ_2"] = df_raw.iloc[:, 68].apply(_map_sbq2).astype(int)
    out["SBQ_3"] = df_raw.iloc[:, 69].apply(_map_sbq3).astype(int)
    out["SBQ_4"] = df_raw.iloc[:, 70].apply(_map_sbq4).astype(int)

    out["SBQ_Q1_Attempt"] = (out["SBQ_1"] == 4).astype(int)
    out["Target_3Q_Score"] = out["SBQ_2"] + out["SBQ_3"] + out["SBQ_4"]
    out["Target_3Q"] = (out["Target_3Q_Score"] >= CLASSIFICATION_CUTOFF).astype(int)
    out["Target_4Q_Score"] = out["SBQ_1"] + out["SBQ_2"] + out["SBQ_3"] + out["SBQ_4"]
    out["Target_4Q"] = (out["Target_4Q_Score"] >= CLASSIFICATION_CUTOFF).astype(int)

    # 7. Engineered features (Core-5 & Eng-19)
    out["Chronicity_Index"] = out["Psych_Meds"] + out["Psych_Hosp"]
    out["Intrusion_x_NegSelf"] = out["PCL_B_Norm"] * out["PTCI_Self_Norm"]
    out["Intrusion_x_PTCITot"] = out["PCL_B_Norm"] * out["PTCI_Total_Norm"]
    out["Intrusion_x_NegSelf_x_Meds"] = out["Intrusion_x_NegSelf"] * out["Psych_Meds"]
    out["Intrusion_x_NegSelf_x_Chron"] = out["Intrusion_x_NegSelf"] * out["Chronicity_Index"]
    out["Self_to_World_Ratio"] = out["PTCI_Self_Norm"] / (out["PTCI_World_Norm"] + 1e-4)
    out["Intrusion_Avoid_Ratio"] = out["PCL_B_Norm"] / (out["PCL_C_Norm"] + 1e-4)
    out["PCL_B_minus_C"] = out["PCL_B_Norm"] - out["PCL_C_Norm"]
    out["PTCI_Self_minus_Blame"] = out["PTCI_Self_Norm"] - out["PTCI_Blame_Norm"]

    assert out.isna().sum().sum() == 0, "Unexpected missing values in processed dataframe!"

    if save:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(DATA_PROCESSED_DIR / "ptsd_pipeline_data.csv", index=False, encoding="utf-8-sig")

    return out


if __name__ == "__main__":
    df = prepare_dataset(save=True)
    print(f"Prepared dataset: {df.shape[0]} rows x {df.shape[1]} cols")
    print(f"3Q target (>=8): {df['Target_3Q'].sum()} high-risk / {(1 - df['Target_3Q']).sum()} low-risk")
    print(f"4Q target (>=8): {df['Target_4Q'].sum()} high-risk / {(1 - df['Target_4Q']).sum()} low-risk")
    print("PTCI Thesis means:", {k: round(float(df[k].mean()), 2) for k in ARTICLE_MEAN_CHECKS})
    print(
        "PTCI Official means:",
        {
            k: round(float(df[k].mean()), 2)
            for k in ("PTCI_Self_Official", "PTCI_World_Official", "PTCI_Self_blame_Official", "PTCI_Total_Official")
        },
    )
