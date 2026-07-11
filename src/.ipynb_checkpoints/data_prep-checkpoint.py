"""
data_prep.py — Stage 2: data cleaning, feature engineering, leakage-safe
preprocessing and splitting for the Hospital Readmission pipeline.

Implement the functions below; they are imported by Data_Preparation.ipynb and by
src/train.py. Expected end state: a model frame of ~69,973 rows at ~9% positive, and a
stratified train/val/test split with the preprocessor fit on the TRAIN split only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from pathlib import Path
import config as cfg

ID_CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def load_raw():

    """
    Read the raw diabetic_data.csv file.

    Important:
    - '?' values are treated as missing values / NaN.
    - The project expects the file in data/diabetic_data.csv.
    """

    possible_paths = [
        Path(cfg.RAW_CSV),
        Path("data/diabetic_data.csv"),
        Path("diabetic_data.csv"),
        Path("/mnt/data/diabetic_data.csv"),
    ]

    raw_path = next((p for p in possible_paths if p.exists()), None)

    if raw_path is None:
        raise FileNotFoundError(
            "diabetic_data.csv not found. Place it inside the data/ folder."
        )

    df = pd.read_csv(raw_path, na_values=["?"], low_memory=False)
    return df

    raise NotImplementedError


def clean(df):
    """TODO (Stage 2.1): keep the FIRST encounter per patient (drop_duplicates('patient_nbr'))
    to prevent patient-level leakage; drop expired/hospice discharges
    (discharge_disposition_id in cfg.EXPIRED_HOSPICE_DISPOSITIONS); build the binary target
    cfg.TARGET = 1 if readmitted == '<30' else 0; drop the cfg.DROP_COLS that are present.
    Return the cleaned frame (~69,973 rows, ~9% positive)."""
    """
    Stage 2.1 — Data Cleaning

    Steps:
    1. Treat '?' as NaN if any remain.
    2. Keep first encounter per patient to prevent patient-level leakage.
    3. Remove expired/hospice discharge records.
    4. Create binary target:
       readmitted_30d = 1 if readmitted == '<30', else 0.
    5. Drop identifiers, high-missing columns, constant columns, and original readmitted column.
    """

    df = df.copy()

    # 2.1.1 — Invalid value treatment: convert '?' to NaN if still present
    df = df.replace("?", np.nan)

    # 2.1.2 — Keep first encounter per patient
    # This prevents the same patient from appearing in both train and test splits.
    if "patient_nbr" in df.columns:
        df = df.drop_duplicates(subset="patient_nbr", keep="first").copy()

    # 2.1.2 — Remove expired/hospice discharge records
    if "discharge_disposition_id" in df.columns:
        df = df[
            ~df["discharge_disposition_id"].isin(cfg.EXPIRED_HOSPICE_DISPOSITIONS)
        ].copy()

    # 2.1.3 — Create binary target
    df[cfg.TARGET] = (df["readmitted"] == "<30").astype(int)

    # Drop configured unusable columns
    drop_cols = [col for col in cfg.DROP_COLS if col in df.columns]

    # Drop original target source column to prevent direct target leakage
    if "readmitted" in df.columns:
        drop_cols.append("readmitted")

    df = df.drop(columns=drop_cols)

    return df
    raise NotImplementedError


def engineer_features(df):
    """TODO (Stage 2.2): group ICD9 diag_1/2/3 into clinical categories; map the age band to a
    numeric midpoint; service_utilization = number_outpatient + number_emergency + number_inpatient;
    num_med_changes = count of 'Up'/'Down' across cfg.MED_COLS; collapse high-cardinality
    medical_specialty to top-k + 'Other'. Return the engineered frame."""

    df = df.copy()

    # 1. ICD-9 diagnosis grouping for diag_1, diag_2, diag_3
    for col in ["diag_1", "diag_2", "diag_3"]:
        if col in df.columns:
            code = df[col].astype(str).str.strip()

            # Extract numeric part of ICD-9 code.
            # E-codes and V-codes will become NaN and later go to Other.
            numeric_code = pd.to_numeric(
                code.str.extract(r"(\d+\.?\d*)")[0],
                errors="coerce"
            )

            df[col] = np.select(
                [
                    numeric_code.between(390, 459) | (numeric_code == 785),
                    numeric_code.between(460, 519) | (numeric_code == 786),
                    numeric_code.between(250, 250.99),
                    numeric_code.between(800, 999)
                ],
                [
                    "Circulatory",
                    "Respiratory",
                    "Diabetes",
                    "Injury"
                ],
                default="Other"
            )

    # 2. Convert age band like [70-80) into midpoint 75
    if "age" in df.columns:
        age_bounds = df["age"].astype(str).str.extract(r"(\d+)-(\d+)")
        age_bounds = age_bounds.astype(float)
        df["age"] = age_bounds.mean(axis=1)

    # 3. Service utilization
    service_cols = ["number_outpatient", "number_emergency", "number_inpatient"]
    service_cols = [c for c in service_cols if c in df.columns]

    if len(service_cols) > 0:
        df["service_utilization"] = df[service_cols].fillna(0).sum(axis=1)

    # 4. Number of medication changes: count Up/Down across medication columns
    med_cols = [c for c in cfg.MED_COLS if c in df.columns]

    if len(med_cols) > 0:
        df["num_med_changes"] = df[med_cols].isin(["Up", "Down"]).sum(axis=1)

    # 5. Collapse high-cardinality medical_specialty into top-k + Other
    if "medical_specialty" in df.columns:
        top_k = 10
        top_specialties = (
            df["medical_specialty"]
            .dropna()
            .value_counts()
            .head(top_k)
            .index
        )

        df["medical_specialty"] = np.where(
            df["medical_specialty"].isin(top_specialties),
            df["medical_specialty"],
            "Other"
        )

    # Treat ID code columns as categorical, not numeric
    for col in ID_CODE_COLS:
        if col in df.columns:
            df[col] = df[col].astype("object")

    return df
    raise NotImplementedError


def get_feature_lists(df):    
    """TODO: return (numeric_cols, categorical_cols), excluding cfg.TARGET."""

    X = df.drop(columns=[cfg.TARGET], errors="ignore")

    numeric_cols = X.select_dtypes(include=["int64", "int32", "float64", "float32"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    return numeric_cols, categorical_cols
    raise NotImplementedError


def build_preprocessor(numeric, categorical):
    """TODO (Stage 2.3): return ONE ColumnTransformer — numeric: median SimpleImputer + StandardScaler;
    categorical: constant SimpleImputer + OneHotEncoder(handle_unknown='ignore'). Do NOT fit it here
    (it is fit on the TRAIN split only)."""    
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric),
            ("cat", categorical_transformer, categorical)
        ]
    )
    return preprocessor
    raise NotImplementedError


def get_model_frame():
    """TODO: return engineer_features(clean(load_raw()))."""
    raw = load_raw()
    cleaned = clean(raw)
    model_frame = engineer_features(cleaned)

    return model_frame
    raise NotImplementedError


def get_splits(df=None):
    """TODO (Stage 2.4): create a STRATIFIED train/val/test split using cfg.RANDOM_STATE,
    cfg.TEST_SIZE and cfg.VAL_SIZE (val taken from the train split). Return
    X_train, X_val, X_test, y_train, y_val, y_test. The class ratio must be preserved across splits;
    the preprocessor is fit on TRAIN only (in the notebook / train.py), never on the full data."""
    if df is None:
        df = get_model_frame()

    X = df.drop(columns=[cfg.TARGET])
    y = df[cfg.TARGET]

    # First split: train+val and test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=y
    )

    # Second split: train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=cfg.VAL_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=y_train_val
    )
    return X_train, X_val, X_test, y_train, y_val, y_test    
    raise NotImplementedError
