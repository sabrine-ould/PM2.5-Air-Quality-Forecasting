
"""
Load and validate the professor-provided shared dataset and CV folds.

Section 6.1: Experimental reproducibility
Section 6.2: Cross-validation protocols

Important:
- Never regenerate the professor-provided folds.
- Never overwrite the original fold JSON files.
- Keep the final test period outside cross-validation.
- Apply fold indices to the complete development dataset.
"""

"""
Load and validate the professor-provided shared dataset and CV folds.

Section 6.1: Experimental reproducibility
Section 6.2: Cross-validation protocols

Never regenerate or overwrite professor-provided folds.
Final test remains outside cross-validation.
Fold indices apply to the complete development dataset.
"""

import json
import numpy as np
import pandas as pd

from src.config import SHARED_DATASET_PATH, SHARED_FOLD_PATHS, TARGET


# ============================================================
# 1. LOAD SHARED DATASET
# ============================================================

def load_shared_dataset():
    if not SHARED_DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {SHARED_DATASET_PATH}")

    data = pd.read_csv(SHARED_DATASET_PATH)

    required = ["date", "set", "id", TARGET]
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["date"] = pd.to_datetime(data["date"], errors="coerce")

    if data["date"].isna().any():
        raise ValueError("Invalid dates found.")

    if data[TARGET].isna().any():
        raise ValueError(f"Missing values in target '{TARGET}'.")

    print("\nSHARED DATASET LOADED")
    print("Shape:", data.shape)
    print("Target:", TARGET)
    print("Stations:", data["id"].nunique())
    print("Date range:", data["date"].min(), "to", data["date"].max())

    return data


# ============================================================
# 2. PREPARE DEVELOPMENT AND TEST DATA
# ============================================================

def prepare_development_test(data):
    data = data.copy()

    if not data["date"].is_monotonic_increasing:
        raise ValueError("Dataset must remain sorted by date.")

    allowed = {"training", "validation", "test"}
    actual = set(data["set"].dropna().unique())

    if actual != allowed:
        raise ValueError(f"Expected {allowed}, found {actual}.")

# remove test set from our training data
    development = data[
        data["set"].isin(["training", "validation"])
    ].reset_index(drop=True)

    test = data[
        data["set"] == "test"
    ].reset_index(drop=True)

    if development.empty or test.empty:
        raise ValueError("Development or test dataset is empty.")

    if development["date"].max() >= test["date"].min():
        raise ValueError("Development and test periods overlap.")

    print("\nDEVELOPMENT / TEST SPLIT")
    print("Development:", development.shape)
    print("Final test:", test.shape)
    print("Development dates:", development["date"].min(), "to", development["date"].max())
    print("Test dates:", test["date"].min(), "to", test["date"].max())
    print("Development stations:", development["id"].nunique())
    print("Test stations:", test["id"].nunique())
    print("Original distribution:", data["set"].value_counts().to_dict())
    print("Final test is excluded from cross-validation.")

    return development, test


# ============================================================
# 3. EXTRACT FOLD RECORDS
# ============================================================

def extract_fold_records(content):
    """Find one unique fold collection in the JSON structure."""

    candidates = []

    def is_fold_collection(obj):
        return (
            isinstance(obj, list)
            and len(obj) > 0
            and all(
                isinstance(x, dict)
                and "train_indices" in x
                and "validation_indices" in x
                for x in obj
            )
        )

    def search(obj):
        if isinstance(obj, dict):
            folds = obj.get("folds")

            if is_fold_collection(folds):
                candidates.append(folds)
                return

            for value in obj.values():
                if isinstance(value, (dict, list)):
                    search(value)

        elif isinstance(obj, list):
            if is_fold_collection(obj):
                candidates.append(obj)
                return

            for item in obj:
                if isinstance(item, (dict, list)):
                    search(item)

    search(content)

    if len(candidates) != 1:
        raise ValueError(
            "Expected exactly one valid fold collection, "
            f"found {len(candidates)}."
        )

    return candidates[0]


# ============================================================
# 4. LOAD AND VALIDATE ONE PROTOCOL
# ============================================================

def load_protocol_folds(protocol, development):
    if protocol not in SHARED_FOLD_PATHS:
        raise ValueError(f"Unknown protocol: {protocol}")

    fold_file = SHARED_FOLD_PATHS[protocol]

    if not fold_file.exists():
        raise FileNotFoundError(f"Fold file not found: {fold_file}")

    # Read-only: never modify the original JSON.
    with open(fold_file, "r", encoding="utf-8") as file:
        records = extract_fold_records(json.load(file))

    if len(records) != 5:
        raise ValueError(f"{protocol} must contain 5 folds, found {len(records)}.")

    all_folds = []
    size = len(development)

    print(f"\n{protocol.upper()} FOLDS")
    print("Fold file:", fold_file)
    print("Number of folds:", len(records))

    for number, record in enumerate(records, start=1):
        train_idx = np.asarray(record["train_indices"], dtype=int)
        val_idx = np.asarray(record["validation_indices"], dtype=int)

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"Fold {number} contains an empty partition.")

        if (
            np.any(train_idx < 0) or np.any(val_idx < 0)
            or np.any(train_idx >= size) or np.any(val_idx >= size)
        ):
            raise ValueError(f"Fold {number} contains out-of-range indices.")

        if (
            len(np.unique(train_idx)) != len(train_idx)
            or len(np.unique(val_idx)) != len(val_idx)
        ):
            raise ValueError(f"Fold {number} contains duplicate indices.")

        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError(f"Fold {number} has overlapping indices.")

        if protocol == "temporal":
            train_dates = development.iloc[train_idx]["date"]
            val_dates = development.iloc[val_idx]["date"]

            if train_dates.max() + pd.Timedelta(days=1) > val_dates.min():
                raise ValueError(f"Temporal order violated in fold {number}.")

        if protocol == "spatial":
            train_stations = set(development.iloc[train_idx]["id"].unique())
            val_stations = set(development.iloc[val_idx]["id"].unique())

            if not train_stations.isdisjoint(val_stations):
                raise ValueError(f"Station overlap in spatial fold {number}.")

        all_folds.append((train_idx, val_idx))

        print(f"Fold {number}: train={len(train_idx)}, validation={len(val_idx)}")

    return all_folds


# ============================================================
# 5. LOAD ALL PROTOCOLS
# ============================================================

def load_all_folds(development):
    protocols = ["temporal", "spatial", "standard"]

    return {
        protocol: load_protocol_folds(protocol, development)
        for protocol in protocols
    }


# ============================================================
# 6. MAIN VALIDATION LOADER
# ============================================================

def run_validation():
    print("\n" + "=" * 60)
    print("G14 — SHARED DATASET AND VALIDATION FOLDS")
    print("=" * 60)

    data = load_shared_dataset()
    development, test = prepare_development_test(data)
    all_folds = load_all_folds(development)

    print("\nVALIDATION DATA LOADED SUCCESSFULLY")
    print("Development rows:", len(development))
    print("Final test rows:", len(test))

    for protocol, folds in all_folds.items():
        print(f"{protocol.upper()} folds:", len(folds))

    print("Original fold JSON files were not modified.")

    return development, all_folds


# ============================================================
# 7. TEST
# ============================================================

if __name__ == "__main__":
    development, all_folds = run_validation()
