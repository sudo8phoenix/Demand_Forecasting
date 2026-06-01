"""
shared_dataset_utils.py — Shared dataset loading for all model wrappers.

Centralises CSV / JSON / folder / GluonTS loading so that every wrapper
(Chronos-2, Lag-Llama, tabular, …) uses the same code and bug-fixes.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


# ── Column detection ──────────────────────────────────────────────────────────

# Common names for date/time columns (case-insensitive)
_DATE_NAMES = {"timestamp", "date", "datetime", "time", "ds", "date_time",
               "period", "month", "year", "day"}

# Common names for target columns in demand-forecasting datasets
_TARGET_NAMES = {"target", "value", "demand", "sales", "quantity", "y",
                 "consumption", "load", "volume", "count", "revenue",
                 "orders", "units", "amount"}


def detect_columns(df):
    """
    Auto-detect date, target, and feature columns from a DataFrame.

    Returns dict:
        date_col:     str | None   – the detected date/time column
        target_cols:  list[str]    – candidate target columns (numeric)
        feature_cols: list[str]    – remaining numeric columns
        all_cols:     list[str]    – every column name
    """
    all_cols = list(df.columns)

    # ── date column ───────────────────────────────────────────────────────
    date_col = None
    for col in all_cols:
        if col.lower().strip() in _DATE_NAMES:
            date_col = col
            break
    # Fallback: first datetime-typed column
    if date_col is None:
        for col in all_cols:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                date_col = col
                break

    # ── numeric columns ───────────────────────────────────────────────────
    numeric_cols = [c for c in all_cols
                    if c != date_col and pd.api.types.is_numeric_dtype(df[c])]

    # ── target columns (by common name) ───────────────────────────────────
    target_cols = [c for c in numeric_cols if c.lower().strip() in _TARGET_NAMES]

    # If no known target name, treat ALL numeric columns as potential targets
    if not target_cols:
        target_cols = numeric_cols

    feature_cols = [c for c in numeric_cols if c not in target_cols]

    return {
        "date_col": date_col,
        "target_cols": target_cols,
        "feature_cols": feature_cols,
        "all_cols": all_cols,
    }


# ── Safe period index ─────────────────────────────────────────────────────────

def make_period_index(entry, length, freq):
    """
    Build a PeriodIndex safely — works for both GluonTS Period starts
    and plain Timestamps from CSV loading.
    """
    start = entry["start"]
    if isinstance(start, pd.Period):
        return pd.period_range(start=start, periods=length)
    # Plain Timestamp — need the dataset freq
    return pd.period_range(start=start, periods=length, freq=freq)


# ── CSV loading ───────────────────────────────────────────────────────────────

def load_csv_dataset(path, target_col=None, date_col=None, max_series=None):
    """
    Load a CSV file as a GluonTS-compatible dataset.

    Parameters
    ----------
    path        : str – path to CSV file
    target_col  : str | None – user-specified target column; auto-detected if None
    date_col    : str | None – user-specified date column; auto-detected if None
    max_series  : int | None – cap on number of series (None = no cap)
    """
    from gluonts.dataset.common import ListDataset

    df = pd.read_csv(path, parse_dates=[0])
    info = detect_columns(df)

    # Use user-specified or auto-detected columns
    effective_date_col = date_col or info["date_col"]
    if effective_date_col and effective_date_col in df.columns:
        # Ensure it's parsed as datetime
        if not pd.api.types.is_datetime64_any_dtype(df[effective_date_col]):
            df[effective_date_col] = pd.to_datetime(df[effective_date_col], errors="coerce")
    else:
        # Try parsing the first column as date
        effective_date_col = df.columns[0]
        df[effective_date_col] = pd.to_datetime(df[effective_date_col], errors="coerce")

    # Determine target columns
    if target_col:
        if target_col not in df.columns:
            available = ", ".join(df.columns.tolist())
            raise ValueError(
                f"Specified target column '{target_col}' not found in CSV. "
                f"Available columns: {available}"
            )
        target_cols = [target_col]
    else:
        target_cols = info["target_cols"]

    if not target_cols:
        available = ", ".join(df.columns.tolist())
        raise ValueError(
            f"No numeric target columns detected in CSV. "
            f"Available columns: {available}\n"
            f"Specify the target column with --target_col <column_name>"
        )

    if max_series and len(target_cols) > max_series:
        print(f"  Capping at {max_series} series (of {len(target_cols)} total)")
        target_cols = target_cols[:max_series]

    # Infer frequency
    try:
        freq = pd.infer_freq(df[effective_date_col]) or "h"
    except Exception:
        freq = "h"

    # Normalise freq aliases
    freq_map = {"H": "h", "T": "min", "S": "s", "D": "D", "W": "W",
                "M": "ME", "MS": "MS", "min": "min"}
    freq = freq_map.get(freq, freq)

    start = df[effective_date_col].iloc[0]
    prediction_length = min(1024, max(1, len(df) // 10))

    train_entries, test_entries = [], []
    for col in target_cols:
        values = df[col].ffill().fillna(0).values.astype(np.float32)
        train_entries.append({
            "start": start,
            "target": values[:-prediction_length],
            "item_id": col,
        })
        test_entries.append({
            "start": start,
            "target": values,
            "item_id": col,
        })

    metadata = SimpleNamespace(
        freq=freq,
        prediction_length=prediction_length,
        feat_static_cat=[],
    )

    class DatasetObj:
        def __init__(self):
            self.train = ListDataset(train_entries, freq=freq)
            self.test = ListDataset(test_entries, freq=freq)
            self.metadata = metadata

    print(f"  Loaded CSV: {len(target_cols)} series, freq={freq}, "
          f"prediction_length={prediction_length}, rows={len(df)}")
    if target_col:
        print(f"  Target column: {target_col}")
    else:
        print(f"  Auto-detected target column(s): {', '.join(target_cols)}")

    return DatasetObj()


# ── JSON loading ──────────────────────────────────────────────────────────────

def load_json_dataset(path):
    """
    Load a JSON file as a GluonTS-compatible dataset.
    Expects a list of objects with 'target' and optional 'start', 'item_id', 'freq'.
    """
    import json
    from gluonts.dataset.common import ListDataset

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("JSON dataset must be a list of series objects")

    freq = data[0].get("freq", "D")
    prediction_length = data[0].get(
        "prediction_length",
        max(1, len(data[0].get("target", [])) // 10),
    )

    train_entries, test_entries = [], []
    for i, entry in enumerate(data):
        target = entry.get("target", [])
        start = entry.get("start", "2020-01-01")
        item_id = entry.get("item_id", f"series_{i}")
        pl = prediction_length
        train_entries.append({"start": start, "target": target[:-pl], "item_id": item_id})
        test_entries.append({"start": start, "target": target, "item_id": item_id})

    metadata = SimpleNamespace(
        freq=freq,
        prediction_length=prediction_length,
        feat_static_cat=[],
    )

    class DatasetObj:
        def __init__(self):
            self.train = ListDataset(train_entries, freq=freq)
            self.test = ListDataset(test_entries, freq=freq)
            self.metadata = metadata

    print(f"  Loaded JSON: {len(data)} series, freq={freq}, "
          f"prediction_length={prediction_length}")
    return DatasetObj()


# ── Folder loading ────────────────────────────────────────────────────────────

def load_folder_dataset(folder_path, target_col=None, date_col=None, max_series=500):
    """
    Load a multi-file dataset from a folder.

    Supports multiple layouts:
      1. M5-style Walmart: sales_train_evaluation.csv + calendar.csv
      2. Train/test split: train.csv + test.csv
      3. Single main CSV:  data.csv, dataset.csv, etc.
      4. Fallback: load the largest CSV found
    """
    from gluonts.dataset.common import ListDataset

    folder = Path(folder_path)
    files = {f.name.lower(): f for f in folder.glob("*.csv")}

    if not files:
        raise ValueError(f"No CSV files found in folder: {folder_path}")

    # ── Layout 1: M5 Walmart ─────────────────────────────────────────────
    if "sales_train_evaluation.csv" in files and "calendar.csv" in files:
        return _load_m5_dataset(folder, files, max_series)

    # ── Layout 2: Train/test split ───────────────────────────────────────
    if "train.csv" in files:
        print(f"  Detected train/test split layout in {folder_path}")
        train_path = str(files["train.csv"])
        test_path = str(files.get("test.csv", files["train.csv"]))

        train_ds = load_csv_dataset(train_path, target_col=target_col,
                                    date_col=date_col, max_series=max_series)

        if "test.csv" in files:
            test_ds = load_csv_dataset(test_path, target_col=target_col,
                                       date_col=date_col, max_series=max_series)
            # Replace test split
            train_ds_obj = train_ds
            class CombinedDatasetObj:
                def __init__(self):
                    self.train = train_ds_obj.train
                    self.test = test_ds.test
                    self.metadata = train_ds_obj.metadata
            return CombinedDatasetObj()

        return train_ds

    # ── Layout 3: Known main-file names ──────────────────────────────────
    main_names = ["data.csv", "dataset.csv", "demand.csv", "sales.csv",
                  "timeseries.csv", "time_series.csv", "forecast.csv"]
    for name in main_names:
        if name in files:
            print(f"  Loading main CSV: {files[name]}")
            return load_csv_dataset(str(files[name]), target_col=target_col,
                                    date_col=date_col, max_series=max_series)

    # ── Layout 4: Fallback — load the largest CSV ────────────────────────
    csv_files = sorted(folder.glob("*.csv"),
                       key=lambda f: f.stat().st_size, reverse=True)
    print(f"  No known layout detected, loading largest CSV: {csv_files[0].name}")
    return load_csv_dataset(str(csv_files[0]), target_col=target_col,
                            date_col=date_col, max_series=max_series)


def _load_m5_dataset(folder, files, max_series):
    """Handle M5-style Walmart layout."""
    from gluonts.dataset.common import ListDataset

    print(f"  Detected M5 Walmart layout in {folder}")
    sales = pd.read_csv(files["sales_train_evaluation.csv"])
    calendar = pd.read_csv(files["calendar.csv"], parse_dates=["date"])

    date_lookup = dict(zip(calendar["d"], calendar["date"]))
    day_cols = [c for c in sales.columns if c.startswith("d_") and c[2:].isdigit()]

    if max_series and len(sales) > max_series:
        print(f"  Capping at {max_series} series (of {len(sales)} total)")
        sales = sales.iloc[:max_series]

    freq = "D"
    prediction_length = 28  # standard M5 horizon
    start_date = date_lookup[day_cols[0]]

    train_entries, test_entries = [], []
    for _, row in sales.iterrows():
        values = row[day_cols].values.astype(np.float32)
        item_id = row.get("id", row.name)
        train_entries.append({
            "start": start_date,
            "target": values[:-prediction_length],
            "item_id": item_id,
        })
        test_entries.append({
            "start": start_date,
            "target": values,
            "item_id": item_id,
        })

    metadata = SimpleNamespace(
        freq=freq,
        prediction_length=prediction_length,
        feat_static_cat=[],
    )

    class DatasetObj:
        def __init__(self):
            self.train = ListDataset(train_entries, freq=freq)
            self.test = ListDataset(test_entries, freq=freq)
            self.metadata = metadata

    print(f"  Loaded M5: {len(train_entries)} series, freq={freq}, "
          f"prediction_length={prediction_length}")
    return DatasetObj()


# ── Universal entry point ─────────────────────────────────────────────────────

def load_dataset_universal(dataset_name, dataset_path=None, target_col=None,
                           date_col=None, max_series=None):
    """
    Load a dataset from a local file/folder or from GluonTS registry.

    Parameters
    ----------
    dataset_name  : str         – name of the dataset (or GluonTS built-in name)
    dataset_path  : str | None  – path to a local CSV, JSON, or folder
    target_col    : str | None  – user-specified target column name
    date_col      : str | None  – user-specified date column name
    max_series    : int | None  – cap on number of series for folder datasets

    Returns
    -------
    A GluonTS-compatible object with .train, .test, and .metadata attributes.
    """
    if dataset_path and os.path.exists(dataset_path):
        if os.path.isdir(dataset_path):
            return load_folder_dataset(dataset_path, target_col=target_col,
                                       date_col=date_col,
                                       max_series=max_series or 500)
        elif dataset_path.endswith(".csv"):
            return load_csv_dataset(dataset_path, target_col=target_col,
                                    date_col=date_col, max_series=max_series)
        elif dataset_path.endswith(".json"):
            return load_json_dataset(dataset_path)
        else:
            raise ValueError(
                f"Unsupported file type: {dataset_path}\n"
                f"Supported formats: .csv, .json, or a folder with CSV files."
            )

    print(f"  Trying GluonTS dataset repository for '{dataset_name}'...")
    from gluonts.dataset.repository.datasets import get_dataset
    return get_dataset(dataset_name)
