from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

try:
    import joblib
except ImportError:
    joblib = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_squared_error
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
except ImportError:
    ColumnTransformer = None
    HistGradientBoostingRegressor = None
    RandomForestRegressor = None
    SimpleImputer = None
    mean_squared_error = None
    Pipeline = None
    OneHotEncoder = None


sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def require_dependency(name: str, module: Any) -> Any:
    if module is None:
        fail(f"Missing Python dependency: {name}")
    return module

BASE_BUNDLE_FILES = {
    "calendar.csv",
    "sell_prices.csv",
}
M5_FILE_ALIASES = {
    "calendar.csv": ("calendar.csv", "calendar_subset.csv"),
    "sell_prices.csv": ("sell_prices.csv", "sell_prices_subset.csv"),
    "sales_train_validation.csv": ("sales_train_validation.csv", "sales_train_validation_subset.csv"),
    "sales_train_evaluation.csv": ("sales_train_evaluation.csv", "sales_train_evaluation_subset.csv"),
}
TARGET_COLUMN = "sales"
EXCLUDED_COLUMNS = ["sales", "date", "d", "id"]
CATEGORICAL_COLUMNS = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "weekday",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
]
REQUIRED_FEATURES = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "d_int",
    "wm_yr_wk",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
    "sell_price",
    "sell_price_missing",
    "day",
    "week",
    "quarter",
    "is_weekend",
    "is_event",
    "snap",
    "lag_7",
    "lag_14",
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_56",
    "rmean_28_7",
    "rstd_28_7",
    "rmean_28_28",
    "rstd_28_28",
    "rmean_28_56",
    "rstd_28_56",
    "rmean_56_28",
    "rstd_56_28",
    "last_28_zero_ratio",
    "price_max",
    "price_min",
    "price_mean",
    "price_norm",
    "price_momentum",
]

def log(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, **fields}, sort_keys=True, default=str))


def fail(message: str) -> None:
    raise RuntimeError(message)


def safe_name(value: str) -> str:
    safe = "".join(ch for ch in str(value).strip() if ch.isalnum() or ch in {"-", "_"}).strip("-_")
    return safe[:120] or "m5"


def default_run_id() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def run_dir(args: argparse.Namespace) -> Path:
    return Path(args.work_dir).resolve() / safe_name(args.run_id)


def paths(args: argparse.Namespace) -> dict[str, Path]:
    base = run_dir(args)
    return {
        "base": base,
        "raw": base / "raw",
        "transform": base / "transform",
        "loaded": base / "loaded",
        "artifact": base / "artifact",
    }


def run_artifact_dir(args: argparse.Namespace) -> Path:
    return paths(args)["artifact"]


def read_artifact_metadata(artifact_dir: Path) -> dict[str, Any]:
    metadata = read_json(artifact_dir / "metadata.json", {})
    model_metadata = read_json(artifact_dir / "model_metadata.json", {})
    combined: dict[str, Any] = {}
    if isinstance(metadata, dict):
        combined.update(metadata)
    if isinstance(model_metadata, dict):
        combined.update({k: v for k, v in model_metadata.items() if k not in combined})
    return combined


def coerce_feature_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, pd.Index):
        return [str(item).strip() for item in value.tolist() if str(item).strip()]
    return []


def first_available_feature_list(*candidates: Any) -> list[str]:
    for candidate in candidates:
        feature_list = coerce_feature_list(candidate)
        if feature_list:
            return feature_list
    return []


def select_model_feature_list(bundle: Any, model: Any, metadata: dict[str, Any]) -> list[str]:
    bundle_features = []
    if isinstance(bundle, dict):
        bundle_features = first_available_feature_list(
            bundle.get("feature_list"),
            bundle.get("features"),
            bundle.get("metadata", {}).get("feature_list") if isinstance(bundle.get("metadata"), dict) else None,
        )
    metadata_features = first_available_feature_list(
        metadata.get("feature_list"),
        metadata.get("features"),
        metadata.get("model_metadata", {}).get("feature_list") if isinstance(metadata.get("model_metadata"), dict) else None,
    )
    estimator_features = first_available_feature_list(getattr(model, "feature_names_in_", None))
    canonical_features = list(REQUIRED_FEATURES)
    feature_list = bundle_features or metadata_features or estimator_features or canonical_features
    if not feature_list:
        fail("Could not determine feature list for selected model artifact.")
    return feature_list


def select_model_categorical_columns(bundle: Any, metadata: dict[str, Any], feature_list: list[str]) -> list[str]:
    bundle_cats = []
    if isinstance(bundle, dict):
        bundle_cats = first_available_feature_list(
            bundle.get("categorical_columns"),
            bundle.get("metadata", {}).get("categorical_columns") if isinstance(bundle.get("metadata"), dict) else None,
        )
    metadata_cats = first_available_feature_list(
        metadata.get("categorical_columns"),
        metadata.get("model_metadata", {}).get("categorical_columns") if isinstance(metadata.get("model_metadata"), dict) else None,
    )
    categorical_columns = bundle_cats or metadata_cats or [col for col in feature_list if col in CATEGORICAL_COLUMNS]
    return [col for col in categorical_columns if col in feature_list]


def align_prediction_frame_for_model(
    X: pd.DataFrame,
    model: Any,
    bundle: Any,
    metadata: dict[str, Any],
    feature_list: list[str],
) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        return X

    cat_cols = select_model_categorical_columns(bundle, metadata, feature_list)
    if not cat_cols:
        return X

    aligned = X.copy()
    booster = getattr(model, "_Booster", None)
    pandas_categorical = getattr(booster, "pandas_categorical", None) if booster is not None else None

    if pandas_categorical is not None:
        if len(cat_cols) != len(pandas_categorical):
            fail(
                "Selected model artifact expects a different categorical feature layout than the current dataset. "
                f"Model categories: {len(pandas_categorical)}. Dataset categories: {len(cat_cols)}."
            )
        for col, categories in zip(cat_cols, pandas_categorical):
            if col not in aligned.columns:
                fail(f"Selected model is missing required categorical feature column: {col}")
            aligned[col] = pd.Categorical(aligned[col], categories=list(categories))
        return aligned

    for col in cat_cols:
        if col in aligned.columns and not pd.api.types.is_categorical_dtype(aligned[col]):
            aligned[col] = aligned[col].astype("category")
    return aligned


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def bundle_files(bundle_dir: Path) -> set[str]:
    if not bundle_dir.exists():
        fail(f"M5 bundle path does not exist: {bundle_dir}")
    if not bundle_dir.is_dir():
        fail(f"M5 bundle path must be a directory containing CSV files: {bundle_dir}")
    return {p.name for p in bundle_dir.iterdir() if p.is_file()}


def resolve_bundle_layout(bundle_dir: Path) -> dict[str, str]:
    found = bundle_files(bundle_dir)

    def pick(label: str, candidates: tuple[str, ...]) -> str:
        for candidate in candidates:
            if candidate in found:
                return candidate
        fail(f"Invalid M5 bundle; missing required file(s) for {label}: {', '.join(candidates)}")

    calendar_file = pick("calendar", M5_FILE_ALIASES["calendar.csv"])
    sell_prices_file = pick("sell_prices", M5_FILE_ALIASES["sell_prices.csv"])
    sales_file = pick(
        "sales history",
        M5_FILE_ALIASES["sales_train_evaluation.csv"] + M5_FILE_ALIASES["sales_train_validation.csv"],
    )
    canonical_sales_file = "sales_train_evaluation.csv" if "evaluation" in sales_file else "sales_train_validation.csv"

    return {
        "calendar_file": calendar_file,
        "sell_prices_file": sell_prices_file,
        "sales_file": sales_file,
        "canonical_sales_file": canonical_sales_file,
    }


def validate_bundle_dir(bundle_dir: Path) -> str:
    layout = resolve_bundle_layout(bundle_dir)
    log(
        "m5_validate_bundle_ok",
        bundle_dir=str(bundle_dir),
        sales_file=layout["canonical_sales_file"],
        source_files=sorted([layout["calendar_file"], layout["sell_prices_file"], layout["sales_file"]]),
    )
    return layout["canonical_sales_file"]


def extract(args: argparse.Namespace) -> None:
    src = Path(args.bundle_dir).resolve()
    layout = resolve_bundle_layout(src)
    raw = paths(args)["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    copy_map = {
        layout["calendar_file"]: "calendar.csv",
        layout["sell_prices_file"]: "sell_prices.csv",
        layout["sales_file"]: layout["canonical_sales_file"],
    }
    for source_name, target_name in sorted(copy_map.items(), key=lambda item: item[1]):
        shutil.copy2(src / source_name, raw / target_name)
    write_json(paths(args)["base"] / "extract_metadata.json", {
        "source_bundle": str(src),
        "run_id": args.run_id,
        "source_files": sorted(copy_map.keys()),
        "files": sorted(copy_map.values()),
    })
    log("m5_extract_complete", raw_dir=str(raw), source_bundle=str(src))


def validate_bundle(args: argparse.Namespace) -> None:
    raw = paths(args)["raw"]
    validate_bundle_dir(raw if raw.exists() else Path(args.bundle_dir).resolve())


def load_raw_frames(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    if not raw.exists():
        raw = Path.cwd()
    sales_file = validate_bundle_dir(raw)
    calendar = pd.read_csv(raw / "calendar.csv")
    prices = pd.read_csv(raw / "sell_prices.csv")
    sales = pd.read_csv(raw / sales_file)
    required_calendar = {"d", "date", "wm_yr_wk"}
    required_prices = {"store_id", "item_id", "wm_yr_wk", "sell_price"}
    required_sales = {"id", "item_id", "dept_id", "cat_id", "store_id", "state_id"}
    for label, df, cols in [
        ("calendar.csv", calendar, required_calendar),
        ("sell_prices.csv", prices, required_prices),
        (sales_file, sales, required_sales),
    ]:
        missing = sorted(cols - set(df.columns))
        if missing:
            fail(f"{label} missing required column(s): {', '.join(missing)}")
    return calendar, prices, sales, sales_file


def sales_day_columns(sales: pd.DataFrame) -> list[str]:
    days = []
    for col in sales.columns:
        if col.startswith("d_"):
            try:
                day = int(col[2:])
            except ValueError:
                continue
            if day >= 1000:
                days.append((day, col))
    if not days:
        fail("sales_train_validation.csv has no usable d_1000+ sales columns.")
    return [col for _, col in sorted(days)]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["id", "d_int"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].isna().any():
        fail("calendar join produced invalid or missing date values.")

    df["sell_price_missing"] = df["sell_price"].isna().astype("int8")
    group_price = df.groupby(["store_id", "item_id"], observed=True)["sell_price"]
    df["sell_price"] = group_price.transform(lambda s: s.ffill().bfill())
    df["sell_price"] = df["sell_price"].fillna(df["sell_price"].median()).fillna(0)

    df["day"] = df["date"].dt.day.astype("int16")
    df["week"] = df["date"].dt.isocalendar().week.astype("int16")
    df["quarter"] = df["date"].dt.quarter.astype("int8")
    df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype("int8")
    event_cols = [col for col in ["event_name_1", "event_name_2"] if col in df.columns]
    df["is_event"] = df[event_cols].notna().any(axis=1).astype("int8") if event_cols else 0

    for col in ["snap_CA", "snap_TX", "snap_WI"]:
        if col not in df.columns:
            df[col] = 0
    df["snap"] = np.select(
        [df["state_id"].eq("CA"), df["state_id"].eq("TX"), df["state_id"].eq("WI")],
        [df["snap_CA"], df["snap_TX"], df["snap_WI"]],
        default=0,
    )
    df["snap"] = pd.to_numeric(df["snap"], errors="coerce").fillna(0).astype("int8")

    sales_group = df.groupby("id", observed=True)["sales"]
    for lag in [7, 14, 28, 35, 42, 56]:
        df[f"lag_{lag}"] = sales_group.shift(lag)
    for shift, window in [(28, 7), (28, 28), (28, 56), (56, 28)]:
        shifted = sales_group.shift(shift)
        df[f"rmean_{shift}_{window}"] = shifted.groupby(df["id"], observed=True).rolling(window).mean().reset_index(level=0, drop=True)
        df[f"rstd_{shift}_{window}"] = shifted.groupby(df["id"], observed=True).rolling(window).std().reset_index(level=0, drop=True)
    shifted = sales_group.shift(28)
    df["last_28_zero_ratio"] = shifted.groupby(df["id"], observed=True).rolling(28).apply(lambda s: float((s == 0).mean()), raw=False).reset_index(level=0, drop=True)

    store_item = df.groupby(["store_id", "item_id"], observed=True)["sell_price"]
    if "price_max" not in df.columns:
        df["price_max"] = store_item.transform("max")
    if "price_min" not in df.columns:
        df["price_min"] = store_item.transform("min")
    if "price_mean" not in df.columns:
        df["price_mean"] = store_item.transform("mean")
    df["price_norm"] = df["sell_price"] / df["price_max"].replace(0, np.nan)
    df["price_norm"] = df["price_norm"].replace([np.inf, -np.inf], np.nan).fillna(0)
    shifted_price = store_item.shift(1)
    df["price_momentum"] = (df["sell_price"] / shifted_price.replace(0, np.nan)) - 1.0
    df["price_momentum"] = df["price_momentum"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def ordered_feature_list(df: pd.DataFrame) -> list[str]:
    missing = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing:
        fail(f"Feature contract missing required feature(s): {', '.join(missing)}")
    return list(REQUIRED_FEATURES)


def price_aggregates(prices: pd.DataFrame) -> pd.DataFrame:
    store_item = prices.groupby(["store_id", "item_id"], observed=True)["sell_price"].agg(
        price_max="max",
        price_min="min",
        price_mean="mean",
    ).reset_index()
    return store_item


def transform_sales_chunk(
    sales_chunk: pd.DataFrame,
    day_cols: list[str],
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
    price_aggs: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    long_sales = sales_chunk[id_cols + day_cols].melt(id_vars=id_cols, value_vars=day_cols, var_name="d", value_name="sales")
    long_sales["d_int"] = long_sales["d"].str.extract(r"d_(\d+)").astype("int32")
    long_sales["sales"] = pd.to_numeric(long_sales["sales"], errors="coerce").fillna(0).astype("float32")

    df = long_sales.merge(calendar, on="d", how="left", validate="many_to_one")
    if df["wm_yr_wk"].isna().any():
        fail("calendar.csv does not cover every sales d_* key.")
    df = df.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    df = df.merge(price_aggs, on=["store_id", "item_id"], how="left")
    pre_drop_rows = len(df)
    df = add_features(df)
    df = df.dropna(subset=["lag_28", "rmean_28_7", "rmean_28_28"]).reset_index(drop=True)
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].fillna("missing").astype(str)
    for col in REQUIRED_FEATURES:
        if col not in df.columns:
            fail(f"Transform contract missing required feature: {col}")
    keep = [col for col in ["id", "d", "date", TARGET_COLUMN, *REQUIRED_FEATURES] if col in df.columns]
    return df[keep], pre_drop_rows


def transform(args: argparse.Namespace) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = paths(args)
    raw = p["raw"] if p["raw"].exists() else Path(args.bundle_dir).resolve()
    calendar, prices, sales, sales_file = load_raw_frames(raw)
    day_cols = sales_day_columns(sales)
    print(
        f"[m5_transform] input bundle={raw} sales_rows={len(sales)} day_columns={len(day_cols)} "
        f"sales_file={sales_file}"
    )
    log("m5_transform_start", series_rows=len(sales), day_columns=len(day_cols))
    transform_dir = p["transform"]
    transform_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = transform_dir / "m5_training.parquet"
    metadata_path = transform_dir / "m5_metadata.json"
    if parquet_path.exists():
        parquet_path.unlink()

    price_aggs = price_aggregates(prices)
    chunk_size = max(1, int(args.transform_chunk_series))
    writer = None
    features = None
    dtypes = None
    pre_drop_rows = 0
    post_drop_rows = 0
    d_min = d_max = date_min = date_max = None
    d_int_min = d_int_max = None
    try:
        for start in range(0, len(sales), chunk_size):
            chunk = sales.iloc[start:start + chunk_size].copy()
            df, chunk_pre_drop = transform_sales_chunk(chunk, day_cols, calendar, prices, price_aggs)
            if df.empty:
                continue
            chunk_features = ordered_feature_list(df)
            if features is None:
                features = chunk_features
                dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
            elif chunk_features != features:
                fail(f"Feature contract order changed in transform chunk starting at series row {start}.")
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(parquet_path, table.schema)
            writer.write_table(table)
            pre_drop_rows += int(chunk_pre_drop)
            post_drop_rows += int(len(df))
            d_min = df["d"].min() if d_min is None else min(d_min, df["d"].min())
            d_max = df["d"].max() if d_max is None else max(d_max, df["d"].max())
            d_int_min = int(df["d_int"].min()) if d_int_min is None else min(d_int_min, int(df["d_int"].min()))
            d_int_max = int(df["d_int"].max()) if d_int_max is None else max(d_int_max, int(df["d_int"].max()))
            date_min = df["date"].min() if date_min is None else min(date_min, df["date"].min())
            date_max = df["date"].max() if date_max is None else max(date_max, df["date"].max())
            log("m5_transform_chunk_complete", start_series=start, series=len(chunk), rows=len(df))
    finally:
        if writer is not None:
            writer.close()

    if post_drop_rows == 0 or not parquet_path.exists():
        fail("M5 transform produced no rows after dropping lag warm-up rows.")
    if features is None:
        fail("M5 transform could not establish a feature contract.")
    metadata = {
        "run_id": args.run_id,
        "target_column": TARGET_COLUMN,
        "excluded_columns": EXCLUDED_COLUMNS,
        "feature_list": features,
        "required_features": REQUIRED_FEATURES,
        "categorical_columns": [col for col in CATEGORICAL_COLUMNS if col in features],
        "dtypes": dtypes,
        "source_files": sorted(list(BASE_BUNDLE_FILES) + [sales_file]),
        "row_counts": {
            "sales_wide_rows": int(len(sales)),
            "pre_drop_rows": int(pre_drop_rows),
            "post_drop_rows": int(post_drop_rows),
        },
        "d_range": {"min": str(d_min), "max": str(d_max)},
        "d_int_range": {"min": int(d_int_min), "max": int(d_int_max)},
        "date_range": {"min": str(date_min.date()), "max": str(date_max.date())},
        "artifact": str(parquet_path),
    }
    write_json(metadata_path, metadata)
    print(
        f"[m5_transform] output parquet={parquet_path} pre_drop_rows={pre_drop_rows} "
        f"post_drop_rows={post_drop_rows} features={len(features)}"
    )
    log("m5_transform_complete", parquet=str(parquet_path), rows=post_drop_rows, features=len(features))


def load(args: argparse.Namespace) -> None:
    p = paths(args)
    src_parquet = p["transform"] / "m5_training.parquet"
    src_meta = p["transform"] / "m5_metadata.json"
    if not src_parquet.exists() or not src_meta.exists():
        fail("Transform artifacts are missing; run transform before load.")
    loaded = p["loaded"]
    loaded.mkdir(parents=True, exist_ok=True)
    canonical = loaded / "canonical_m5_training.parquet"
    metadata = loaded / "canonical_m5_metadata.json"
    shutil.copy2(src_parquet, canonical)
    meta = read_json(src_meta, {})
    meta["canonical_artifact"] = str(canonical)
    write_json(metadata, meta)
    rows = len(pd.read_parquet(canonical, columns=[TARGET_COLUMN]))
    log("m5_load_complete", canonical=str(canonical), metadata=str(metadata), rows=rows)


def loaded_artifacts(args: argparse.Namespace) -> tuple[Path, Path, dict[str, Any]]:
    loaded = paths(args)["loaded"]
    parquet_path = loaded / "canonical_m5_training.parquet"
    metadata_path = loaded / "canonical_m5_metadata.json"
    if not parquet_path.exists() or not metadata_path.exists():
        fail("Canonical M5 loaded artifact is missing; run load first.")
    metadata = read_json(metadata_path, {})
    return parquet_path, metadata_path, metadata


def load_training_frame(parquet_path: Path, max_rows: int) -> pd.DataFrame:
    if max_rows <= 0:
        return pd.read_parquet(parquet_path)

    import pyarrow.dataset as ds

    dataset = ds.dataset(parquet_path, format="parquet")
    counts: dict[int, int] = {}
    total_rows = 0
    for batch in dataset.to_batches(columns=["d_int"], batch_size=250_000):
        values = batch.column(0).to_numpy(zero_copy_only=False)
        if values.size == 0:
            continue
        uniq, freq = np.unique(values, return_counts=True)
        for day, count in zip(uniq.tolist(), freq.tolist()):
            counts[int(day)] = counts.get(int(day), 0) + int(count)
        total_rows += int(values.size)

    if total_rows <= max_rows:
        return pd.read_parquet(parquet_path)

    running = 0
    cutoff_d_int = None
    for day in sorted(counts.keys(), reverse=True):
        running += counts[day]
        if running >= max_rows:
            cutoff_d_int = int(day)
            break

    if cutoff_d_int is None:
        return pd.read_parquet(parquet_path)

    df = pd.read_parquet(parquet_path, filters=[("d_int", ">=", cutoff_d_int)])
    if len(df) > max_rows:
        # Preserve the current behavior by trimming after we narrow to recent days.
        df = df.sort_values(["d_int", "id"]).tail(max_rows).reset_index(drop=True)
    return df


def compute_prediction_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual_arr = np.asarray(actual, dtype=float)
    pred_arr = np.asarray(predicted, dtype=float)
    abs_err = np.abs(actual_arr - pred_arr)
    actual_abs_sum = float(np.sum(np.abs(actual_arr)))
    wape = float(np.sum(abs_err) / max(actual_abs_sum, 1e-9))
    sum_abs = np.abs(actual_arr) + np.abs(pred_arr)
    smape = float(np.mean(200.0 * abs_err / np.maximum(sum_abs, 1e-9)))
    rmse = float(np.sqrt(mean_squared_error(actual_arr, pred_arr)))
    accuracy = max(0.0, min(100.0, 100.0 - (wape * 100.0)))
    return {
        "wape": wape,
        "smape": smape,
        "rmse": rmse,
        "accuracy": accuracy,
    }


def is_chronos_model_type(model_type: Any) -> bool:
    token = str(model_type or "").strip().lower().replace("-", "_")
    return token in {"chronos_2", "chronos2", "chronos"}


def resolve_chronos_model_path(args: argparse.Namespace) -> str:
    return str(
        getattr(args, "chronos_model_path", "")
        or os.environ.get("CHRONOS_M5_MODEL_PATH", "")
        or "amazon/chronos-2"
    ).strip()


def chronos_validation_window_frames(
    parquet_path: Path,
    context_days: int = 84,
    prediction_length: int = 28,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import pyarrow.dataset as ds

    dataset = ds.dataset(parquet_path, format="parquet")
    max_d_int = None
    for batch in dataset.to_batches(columns=["d_int"], batch_size=250_000):
        values = batch.column(0).to_numpy(zero_copy_only=False)
        if values.size == 0:
            continue
        batch_max = int(np.max(values))
        max_d_int = batch_max if max_d_int is None else max(max_d_int, batch_max)
    if max_d_int is None:
        fail("Could not determine Chronos validation window from canonical artifact.")

    validation_start = max_d_int - prediction_length + 1
    context_start = validation_start - context_days
    needed_columns = ["id", "date", "d_int", TARGET_COLUMN]
    window_df = pd.read_parquet(
        parquet_path,
        columns=needed_columns,
        filters=[("d_int", ">=", context_start)],
    )
    window_df = window_df.sort_values(["id", "d_int"]).reset_index(drop=True)
    history_df = window_df[window_df["d_int"] < validation_start].copy()
    context_df = window_df[(window_df["d_int"] >= context_start) & (window_df["d_int"] < validation_start)].copy()
    valid_df = window_df[window_df["d_int"] >= validation_start].copy()
    if valid_df.empty:
        fail(f"Canonical artifact does not have enough days for a {prediction_length}-day validation window.")
    return history_df, context_df, valid_df


def build_chronos_context_df(context_df: pd.DataFrame) -> pd.DataFrame:
    if context_df.empty:
        fail("Chronos context frame is empty.")
    required = {"id", "date", TARGET_COLUMN}
    missing = sorted(required - set(context_df.columns))
    if missing:
        fail(f"Chronos context frame missing required column(s): {', '.join(missing)}")
    frame = context_df.loc[:, ["id", "date", TARGET_COLUMN]].copy()
    frame = frame.rename(columns={"date": "timestamp", TARGET_COLUMN: "target"})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    if frame["timestamp"].isna().any():
        fail("Chronos context frame contains invalid timestamps.")
    frame["target"] = pd.to_numeric(frame["target"], errors="coerce").fillna(0.0).astype(float)
    return frame.sort_values(["id", "timestamp"]).reset_index(drop=True)


def load_chronos_pipeline(model_path: str, device: str):
    try:
        from chronos import Chronos2Pipeline
    except ImportError as exc:
        fail("Chronos is not installed in the launcher container; rebuild after installing chronos-forecasting or set CHRONOS_M5_MODEL_PATH to a mounted Chronos-2 bundle.")

    try:
        return Chronos2Pipeline.from_pretrained(model_path, device_map=device)
    except Exception as exc:
        fail(f"Could not load Chronos-2 pipeline from {model_path}: {exc}")


def _chronos_column_lookup(df: pd.DataFrame, candidates: list[str]) -> str:
    lookup = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key in lookup:
            return lookup[key]
    return ""


def _chronos_prediction_columns(pred_df: pd.DataFrame) -> dict[str, str]:
    return {
        "p10": _chronos_column_lookup(pred_df, ["0.1", "0_1", "p10", "q10", "quantile_0.1", "quantile_0_1"]),
        "p50": _chronos_column_lookup(pred_df, ["0.5", "0_5", "predictions", "prediction", "median", "q50", "quantile_0.5", "quantile_0_5"]),
        "p90": _chronos_column_lookup(pred_df, ["0.9", "0_9", "p90", "q90", "quantile_0.9", "quantile_0_9"]),
    }


def _chronos_value_frame(pred_df: pd.DataFrame, valid_df: pd.DataFrame) -> pd.DataFrame:
    if pred_df.empty:
        fail("Chronos returned no predictions.")
    pred = pred_df.copy()
    if "timestamp" in pred.columns:
        pred["timestamp"] = pd.to_datetime(pred["timestamp"], errors="coerce")
    if "id" not in pred.columns:
        pred["id"] = valid_df["id"].iloc[0] if valid_df["id"].nunique() == 1 else ""
    pred = pred.sort_values([col for col in ["id", "timestamp"] if col in pred.columns], kind="mergesort").reset_index(drop=True)
    pred["forecast_step"] = pred.groupby("id", dropna=False).cumcount()

    value_cols = _chronos_prediction_columns(pred)
    for key in ("p10", "p50", "p90"):
        if value_cols[key]:
            pred[key] = pd.to_numeric(pred[value_cols[key]], errors="coerce")
        else:
            pred[key] = np.nan

    valid = valid_df.loc[:, [col for col in ["id", "date", "d_int", TARGET_COLUMN] if col in valid_df.columns]].copy()
    valid["timestamp"] = pd.to_datetime(valid["date"], errors="coerce")
    valid = valid.sort_values(["id", "timestamp", "d_int"], kind="mergesort").reset_index(drop=True)
    valid["forecast_step"] = valid.groupby("id", dropna=False).cumcount()

    merged = None
    if "timestamp" in pred.columns and pred["timestamp"].notna().any():
        timestamp_pred = pred.loc[:, [col for col in ["id", "timestamp", "forecast_step", "p10", "p50", "p90"] if col in pred.columns]].copy()
        merged = valid.merge(timestamp_pred, on=["id", "timestamp"], how="left", suffixes=("", "_pred"))
        if merged[["p10", "p50", "p90"]].isna().all(axis=None):
            merged = None
    if merged is None or merged[["p10", "p50", "p90"]].isna().any(axis=None):
        step_pred = pred.loc[:, [col for col in ["id", "forecast_step", "p10", "p50", "p90"] if col in pred.columns]].copy()
        fallback = valid.merge(step_pred, on=["id", "forecast_step"], how="left", suffixes=("", "_pred"))
        if merged is None:
            merged = fallback
        else:
            for col in ["p10", "p50", "p90"]:
                merged[col] = merged[col].where(merged[col].notna(), fallback[col])

    if merged[["p10", "p50", "p90"]].isna().all(axis=None):
        fail("Chronos predictions could not be aligned to the validation window.")
    return merged


def predict_chronos_window(
    pipeline: Any,
    context_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    prediction_length: int = 28,
    series_batch_size: int = 256,
) -> pd.DataFrame:
    if context_df.empty:
        fail("Chronos context frame is empty.")
    series_ids = list(pd.unique(context_df["id"]))
    if not series_ids:
        fail("Chronos context frame does not contain any series ids.")

    forecast_frames = []
    batch_size = max(1, int(series_batch_size or 256))
    for start in range(0, len(series_ids), batch_size):
        batch_ids = series_ids[start:start + batch_size]
        batch_context = context_df[context_df["id"].isin(batch_ids)].copy()
        batch_context = batch_context.sort_values(["id", "timestamp"]).reset_index(drop=True)
        forecast_df = pipeline.predict_df(
            batch_context,
            prediction_length=prediction_length,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )
        if not isinstance(forecast_df, pd.DataFrame):
            fail("Chronos predict_df() did not return a DataFrame.")
        forecast_frames.append(forecast_df)
    forecast_df = pd.concat(forecast_frames, ignore_index=True) if len(forecast_frames) > 1 else forecast_frames[0]
    aligned = _chronos_value_frame(forecast_df, valid_df)
    for col in ["p10", "p50", "p90"]:
        aligned[col] = pd.to_numeric(aligned[col], errors="coerce")
    aligned["prediction"] = aligned["p50"].copy()
    for col in ["prediction", "p10", "p50", "p90"]:
        aligned[col] = pd.to_numeric(aligned[col], errors="coerce").fillna(0.0).clip(lower=0)
    aligned["actual"] = pd.to_numeric(aligned[TARGET_COLUMN], errors="coerce").fillna(0.0)
    return aligned


def write_chronos_outputs(
    output_dir: Path,
    prediction_frame: pd.DataFrame,
    metrics: dict[str, float],
    *,
    forecast_filename: str,
    metadata: dict[str, Any],
    history_df: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_cols = ["id", "date", "d_int", "actual", "prediction", "p10", "p50", "p90"]
    export_frame = prediction_frame.copy()
    if "date" in export_frame.columns:
        export_frame["date"] = pd.to_datetime(export_frame["date"], errors="coerce")
    export_frame = export_frame.loc[:, prediction_cols]
    export_frame.to_csv(output_dir / "predictions.csv", index=False)
    write_json(output_dir / "metrics.json", metrics)
    write_json(output_dir / "metadata.json", metadata)
    render_validation_forecast_plot(
        history_df=history_df,
        valid_df=prediction_frame,
        pred_arr=prediction_frame["prediction"].to_numpy(dtype=float),
        metrics=metrics,
        output_path=output_dir / forecast_filename,
    )


def run_chronos_zero_shot(args: argparse.Namespace, output_dir: Path, forecast_filename: str) -> None:
    validate_contract(args)
    parquet_path, _, _ = loaded_artifacts(args)
    context_days = max(1, int(getattr(args, "chronos_context_days", 84) or 84))
    prediction_length = max(1, int(getattr(args, "prediction_length", 28) or 28))
    history_df, context_window_df, valid_df = chronos_validation_window_frames(
        parquet_path,
        context_days=context_days,
        prediction_length=prediction_length,
    )
    context_df = build_chronos_context_df(context_window_df)
    pipeline = load_chronos_pipeline(resolve_chronos_model_path(args), str(getattr(args, "chronos_device", "cpu") or "cpu"))
    prediction_frame = predict_chronos_window(
        pipeline,
        context_df,
        valid_df,
        prediction_length=prediction_length,
        series_batch_size=int(getattr(args, "chronos_series_batch_size", 256) or 256),
    )
    metrics = compute_prediction_metrics(
        prediction_frame["actual"].to_numpy(dtype=float),
        prediction_frame["prediction"].to_numpy(dtype=float),
    )
    metadata = {
        "model_type": "chronos_2",
        "zero_shot": True,
        "saveable_model": False,
        "chronos_model_path": resolve_chronos_model_path(args),
        "context_days": context_days,
        "prediction_length": prediction_length,
        "series_count": int(prediction_frame["id"].nunique()),
        "rows": int(len(prediction_frame)),
        "metrics": metrics,
        "run_id": args.run_id,
    }
    write_chronos_outputs(
        output_dir,
        prediction_frame,
        metrics,
        forecast_filename=forecast_filename,
        metadata=metadata,
        history_df=history_df,
    )
    print(f"[WAPE]     {metrics['wape']:.6f}")
    print(f"[SMAPE]    {metrics['smape']:.4f}")
    print(f"[RMSE]     {metrics['rmse']:.4f}")
    print(f"[ACCURACY] {metrics['accuracy']:.2f}")


def render_validation_forecast_plot(
    history_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    pred_arr: np.ndarray,
    metrics: dict[str, float],
    output_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "#0b0f14",
        "axes.facecolor": "#0b0f14",
        "axes.edgecolor": "#223042",
        "axes.labelcolor": "#b9c7d6",
        "axes.titlecolor": "#f2f6fb",
        "xtick.color": "#92a6b8",
        "ytick.color": "#92a6b8",
        "text.color": "#cdd6e0",
        "font.size": 9,
    })

    fig = plt.figure(figsize=(11.8, 4.9))
    fig.patch.set_facecolor("#0b0f14")
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[1.1, 8.9], hspace=0.0)
    header_ax = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    header_ax.set_facecolor("#0b0f14")
    ax.set_facecolor("#0b0f14")
    header_ax.axis("off")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.965, bottom=0.12)

    history_mean = pd.Series(dtype=float)
    if not history_df.empty:
        history_mean = history_df.groupby("d_int")[TARGET_COLUMN].mean().tail(84)
        ax.plot(
            history_mean.index,
            history_mean.values,
            color="#7ea0be",
            linewidth=1.8,
            alpha=0.78,
            solid_capstyle="round",
            label="History",
        )

    valid_mean = valid_df.groupby("d_int")[TARGET_COLUMN].mean()
    valid_df_copy = valid_df.copy()
    valid_df_copy["preds"] = np.asarray(pred_arr, dtype=float)
    pred_mean = valid_df_copy.groupby("d_int")["preds"].mean()

    ax.plot(
        valid_mean.index,
        valid_mean.values,
        color="#d0d8e0",
        linewidth=2.0,
        alpha=0.88,
        solid_capstyle="round",
        label="Actual",
    )
    ax.plot(
        pred_mean.index,
        pred_mean.values,
        color="#25d8ff",
        linewidth=2.5,
        solid_capstyle="round",
        label="Prediction",
    )

    overlap = valid_mean.index.intersection(pred_mean.index)
    if len(overlap) > 0:
        ax.fill_between(
            overlap.to_numpy(),
            valid_mean.loc[overlap].to_numpy(),
            pred_mean.loc[overlap].to_numpy(),
            color="#25d8ff",
            alpha=0.06,
        )

    header_ax.text(
        0.0,
        0.72,
        "M5 Validation Forecast",
        ha="left",
        va="center",
        fontsize=16,
        fontweight="semibold",
        color="#f2f6fb",
    )
    header_ax.text(
        0.0,
        0.30,
        "Averaged across all series over the 28-day validation horizon",
        ha="left",
        va="center",
        fontsize=9,
        color="#8da2b8",
    )
    metric_box = dict(boxstyle="round,pad=0.34", facecolor="#111720", edgecolor="#253244", linewidth=1.0, alpha=1.0)
    metric_text = (
        f"WAPE {metrics['wape'] * 100:.1f}%   "
        f"SMAPE {metrics['smape']:.1f}   "
        f"RMSE {metrics['rmse']:.2f}"
    )
    header_ax.text(1.0, 0.68, metric_text, ha="right", va="center", fontsize=9.5, color="#d6dee8", bbox=metric_box)

    ax.grid(True, axis="y", color="#223042", alpha=0.55, linewidth=0.7)
    ax.grid(False, axis="x")
    ax.set_xlabel("Day Index")
    ax.set_ylabel("Mean Sales")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#223042")
        ax.spines[spine].set_linewidth(0.9)
    ax.margins(x=0.02)

    legend = ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="#111720",
        edgecolor="#253244",
        framealpha=1.0,
        fontsize=9,
    )
    for text in legend.get_texts():
        text.set_color("#d6dee8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=170, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


def validation_window_frames(parquet_path: Path, feature_list: list[str], valid_days: int = 28, history_days: int = 84) -> tuple[pd.DataFrame, pd.DataFrame]:
    import pyarrow.dataset as ds

    dataset = ds.dataset(parquet_path, format="parquet")
    max_d_int = None
    for batch in dataset.to_batches(columns=["d_int"], batch_size=250_000):
        values = batch.column(0).to_numpy(zero_copy_only=False)
        if values.size == 0:
            continue
        batch_max = int(np.max(values))
        max_d_int = batch_max if max_d_int is None else max(max_d_int, batch_max)
    if max_d_int is None:
        fail("Could not determine validation window from canonical artifact.")

    validation_start = max_d_int - valid_days + 1
    history_start = validation_start - history_days
    needed_columns = list(dict.fromkeys([*feature_list, TARGET_COLUMN, "d_int", "id", "date", "d"]))
    window_df = pd.read_parquet(
        parquet_path,
        columns=needed_columns,
        filters=[("d_int", ">=", history_start)],
    )
    window_df = window_df.sort_values(["d_int"]).reset_index(drop=True)
    history_df = window_df[window_df["d_int"] < validation_start].copy()
    valid_df = window_df[window_df["d_int"] >= validation_start].copy()
    if valid_df.empty:
        fail("Canonical artifact does not have enough days for a 28-day validation window.")
    return history_df, valid_df


def validate_contract(args: argparse.Namespace) -> None:
    parquet_path, _, metadata = loaded_artifacts(args)
    if metadata.get("target_column") != TARGET_COLUMN:
        fail(f"Metadata target_column must be {TARGET_COLUMN!r}.")
    features = metadata.get("feature_list")
    if not isinstance(features, list) or not features:
        fail("Metadata feature_list must be a non-empty ordered list.")
    required_missing = [col for col in REQUIRED_FEATURES if col not in features]
    if required_missing:
        fail(f"Feature contract missing required feature(s): {', '.join(required_missing)}")
    forbidden = [col for col in EXCLUDED_COLUMNS if col in features]
    if forbidden:
        fail(f"Feature contract incorrectly includes excluded column(s): {', '.join(forbidden)}")
    import pyarrow.parquet as pq
    columns = pq.read_schema(parquet_path).names
    expected_features = [col for col in columns if col not in EXCLUDED_COLUMNS]
    if features != expected_features:
        fail("Feature contract order mismatch between metadata and canonical Parquet.")
    log("m5_validate_contract_ok", features=len(features), parquet=str(parquet_path))


def build_estimator(args: argparse.Namespace) -> Any:
    model_type = args.model_type
    random_state = args.random_state
    
    lr = args.learning_rate
    n_est = args.n_estimators
    max_d = args.max_depth
    
    if model_type == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            fail("LightGBM is not installed in the launcher container; rebuild after installing dependencies or use --model-type hist_gradient_boosting.")
        
        lgbm_kwargs = {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "n_estimators": n_est if n_est is not None else 900,
            "learning_rate": lr if lr is not None else 0.035,
            "num_leaves": args.num_leaves if args.num_leaves is not None else 96,
            "max_depth": max_d if max_d is not None else -1,
            "min_child_samples": 80,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": -1
        }
        return LGBMRegressor(**lgbm_kwargs)
        
    if model_type == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            fail("XGBoost is not installed in the launcher container; rebuild after installing dependencies or use --model-type hist_gradient_boosting.")
        
        xgb_kwargs = {
            "objective": "reg:tweedie",
            "tweedie_variance_power": 1.1,
            "n_estimators": n_est if n_est is not None else 900,
            "learning_rate": lr if lr is not None else 0.035,
            "max_depth": max_d if max_d is not None else 8,
            "min_child_weight": 80,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "random_state": random_state,
            "n_jobs": -1,
        }
        return XGBRegressor(**xgb_kwargs)

    if model_type == "random_forest":
        return RandomForestRegressor(
            n_estimators=n_est if n_est is not None else 300,
            max_depth=max_d if max_d is not None else 18,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        )
        
    return HistGradientBoostingRegressor(
        max_iter=n_est if n_est is not None else 300,
        learning_rate=lr if lr is not None else 0.05,
        max_depth=max_d,
        random_state=random_state
    )


from sklearn.preprocessing import OrdinalEncoder

def tree_categorical_encoder() -> OrdinalEncoder:
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)


def train(args: argparse.Namespace) -> None:
    if is_chronos_model_type(args.model_type):
        output_dir = run_artifact_dir(args)
        run_chronos_zero_shot(args, output_dir, "forecast.png")
        return
    validate_contract(args)
    parquet_path, _, metadata = loaded_artifacts(args)
    max_rows = int(args.max_train_rows or 0)
    df = load_training_frame(parquet_path, max_rows)
    features = metadata["feature_list"]
    if [col for col in df.columns if col not in EXCLUDED_COLUMNS] != features:
        fail("Training refused canonical artifact because feature order does not match metadata.")
    missing = [col for col in features + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        fail(f"Training artifact missing column(s): {', '.join(missing)}")

    valid_days = 28
    max_d_int = df["d_int"].max()
    validation_start = max_d_int - valid_days + 1
    if validation_start <= df["d_int"].min():
        fail("Training artifact does not have enough days for a 28-day train/validation split.")
    
    train_mask = df["d_int"] < validation_start
    valid_mask = df["d_int"] >= validation_start
    train_df = df[train_mask]
    valid_df = df[valid_mask]

    cat_cols = [col for col in metadata.get("categorical_columns", []) if col in features]
    num_cols = [col for col in features if col not in cat_cols]
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", tree_categorical_encoder(), cat_cols),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ],
        remainder="drop",
    )
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("estimator", build_estimator(args)),
    ])
    log("m5_train_start", rows=len(df), train_rows=len(train_df), validation_rows=len(valid_df), features=len(features), model_type=args.model_type)
    model.fit(train_df[features], train_df[TARGET_COLUMN])
    preds = model.predict(valid_df[features])
    
    actual_arr = valid_df[TARGET_COLUMN].to_numpy(dtype=float)
    pred_arr = np.asarray(preds, dtype=float)
    metrics = compute_prediction_metrics(actual_arr, pred_arr)
    rmse = metrics["rmse"]
    wape = metrics["wape"]
    smape = metrics["smape"]
    accuracy = metrics["accuracy"]

    artifact_dir = run_artifact_dir(args)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate prediction graph
    try:
        render_validation_forecast_plot(
            history_df=train_df,
            valid_df=valid_df,
            pred_arr=pred_arr,
            metrics=metrics,
            output_path=artifact_dir / "forecast.png",
        )
    except Exception as e:
        print(f"Failed to generate forecast graph: {e}")
    bundle = {
        "model": model,
        "feature_list": features,
        "target_column": TARGET_COLUMN,
        "excluded_columns": EXCLUDED_COLUMNS,
        "categorical_columns": cat_cols,
        "metadata": metadata,
    }
    joblib.dump(bundle, artifact_dir / "model.joblib")
    artifact_metadata = {
        "version": safe_name(args.run_id),
        "model_type": args.model_type,
        "dataset_name": "m5_bundle",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": args.run_id,
        "feature_list": features,
        "target_column": TARGET_COLUMN,
        "excluded_columns": EXCLUDED_COLUMNS,
        "categorical_columns": cat_cols,
        "canonical_artifact": str(parquet_path),
        "artifact_dir": str(artifact_dir),
    }
    metrics = {
        "rmse": rmse,
        "wape": wape,
        "smape": smape,
        "accuracy": accuracy,
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(valid_df)),
    }
    artifact_metadata["metrics"] = metrics
    write_json(artifact_dir / "metadata.json", artifact_metadata)
    write_json(artifact_dir / "metrics.json", metrics)
    log("m5_train_complete", artifact=str(artifact_dir / "model.joblib"), artifact_dir=str(artifact_dir), **metrics)
    print(f"[WAPE]     {wape:.6f}")
    print(f"[SMAPE]    {smape:.4f}")
    print(f"[RMSE]     {rmse:.4f}")
    print(f"[ACCURACY] {accuracy:.2f}")


def resolve_artifact_bundle_paths(artifact_ref: Path) -> tuple[Path, Path]:
    resolved = artifact_ref.expanduser().resolve()
    if resolved.is_file():
        if resolved.suffix.lower() not in {".joblib", ".pkl", ".pickle"}:
            fail(f"Selected model artifact must be a directory or a model binary: {resolved}")
        return resolved.parent, resolved
    if not resolved.exists():
        fail(f"Selected model artifact folder does not exist: {resolved}")
    if not resolved.is_dir():
        fail(f"Selected model artifact folder must be a directory: {resolved}")

    for name in ("model.joblib", "model_bundle.joblib", "model.pkl", "model.pickle"):
        candidate = resolved / name
        if candidate.exists():
            return resolved, candidate

    fail(f"Selected model artifact is missing model.joblib: {resolved / 'model.joblib'}")


def load_artifact_bundle(artifact_ref: Path) -> tuple[Path, Path, dict[str, Any], dict[str, Any], Any]:
    artifact_dir, model_path = resolve_artifact_bundle_paths(artifact_ref)
    metadata = read_artifact_metadata(artifact_dir)
    try:
        bundle = require_dependency("joblib", joblib).load(model_path)
    except Exception as exc:
        fail(f"Could not load selected model artifact {model_path}: {exc}")
    model = (bundle.get("model") or bundle.get("estimator")) if isinstance(bundle, dict) else bundle
    if not hasattr(model, "predict"):
        fail(f"Selected model artifact does not expose predict(): {model_path}")
    return artifact_dir, model_path, metadata, bundle if isinstance(bundle, dict) else {"model": bundle}, model


def run_selected_model_inference(args: argparse.Namespace) -> tuple[Path, Path, dict[str, Any], dict[str, Any], Any, list[str], pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, float]]:
    if not args.model_artifact:
        fail("model_artifact is required for M5 inference")
    validate_contract(args)
    parquet_path, _, canonical_metadata = loaded_artifacts(args)
    selected_artifact_dir = Path(args.model_artifact).resolve()
    artifact_dir, model_path, model_metadata, bundle, model = load_artifact_bundle(selected_artifact_dir)
    feature_list = select_model_feature_list(bundle, model, model_metadata)

    canonical_features = canonical_metadata.get("feature_list") or []
    missing_features = [col for col in feature_list if col not in canonical_features]
    if missing_features:
        fail(f"Selected model cannot run on this dataset. Missing feature columns: {', '.join(missing_features)}")

    history_df, valid_df = validation_window_frames(parquet_path, feature_list)
    X = align_prediction_frame_for_model(valid_df[feature_list], model, bundle, model_metadata, feature_list)
    try:
        preds = model.predict(X)
    except Exception as exc:
        fail(
            f"Selected model failed during predict(). "
            f"Model: {model_path}. "
            f"Rows: {len(X)}. "
            f"Features: {len(X.columns)}. "
            f"Reason: {exc}"
        )

    pred_arr = np.asarray(preds, dtype=float)
    if np.any(pred_arr < 0):
        pred_arr = np.clip(pred_arr, 0, None)
    actual_arr = valid_df[TARGET_COLUMN].to_numpy(dtype=float)
    metrics = compute_prediction_metrics(actual_arr, pred_arr)
    return artifact_dir, model_path, model_metadata, bundle, model, feature_list, history_df, valid_df, pred_arr, metrics


def infer(args: argparse.Namespace) -> None:
    if is_chronos_model_type(args.model_type):
        output_dir = run_dir(args)
        output_dir.mkdir(parents=True, exist_ok=True)
        run_chronos_zero_shot(args, output_dir, "forecast_inference.png")
        return
    artifact_dir, model_path, _model_meta, bundle, model, feature_list, history_df, valid_df, pred_arr, metrics = run_selected_model_inference(args)
    run_dir_path = run_dir(args)
    run_dir_path.mkdir(parents=True, exist_ok=True)

    try:
        render_validation_forecast_plot(
            history_df=history_df,
            valid_df=valid_df,
            pred_arr=pred_arr,
            metrics=metrics,
            output_path=run_dir_path / "forecast_inference.png",
        )
    except Exception as exc:
        print(f"Failed to generate inference forecast graph: {exc}")

    prediction_rows = valid_df[["id", "date", "d_int"]].copy() if {"id", "date", "d_int"}.issubset(valid_df.columns) else valid_df[["d_int"]].copy()
    prediction_rows["actual"] = valid_df[TARGET_COLUMN].to_numpy(dtype=float)
    prediction_rows["prediction"] = pred_arr
    prediction_rows.to_csv(run_dir_path / "predictions.csv", index=False)
    write_json(run_dir_path / "metrics.json", {
        **metrics,
        "rows": int(len(valid_df)),
        "features": int(len(feature_list)),
        "model_artifact": str(artifact_dir),
    })
    log(
        "m5_infer_complete",
        artifact=str(model_path),
        artifact_dir=str(artifact_dir),
        run_dir=str(run_dir_path),
        rows=len(valid_df),
        features=len(feature_list),
        prediction_min=float(np.min(pred_arr)),
        prediction_max=float(np.max(pred_arr)),
        **metrics,
    )
    print(f"[WAPE]     {metrics['wape']:.6f}")
    print(f"[SMAPE]    {metrics['smape']:.4f}")
    print(f"[RMSE]     {metrics['rmse']:.4f}")
    print(f"[ACCURACY] {metrics['accuracy']:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M5 Airflow-owned ETL for training and inference.")
    parser.add_argument("command", choices=[
        "extract",
        "validate-bundle",
        "transform",
        "load",
        "validate-contract",
        "train",
        "infer",
    ])
    parser.add_argument("--bundle-dir", default="/app/datasets/m5_bundle")
    parser.add_argument("--work-dir", default="/app/m5_runs")
    parser.add_argument("--models-dir", default="/app/models")
    parser.add_argument("--run-id", default=default_run_id())
    parser.add_argument("--model-artifact", default="")
    parser.add_argument("--model-type", choices=["hist_gradient_boosting", "random_forest", "lightgbm", "xgboost", "chronos_2"], default="hist_gradient_boosting")
    parser.add_argument("--max-train-rows", type=int, default=2000000)
    parser.add_argument("--transform-chunk-series", type=int, default=500)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--prediction-length", type=int, default=28)
    parser.add_argument("--chronos-model-path", default="")
    parser.add_argument("--chronos-context-days", type=int, default=84)
    parser.add_argument("--chronos-series-batch-size", type=int, default=256)
    parser.add_argument("--chronos-device", default="cpu")
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--num-leaves", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commands = {
        "extract": extract,
        "validate-bundle": validate_bundle,
        "transform": transform,
        "load": load,
        "validate-contract": validate_contract,
        "train": train,
        "infer": infer,
    }
    try:
        commands[args.command](args)
    except Exception as exc:
        log(
            "m5_error",
            command=args.command,
            error=str(exc),
            error_type=type(exc).__name__,
            traceback=traceback.format_exc(),
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
