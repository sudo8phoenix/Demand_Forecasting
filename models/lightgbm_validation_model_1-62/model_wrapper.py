
from __future__ import annotations

import argparse
import inspect
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

DEFAULT_OUTPUT_DIR = Path("outputs/general_model")
MIN_REQUIRED_FEATURE_COVERAGE = 0.6


@dataclass
class WrapperConfig:
    target_col: str
    date_col: str | None
    id_cols: list[str]
    feature_cols: list[str] | None
    categorical_cols: list[str] | None
    numeric_cols: list[str] | None
    lag_days: list[int]
    rolling_windows: list[int]
    validation_days: int | None
    validation_fraction: float
    split_col: str | None
    train_label: str
    validation_label: str
    model_name: str
    clip_negative_predictions: bool
    random_state: int


def comma_list(value: str | None) -> list[str]:
    if value is None or value.strip() == "":
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def int_list(value: str | None) -> list[int]:
    return [int(item) for item in comma_list(value)]


def parse_scalar(value: object) -> object:
    if not isinstance(value, str):
        return value
    lowered = value.strip().lower()
    if lowered in {"none", "null"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_mapping(value: str | None) -> dict[str, object]:
    if value is None or value.strip() == "":
        return {}
    value = value.strip()
    if value.startswith("{"):
        loaded = json.loads(value)
        if not isinstance(loaded, dict):
            raise ValueError("Expected a JSON object.")
        return loaded

    mapping: dict[str, object] = {}
    for item in comma_list(value):
        separator = ":" if ":" in item else "="
        if separator not in item:
            raise ValueError(f"Expected key:value mapping item, got: {item}")
        key, mapped_value = item.split(separator, 1)
        mapping[key.strip()] = parse_scalar(mapped_value.strip())
    return mapping


def parse_json_object(value: str | None, context: str) -> dict[str, object]:
    if value is None or value.strip() == "":
        return {}
    loaded = json.loads(value)
    if not isinstance(loaded, dict):
        raise ValueError(f"{context} must be a JSON object.")
    return loaded


def write_active_model_meta(
    output_dir: Path,
    dataset_name: str,
    train_job_id: int | None,
) -> None:
    """Write active_model.json atomically after a successful training run.

    This file is the single source of truth for active-model resolution.
    It records:
      - active_bundle_path  : absolute path to the newly written model_bundle.joblib
      - source_train_job_id : JOB_ID env var injected by server.js (or None)
      - dataset_name        : dataset this bundle was trained on
      - last_successful_training_at : ISO-8601 UTC timestamp
      - artifact_written_at : mtime of model_bundle.joblib in ms since epoch
      - artifact_hash_sha256: SHA-256 of model_bundle.joblib
      - newly_produced_by_latest_job: always True here (proves fresh write)
    """
    bundle_path = output_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        print(f"[WARN] write_active_model_meta: {bundle_path} not found; skipping.",
              file=sys.stderr)
        return

    # SHA-256 of the freshly written bundle
    sha256 = hashlib.sha256()
    with bundle_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            sha256.update(chunk)
    digest = sha256.hexdigest()

    mtime_ms = int(bundle_path.stat().st_mtime * 1000)
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime())

    meta = {
        "active_bundle_path": str(bundle_path.resolve()),
        "source_train_job_id": train_job_id,
        "dataset_name": dataset_name,
        "last_successful_training_at": now_iso,
        "artifact_written_at": mtime_ms,
        "artifact_hash_sha256": digest,
        "artifact_mtime_ms": mtime_ms,
        "newly_produced_by_latest_job": True,
    }

    meta_path = output_dir / "active_model.json"
    tmp_path = meta_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_path, meta_path)  # atomic on POSIX and Windows

    # Tagged line parsed by server.js parseActiveModelPath()
    print(f"[ACTIVE_MODEL] {bundle_path.resolve()}")
    print(f"[train] Active model promoted: {meta_path.resolve()}")
    print(f"[train] Artifact SHA-256: {digest}")
    print(f"[train] Artifact mtime:   {mtime_ms} ms")


def write_validation_forecast_plot(
    validation_predictions: pd.DataFrame,
    output_dir: Path,
    model_label: str,
    target_col: str,
    date_col: str | None = None,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_df = validation_predictions.copy()
        if date_col and date_col in plot_df.columns:
            plot_df = plot_df.sort_values(date_col).reset_index(drop=True)
        else:
            plot_df = plot_df.reset_index(drop=True)

        plt.figure(figsize=(10, 5))
        if target_col in plot_df.columns:
            plt.plot(plot_df.index, plot_df[target_col], color="#e0e0e0", linewidth=1.2, label="Actual")
        plt.plot(plot_df.index, plot_df["prediction"], color="#00d4ff", linewidth=1.5, label="Prediction")

        plt.title(f"Validation Forecast ({model_label})", color="#333333")
        plt.xlabel("Date" if date_col and date_col in plot_df.columns else "Validation Sample")
        plt.ylabel("Target Value")
        plt.grid(True, alpha=0.3)
        plt.legend()

        plot_path = output_dir / "forecast.png"
        plt.savefig(plot_path, bbox_inches="tight", dpi=120)
        plt.close()
        print(f"[train] Forecast plot saved to: {plot_path}")
    except Exception as e:
        print(f"[train] Warning: Could not generate forecast plot: {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train and export a reusable model bundle.")
    train.add_argument("--data", required=True, help="Training CSV path.")
    train.add_argument("--target-col", required=True, help="Target column to predict.")
    train.add_argument("--date-col", default=None, help="Date column for date features and time split.")
    train.add_argument("--id-cols", default="", help="Comma-separated group/id columns, e.g. item_id,store_id.")
    train.add_argument("--feature-cols", default="", help="Comma-separated columns to use. Defaults to auto-detect.")
    train.add_argument("--categorical-cols", default="", help="Comma-separated categorical feature columns.")
    train.add_argument("--numeric-cols", default="", help="Comma-separated numeric feature columns.")
    train.add_argument("--lag-days", default="", help="Comma-separated target lags to add, e.g. 1,7,28.")
    train.add_argument("--rolling-windows", default="", help="Comma-separated shifted rolling means to add, e.g. 7,28.")
    train.add_argument("--validation-days", type=int, default=None, help="Latest N days for validation.")
    train.add_argument("--validation-fraction", type=float, default=0.2, help="Fallback validation fraction.")
    train.add_argument("--split-col", default=None, help="Optional split column with train/validation labels.")
    train.add_argument("--train-label", default="train")
    train.add_argument("--validation-label", default="validation")
    train.add_argument(
        "--model",
        choices=["random_forest", "extra_trees", "hist_gradient_boosting", "lightgbm"],
        default="random_forest",
    )
    train.add_argument("--n-estimators", type=int, default=300)
    train.add_argument("--max-depth", type=int, default=None)
    train.add_argument("--learning-rate", type=float, default=0.05)
    train.add_argument("--clip-negative-predictions", action="store_true")
    train.add_argument("--max-series", type=int, default=500, help="Max number of time series groups to load to prevent OOM")
    train.add_argument("--num-samples", type=int, default=None, help="Alias for max_series")
    train.add_argument("--random-state", type=int, default=42)
    train.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    train.add_argument("--dataset-name", default="", help="Dataset name written into active_model.json.")

    predict = subparsers.add_parser("predict", help="Run predictions with an exported model bundle.")
    predict.add_argument("--data", required=True, help="Input CSV path.")
    predict.add_argument("--model-bundle", required=True, help="Path to model_bundle.joblib.")
    predict.add_argument("--output", default=None, help="Prediction CSV path.")

    pkl_predict = subparsers.add_parser("pkl-predict", help="Run predictions from any fitted .pkl model.")
    pkl_predict.add_argument("--model-pkl", required=True, help="Path to fitted .pkl/.joblib model.")
    pkl_predict.add_argument("--data", required=True, help="Input feature CSV path.")
    pkl_predict.add_argument("--output", required=True, help="Prediction CSV path.")
    pkl_predict.add_argument("--feature-cols", default="", help="Comma-separated model feature columns.")
    pkl_predict.add_argument("--feature-file", default=None, help="CSV/TXT file containing feature names.")
    pkl_predict.add_argument("--id-cols", default="", help="Comma-separated columns to carry into output.")
    pkl_predict.add_argument("--target-col", default=None, help="Optional actual target column to carry into output.")
    pkl_predict.add_argument("--date-col", default=None, help="Optional date column to parse and carry into output.")
    pkl_predict.add_argument("--categorical-cols", default="", help="Comma-separated columns to cast as category.")
    pkl_predict.add_argument("--one-hot-cols", default="", help="Comma-separated columns to one-hot encode before scoring.")
    pkl_predict.add_argument(
        "--column-map",
        default="",
        help="Map input columns to model columns, e.g. input_a:model_a,input_b:model_b or JSON.",
    )
    pkl_predict.add_argument(
        "--default-values",
        default="",
        help="Defaults for missing model features, e.g. feature_a:0,feature_b:unknown or JSON.",
    )
    pkl_predict.add_argument(
        "--predict-params",
        default="",
        help="JSON object passed as keyword arguments to model.predict, e.g. '{\"num_iteration\": 100}'.",
    )
    pkl_predict.add_argument("--fill-missing-features", action="store_true", help="Create missing feature columns.")
    pkl_predict.add_argument("--missing-value", default="0", help="Value for created missing feature columns.")
    pkl_predict.add_argument("--clip-negative-predictions", action="store_true")
    pkl_predict.add_argument("--prediction-col", default="prediction")
    pkl_predict.add_argument("--metrics-output", default=None, help="Optional metrics CSV path when --target-col is present.")
    pkl_predict.add_argument("--report-output", default=None, help="Optional preprocessing report JSON path.")

    pkl_train = subparsers.add_parser("pkl-train", help="Continue training from an existing fitted .pkl model when supported.")
    pkl_train.add_argument("--model-pkl", required=True, help="Path to fitted .pkl/.joblib model.")
    pkl_train.add_argument("--data", required=True, help="Training CSV path.")
    pkl_train.add_argument("--target-col", required=True, help="Target column to predict.")
    pkl_train.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    pkl_train.add_argument("--dataset-name", default="", help="Dataset name written into active_model.json.")
    pkl_train.add_argument("--feature-cols", default="", help="Comma-separated model feature columns.")
    pkl_train.add_argument("--feature-file", default=None, help="CSV/TXT file containing feature names.")
    pkl_train.add_argument("--date-col", default=None, help="Optional date column to parse and use for date features.")
    pkl_train.add_argument("--id-cols", default="", help="Comma-separated columns to carry into validation output.")
    pkl_train.add_argument("--categorical-cols", default="", help="Comma-separated columns to cast as category.")
    pkl_train.add_argument("--one-hot-cols", default="", help="Comma-separated columns to one-hot encode before training.")
    pkl_train.add_argument("--column-map", default="", help="Map input columns to model columns.")
    pkl_train.add_argument("--default-values", default="", help="Defaults for missing model features.")
    pkl_train.add_argument("--fill-missing-features", action="store_true", help="Create missing feature columns.")
    pkl_train.add_argument("--missing-value", default="0", help="Value for created missing feature columns.")
    pkl_train.add_argument("--validation-fraction", type=float, default=0.2)
    pkl_train.add_argument("--clip-negative-targets", action="store_true", help="Clip negative target labels to zero before fitting.")
    pkl_train.add_argument("--clip-negative-predictions", action="store_true")

    return parser.parse_args()


def read_csv(path: str | Path, date_col: str | None = None) -> pd.DataFrame:
    data_path = Path(path)
    if data_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(data_path)
        if date_col and date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        return df
    parse_dates = [date_col] if date_col else None
    return pd.read_csv(data_path, parse_dates=parse_dates)


def validate_columns(df: pd.DataFrame, columns: Iterable[str], context: str, strict: bool = True) -> list[str]:
    """Check for missing columns. Returns list of missing column names.
    If strict=True, raises ValueError. If strict=False, prints a warning."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        if strict:
            raise ValueError(f"{context} missing columns: {', '.join(missing)}")
        else:
            print(f"[WARN] {context} missing columns (will be skipped): {', '.join(missing)}")
    return missing


def load_feature_file(path: str | Path) -> list[str]:
    feature_path = Path(path)
    if feature_path.suffix.lower() == ".csv":
        features_df = pd.read_csv(feature_path)
        if "feature" in features_df.columns:
            return features_df["feature"].dropna().astype(str).tolist()
        if len(features_df.columns) == 1:
            return features_df.iloc[:, 0].dropna().astype(str).tolist()
        raise ValueError("--feature-file CSV must contain a 'feature' column or exactly one column.")
    return [
        line.strip()
        for line in feature_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def infer_model_features(model) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return [str(col) for col in model.feature_names_in_]
    if hasattr(model, "booster_") and hasattr(model.booster_, "feature_name"):
        names = model.booster_.feature_name()
        if names:
            return [str(col) for col in names]
    if hasattr(model, "feature_name_"):
        names = model.feature_name_
        if names:
            return [str(col) for col in names]
    return []


def infer_dataset_features_by_count(
    df: pd.DataFrame,
    model,
    target_col: str | None = None,
    date_col: str | None = None,
    id_cols: list[str] | None = None,
) -> list[str]:
    expected = getattr(model, "n_features_in_", None)
    if expected is None:
        return []
    excluded = {col for col in [target_col, date_col, "target", "sales", "date", "d", "id"] if col}
    excluded.update(id_cols or [])
    candidates = [col for col in df.columns if col not in excluded]
    return candidates if len(candidates) == int(expected) else []


def feature_coverage_stats(
    feature_cols: list[str],
    default_filled_features: list[str],
    global_filled_features: list[str],
) -> dict[str, float | int]:
    total = len(feature_cols)
    missing = len(set(default_filled_features) | set(global_filled_features))
    present = max(total - missing, 0)
    coverage = (present / total) if total else 1.0
    return {
        "total": total,
        "present": present,
        "missing": missing,
        "coverage": coverage,
    }


def assert_minimum_feature_coverage(
    feature_cols: list[str],
    default_filled_features: list[str],
    global_filled_features: list[str],
    context: str,
) -> None:
    stats = feature_coverage_stats(feature_cols, default_filled_features, global_filled_features)
    if stats["coverage"] < MIN_REQUIRED_FEATURE_COVERAGE:
        raise ValueError(
            f"{context} only provides {stats['present']}/{stats['total']} required feature columns "
            f"before auto-fill ({stats['coverage']:.0%} coverage). Refusing to continue because the "
            "model would be trained or scored on placeholder features instead of the engineered inputs "
            "it was built for."
        )


def is_lightgbm_model(model) -> bool:
    return model.__class__.__module__.split(".", 1)[0] == "lightgbm"


def is_xgboost_model(model) -> bool:
    return model.__class__.__module__.split(".", 1)[0] == "xgboost"


def prepare_estimator_features(df: pd.DataFrame, feature_cols: list[str], model) -> pd.DataFrame:
    frame = df[feature_cols].copy()
    if is_lightgbm_model(model) or is_xgboost_model(model):
        for col in frame.columns:
            if frame[col].dtype.name in {"object", "bool"}:
                frame[col] = frame[col].astype("category")
    return frame


def add_basic_date_features(df: pd.DataFrame, date_col: str | None) -> pd.DataFrame:
    if not date_col:
        return df
    validate_columns(df, [date_col], "date features")
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out["date_year"] = out[date_col].dt.year
    out["date_month"] = out[date_col].dt.month
    out["date_day"] = out[date_col].dt.day
    out["date_dayofweek"] = out[date_col].dt.dayofweek
    out["date_weekofyear"] = out[date_col].dt.isocalendar().week.astype("int16")
    return out


def apply_column_map(df: pd.DataFrame, column_map: dict[str, object]) -> pd.DataFrame:
    if not column_map:
        return df
    rename_map = {source: str(target) for source, target in column_map.items()}
    validate_columns(df, rename_map.keys(), "column mapping")
    return df.rename(columns=rename_map)


def apply_one_hot(df: pd.DataFrame, one_hot_cols: list[str]) -> pd.DataFrame:
    if not one_hot_cols:
        return df
    validate_columns(df, one_hot_cols, "one-hot encoding")
    return pd.get_dummies(df, columns=one_hot_cols, dummy_na=False)


def add_time_series_features(df: pd.DataFrame, config: WrapperConfig) -> pd.DataFrame:
    out = df.copy()
    if config.date_col:
        validate_columns(out, [config.date_col], "date features")
        out[config.date_col] = pd.to_datetime(out[config.date_col])
        out["date_year"] = out[config.date_col].dt.year
        out["date_month"] = out[config.date_col].dt.month
        out["date_day"] = out[config.date_col].dt.day
        out["date_dayofweek"] = out[config.date_col].dt.dayofweek
        out["date_weekofyear"] = out[config.date_col].dt.isocalendar().week.astype("int16")

    if not config.lag_days and not config.rolling_windows:
        return out

    validate_columns(out, [config.target_col], "lag/rolling feature generation")
    sort_cols = [col for col in [*config.id_cols, config.date_col] if col]
    if sort_cols:
        out = out.sort_values(sort_cols).copy()

    group_key = config.id_cols if config.id_cols else None
    target_group = out.groupby(group_key, sort=False)[config.target_col] if group_key else out[config.target_col]

    for lag in config.lag_days:
        out[f"lag_{lag}"] = target_group.shift(lag) if group_key else out[config.target_col].shift(lag)

    for window in config.rolling_windows:
        shifted = target_group.shift(1) if group_key else out[config.target_col].shift(1)
        if group_key:
            out[f"rolling_mean_{window}"] = (
                shifted.groupby([out[col] for col in config.id_cols], sort=False)
                .rolling(window)
                .mean()
                .reset_index(level=list(range(len(config.id_cols))), drop=True)
            )
        else:
            out[f"rolling_mean_{window}"] = shifted.rolling(window).mean()

    return out


def infer_feature_columns(df: pd.DataFrame, config: WrapperConfig) -> list[str]:
    if config.feature_cols:
        # Filter to only columns that actually exist in the dataframe
        existing = [col for col in config.feature_cols if col in df.columns]
        missing = [col for col in config.feature_cols if col not in df.columns]
        if missing:
            print(f"[WARN] Requested feature columns not in data (skipped): {', '.join(missing)}")
        return existing
    excluded = {config.target_col, config.split_col, config.date_col}
    excluded.update(config.id_cols)
    return [col for col in df.columns if col not in excluded and col is not None]


def infer_column_types(df: pd.DataFrame, feature_cols: list[str], config: WrapperConfig) -> tuple[list[str], list[str]]:
    inferred_categorical = [
        col for col in feature_cols if df[col].dtype.name in {"object", "category", "bool"}
    ]
    categorical = sorted(set(config.categorical_cols or []) | set(inferred_categorical), key=feature_cols.index)
    if config.numeric_cols:
        numeric = config.numeric_cols
    else:
        numeric = [
            col
            for col in feature_cols
            if col not in categorical and pd.api.types.is_numeric_dtype(df[col])
        ]
    validate_columns(df, [*categorical, *numeric], "feature configuration", strict=False)
    # Filter to only columns that exist
    categorical = [c for c in categorical if c in df.columns]
    numeric = [c for c in numeric if c in df.columns]
    return categorical, numeric


def split_train_validation(df: pd.DataFrame, config: WrapperConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if config.split_col:
        validate_columns(df, [config.split_col], "split")
        train = df[df[config.split_col].eq(config.train_label)].copy()
        validation = df[df[config.split_col].eq(config.validation_label)].copy()
    elif config.validation_days is not None:
        if not config.date_col:
            raise ValueError("--validation-days requires --date-col.")
        cutoff = df[config.date_col].max() - pd.Timedelta(days=config.validation_days)
        train = df[df[config.date_col] <= cutoff].copy()
        validation = df[df[config.date_col] > cutoff].copy()
    else:
        ordered = df.sort_values(config.date_col).copy() if config.date_col else df.copy()
        split_index = int(len(ordered) * (1 - config.validation_fraction))
        train = ordered.iloc[:split_index].copy()
        validation = ordered.iloc[split_index:].copy()

    if train.empty or validation.empty:
        raise ValueError("Train/validation split produced an empty partition. Adjust split parameters.")
    return train, validation


def make_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_model(args: argparse.Namespace):
    if args.model == "random_forest":
        return RandomForestRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=args.random_state,
        )
    if args.model == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=args.random_state,
        )
    if args.model == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=args.n_estimators,
            max_leaf_nodes=31,
            learning_rate=args.learning_rate,
            random_state=args.random_state,
        )
    if args.model == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError("LightGBM is not installed. Use another --model or install lightgbm.") from exc
        return LGBMRegressor(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth or -1,
            num_leaves=64,
            objective="regression",
            n_jobs=-1,
            random_state=args.random_state,
        )
    raise ValueError(f"Unsupported model: {args.model}")


def build_pipeline(categorical_cols: list[str], numeric_cols: list[str], model) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", make_encoder()),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def metric_rows(actual: pd.Series, prediction: np.ndarray) -> dict[str, float]:
    actual_arr = actual.to_numpy(dtype=float)
    pred_arr = np.asarray(prediction, dtype=float)
    error = actual_arr - pred_arr
    return {
        "rows": int(len(actual_arr)),
        "mae": round(float(mean_absolute_error(actual_arr, pred_arr)), 6),
        "rmse": round(float(np.sqrt(mean_squared_error(actual_arr, pred_arr))), 6),
        "wape": round(float(np.abs(error).sum() / max(np.abs(actual_arr).sum(), 1e-9)), 6),
        "bias": round(float(error.sum() / max(actual_arr.sum(), 1e-9)), 6),
        "r2": round(float(r2_score(actual_arr, pred_arr)), 6),
    }


def prediction_metric_rows(actual: pd.Series, prediction: np.ndarray) -> dict[str, float | int]:
    """Compute regression evaluation metrics.

    Returns WAPE (0-1 fraction), SMAPE (0-200 percentage), and RMSE.
    No derived 'accuracy' field — callers should display the raw error metrics.

    Formulas:
      SMAPE = mean(2|A-F| / (|A|+|F|)) × 100   [0-200%]
      WAPE  = sum(|A-F|) / sum(|A|)              [0-1 fraction]
      RMSE  = sqrt(mean((A-F)^2))
    """
    actual_num = pd.to_numeric(actual, errors="coerce")
    pred_num = pd.Series(np.asarray(prediction), index=actual.index)
    pred_num = pd.to_numeric(pred_num, errors="coerce")
    valid = actual_num.notna() & pred_num.notna()
    if not valid.any():
        raise ValueError("No numeric actual/prediction pairs are available for metrics.")

    actual_arr = actual_num[valid].to_numpy(dtype=float)
    pred_arr = pred_num[valid].to_numpy(dtype=float)
    error = actual_arr - pred_arr
    denominator = np.abs(actual_arr) + np.abs(pred_arr)
    smape_terms = np.zeros_like(denominator, dtype=float)
    np.divide(2 * np.abs(error), denominator, out=smape_terms, where=denominator != 0)
    smape = float(np.mean(smape_terms) * 100)
    wape_val = float(np.abs(error).sum() / max(np.abs(actual_arr).sum(), 1e-9))
    return {
        "rows": int(valid.sum()),
        "mae": round(float(mean_absolute_error(actual_arr, pred_arr)), 6),
        "rmse": round(float(np.sqrt(mean_squared_error(actual_arr, pred_arr))), 6),
        "wape": round(wape_val, 6),
        "bias": round(float(error.sum() / max(actual_arr.sum(), 1e-9)), 6),
        "smape": round(smape, 6),
        "r2": round(float(r2_score(actual_arr, pred_arr)), 6) if len(actual_arr) > 1 else float("nan"),
    }


def print_tagged_metrics(metrics: dict[str, float | int]) -> None:
    """Print a human-readable table of metrics and tagged lines for server.js parsing.

    Tagged line formats parsed by parseMetrics() in server.js:
      [WAPE]  <0-1 fraction, e.g. 0.0876>
      [SMAPE] <0-200 percentage, e.g. 14.73>
      [RMSE]  <value in original units>
    """
    print("\n[predict] -- Evaluation Results ----------------------")
    for key in ["mae", "rmse", "wape", "bias", "smape", "r2"]:
        value = metrics.get(key)
        if value is not None:
            print(f"  {key.upper():25s}: {value:.4f}")
    print("[predict] --------------------------------------------")

    if "wape" in metrics:
        print(f"[WAPE]     {metrics['wape']:.6f}")
    if "smape" in metrics:
        print(f"[SMAPE]    {metrics['smape']:.4f}")
    if "rmse" in metrics:
        print(f"[RMSE]     {metrics['rmse']:.4f}")


def train(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = WrapperConfig(
        target_col=args.target_col,
        date_col=args.date_col,
        id_cols=comma_list(args.id_cols),
        feature_cols=comma_list(args.feature_cols) or None,
        categorical_cols=comma_list(args.categorical_cols) or None,
        numeric_cols=comma_list(args.numeric_cols) or None,
        lag_days=int_list(args.lag_days),
        rolling_windows=int_list(args.rolling_windows),
        validation_days=args.validation_days,
        validation_fraction=args.validation_fraction,
        split_col=args.split_col,
        train_label=args.train_label,
        validation_label=args.validation_label,
        model_name=args.model,
        clip_negative_predictions=args.clip_negative_predictions,
        random_state=args.random_state,
    )

    df = read_csv(args.data, config.date_col)

    max_series = args.num_samples if getattr(args, "num_samples", None) is not None else getattr(args, "max_series", 500)
    if max_series and config.id_cols:
        unique_series = df[config.id_cols].drop_duplicates()
        if len(unique_series) > max_series:
            print(f"Downsampling from {len(unique_series)} to {max_series} time series to prevent OOM.")
            sampled_series = unique_series.sample(n=max_series, random_state=config.random_state)
            df = df.merge(sampled_series, on=config.id_cols, how='inner')
    elif max_series and len(df) > 500000:
        print(f"Truncating single huge series to last 500,000 rows to prevent OOM.")
        df = df.tail(500000).copy()

    required = [config.target_col, *config.id_cols]
    if config.date_col:
        required.append(config.date_col)
    validate_columns(df, required, "input data")

    df = add_time_series_features(df, config)
    df = df.dropna(subset=[config.target_col]).copy()
    feature_cols = infer_feature_columns(df, config)
    if not feature_cols:
        raise ValueError(f"No usable feature columns found in the dataset. Available columns: {', '.join(df.columns.tolist())}")
    all_null_features = [col for col in feature_cols if df[col].isna().all()]
    if all_null_features:
        feature_cols = [col for col in feature_cols if col not in all_null_features]
        print("Skipping all-null feature columns: " + ", ".join(all_null_features))
    categorical_cols, numeric_cols = infer_column_types(df, feature_cols, config)

    train_df, validation_df = split_train_validation(df, config)
    pipeline = build_pipeline(categorical_cols, numeric_cols, make_model(args))
    pipeline.fit(train_df[feature_cols], train_df[config.target_col])

    predictions = pipeline.predict(validation_df[feature_cols])
    if config.clip_negative_predictions:
        predictions = np.clip(predictions, 0, None)

    metrics = prediction_metric_rows(validation_df[config.target_col], predictions)
    metrics.update(
        {
            "model": config.model_name,
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(validation_df)),
            "target_col": config.target_col,
        }
    )

    prediction_cols = [col for col in [*config.id_cols, config.date_col, config.target_col] if col]
    validation_predictions = validation_df[prediction_cols].copy()
    validation_predictions["prediction"] = predictions
    validation_predictions["error"] = validation_predictions[config.target_col] - validation_predictions["prediction"]

    # -- Compute time-series context tail for inference lag reconstruction --
    ts_context_tail = pd.DataFrame()
    if config.lag_days or config.rolling_windows:
        # The context needed per group is max(max_lag, max_shift + max_window) + 1
        all_values = list(config.lag_days) + list(config.rolling_windows)
        context_rows = max(all_values, default=0) + 1
        if config.rolling_windows and config.lag_days:
            # Rolling features use shift(1) then rolling(window), so need max(lag, window+1)
            context_rows = max(context_rows, max(config.rolling_windows) + 1)
        if context_rows > 1:
            if config.id_cols:
                ts_context_tail = df.groupby(config.id_cols).tail(context_rows)
            else:
                ts_context_tail = df.tail(context_rows)
            # Cap to prevent oversized bundles
            MAX_CONTEXT_ROWS = 10_000
            if len(ts_context_tail) > MAX_CONTEXT_ROWS:
                print(f"[train] Capping time-series context tail from {len(ts_context_tail)} to {MAX_CONTEXT_ROWS} rows")
                ts_context_tail = ts_context_tail.tail(MAX_CONTEXT_ROWS)
            print(f"[train] Saved {len(ts_context_tail)} historical context rows for inference lag/rolling features")

    bundle = {
        "pipeline": pipeline,
        "config": asdict(config),
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols,
        "ts_context_tail": ts_context_tail,
        "ts_context_rows": context_rows if (config.lag_days or config.rolling_windows) else 0,
    }
    joblib.dump(bundle, output_dir / "model_bundle.joblib")
    validation_predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(output_dir / "metrics.csv", index=False)
    pd.Series(feature_cols, name="feature").to_csv(output_dir / "feature_columns.csv", index=False)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    write_validation_forecast_plot(
        validation_predictions=validation_predictions,
        output_dir=output_dir,
        model_label=config.model_name,
        target_col=config.target_col,
        date_col=config.date_col,
    )

    print("Training complete.")
    print(f"Model bundle: {output_dir / 'model_bundle.joblib'}")
    print(f"Metrics: {output_dir / 'metrics.csv'}")
    print(pd.DataFrame([metrics]).to_string(index=False))
    print_tagged_metrics(metrics)

    # Promote newly trained artifact to active
    dataset_name = getattr(args, "dataset_name", "") or ""
    train_job_id_str = os.environ.get("JOB_ID", "")
    train_job_id = int(train_job_id_str) if train_job_id_str.isdigit() else None
    write_active_model_meta(output_dir, dataset_name, train_job_id)


def predict(args: argparse.Namespace) -> None:
    bundle = joblib.load(args.model_bundle)
    if "pipeline" not in bundle and ("estimator" in bundle or "model" in bundle):
        config = bundle.get("config", {})
        df = read_csv(args.data)
        df = apply_column_map(df, config.get("column_map", {}))
        df = add_basic_date_features(df, config.get("date_col"))
        df = apply_one_hot(df, config.get("one_hot_cols", []))
        feature_cols = bundle["feature_cols"]
        default_values = config.get("default_values", {})
        missing_features = [col for col in feature_cols if col not in df.columns]
        for col in missing_features:
            if col in default_values:
                df[col] = default_values[col]
        still_missing = [col for col in feature_cols if col not in df.columns]
        if still_missing and not config.get("fill_missing_features"):
            raise ValueError(f"prediction data missing columns: {', '.join(still_missing)}")
        for col in still_missing:
            df[col] = parse_scalar(config.get("missing_value", 0))
        validate_columns(df, feature_cols, "prediction data")
        model = bundle.get("estimator") or bundle.get("model")
        predictions = model.predict(prepare_estimator_features(df, feature_cols, model))
        if config.get("clip_negative_predictions"):
            predictions = np.clip(predictions, 0, None)

        output_cols = [
            col
            for col in [*config.get("id_cols", []), config.get("date_col"), config.get("target_col")]
            if col and col in df.columns
        ]
        result = df[output_cols].copy() if output_cols else pd.DataFrame(index=df.index)
        result["prediction"] = predictions
        output_path = Path(args.output) if args.output else Path(args.model_bundle).with_name("predictions.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
        if config.get("target_col") and config["target_col"] in result.columns:
            metrics = prediction_metric_rows(result[config["target_col"]], result["prediction"])
            print_tagged_metrics(metrics)
        print(f"Predictions written to: {output_path}")
        return

    config = WrapperConfig(**bundle["config"])
    df = read_csv(args.data, config.date_col)

    # -- Restore time-series context for lag/rolling feature reconstruction --
    ts_tail = bundle.get("ts_context_tail")
    prepended_context = False
    n_context = 0
    if ts_tail is not None and not ts_tail.empty and (config.lag_days or config.rolling_windows):
        n_context = len(ts_tail)
        df = pd.concat([ts_tail, df], ignore_index=True)
        prepended_context = True
        print(f"[predict] Prepended {n_context} historical context rows for lag/rolling features")

    df = add_time_series_features(df, config)

    # Slice off the prepended context rows — keep only original inference rows
    if prepended_context:
        df = df.iloc[n_context:].reset_index(drop=True)
        print(f"[predict] Removed context rows; inference data has {len(df)} rows")

    feature_cols = bundle["feature_cols"]
    missing = validate_columns(df, feature_cols, "prediction data", strict=False)
    if missing:
        print(f"[WARN] Creating {len(missing)} missing feature column(s) with value 0")
        for col in missing:
            df[col] = 0
    predictions = bundle["pipeline"].predict(df[feature_cols])
    if config.clip_negative_predictions:
        predictions = np.clip(predictions, 0, None)

    output_cols = [col for col in [*config.id_cols, config.date_col] if col and col in df.columns]
    if config.target_col in df.columns:
        output_cols.append(config.target_col)
    result = df[output_cols].copy() if output_cols else pd.DataFrame(index=df.index)
    result["prediction"] = predictions

    output_path = Path(args.output) if args.output else Path(args.model_bundle).with_name("predictions.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    # -- Always compute and print tagged metrics when target_col is present --
    if config.target_col and config.target_col in result.columns:
        metrics = prediction_metric_rows(result[config.target_col], result["prediction"])
        print_tagged_metrics(metrics)
        metrics_path = output_path.with_name(output_path.stem + "_metrics.csv")
        pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
        print(f"[predict] Metrics written to: {metrics_path}")

    print(f"Predictions written to: {output_path}")


def pkl_predict(args: argparse.Namespace) -> None:
    print(f"[predict] Model:          {args.model_pkl}")
    print(f"[predict] Dataset path:   {args.data}")
    print(f"[predict] Output:         {args.output}")
    print(f"[predict] Feature file:   {args.feature_file or '(not provided)'}")
    print(f"[predict] Feature cols:   {args.feature_cols or '(infer)'}")
    print(f"[predict] Date col:       {args.date_col or '(none)'}")
    print(f"[predict] Target col:     {args.target_col or '(none)'}")

    model = joblib.load(args.model_pkl)
    df = read_csv(args.data)
    original_shape = df.shape
    original_columns = list(df.columns)
    df = apply_column_map(df, parse_mapping(args.column_map))
    mapped_columns = list(df.columns)
    df = add_basic_date_features(df, args.date_col)
    date_feature_cols = [
        col
        for col in ["date_year", "date_month", "date_day", "date_dayofweek", "date_weekofyear"]
        if col in df.columns
    ]
    one_hot_cols = comma_list(args.one_hot_cols)
    before_one_hot_cols = set(df.columns)
    df = apply_one_hot(df, comma_list(args.one_hot_cols))
    created_one_hot_cols = sorted(set(df.columns) - before_one_hot_cols)

    feature_cols = comma_list(args.feature_cols)
    if args.feature_file:
        feature_cols = load_feature_file(args.feature_file)
    if not feature_cols:
        feature_cols = infer_model_features(model)
    if not feature_cols:
        feature_cols = infer_dataset_features_by_count(
            df,
            model,
            target_col=args.target_col,
            date_col=args.date_col,
            id_cols=comma_list(args.id_cols),
        )
        if feature_cols:
            print(f"[predict] Inferred {len(feature_cols)} feature columns from dataset order using model.n_features_in_.")
    if not feature_cols:
        raise ValueError(
            "Could not infer model features. Pass --feature-cols, provide --feature-file, or use a dataset whose non-target columns exactly match model.n_features_in_."
        )

    default_values = parse_mapping(args.default_values)
    missing_features = [col for col in feature_cols if col not in df.columns]
    default_filled_features = []
    for col in missing_features:
        if col in default_values:
            df[col] = default_values[col]
            default_filled_features.append(col)

    still_missing = [col for col in feature_cols if col not in df.columns]
    if still_missing and not args.fill_missing_features:
        raise ValueError(
            "Prediction data is missing feature columns: "
            + ", ".join(still_missing)
            + ". Pass --default-values for specific values, or use --fill-missing-features if a global fill is valid."
        )
    for col in still_missing:
        df[col] = parse_scalar(args.missing_value)

    global_filled_features = still_missing if args.fill_missing_features else []
    assert_minimum_feature_coverage(
        feature_cols,
        default_filled_features,
        global_filled_features,
        "Prediction data",
    )
    for col in comma_list(args.categorical_cols):
        if col in df.columns:
            df[col] = df[col].astype("category")

    feature_frame = prepare_estimator_features(df, feature_cols, model)
    report = {
        "input_path": args.data,
        "model_path": args.model_pkl,
        "original_rows": int(original_shape[0]),
        "original_columns": int(original_shape[1]),
        "original_column_names": original_columns,
        "mapped_column_names": mapped_columns,
        "column_map": parse_mapping(args.column_map),
        "date_col": args.date_col,
        "date_features_created": date_feature_cols,
        "one_hot_cols": one_hot_cols,
        "one_hot_features_created": created_one_hot_cols,
        "feature_rows_sent_to_model": int(feature_frame.shape[0]),
        "feature_columns_sent_to_model": int(feature_frame.shape[1]),
        "feature_names_sent_to_model": feature_cols,
        "default_filled_features": default_filled_features,
        "global_filled_features": global_filled_features,
        "categorical_cols_cast": [col for col in comma_list(args.categorical_cols) if col in df.columns],
        "predict_params": parse_json_object(args.predict_params, "--predict-params"),
    }

    print("\n[predict] Preprocessing report")
    print(f"  Input shape:         {original_shape[0]:,} rows x {original_shape[1]:,} cols")
    print(f"  Column mapping:      {len(report['column_map'])} columns")
    print(f"  Date features:       {len(date_feature_cols)}")
    print(f"  One-hot features:    {len(created_one_hot_cols)}")
    print(f"  Defaults filled:     {len(default_filled_features)}")
    print(f"  Global fills:        {len(global_filled_features)}")
    print(f"  Sent to model:       {feature_frame.shape[0]:,} rows x {feature_frame.shape[1]:,} features")

    predictions = model.predict(feature_frame, **parse_json_object(args.predict_params, "--predict-params"))
    if args.clip_negative_predictions:
        predictions = np.clip(predictions, 0, None)

    output_cols = [
        col
        for col in [*comma_list(args.id_cols), args.date_col, args.target_col]
        if col and col in df.columns
    ]
    result = df[output_cols].copy() if output_cols else pd.DataFrame(index=df.index)
    result[args.prediction_col] = predictions

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    if args.target_col and args.target_col in result.columns:
        metrics = prediction_metric_rows(result[args.target_col], result[args.prediction_col])
        metrics["model_path"] = args.model_pkl
        metrics["data_path"] = args.data
        metrics_path = Path(args.metrics_output) if args.metrics_output else output_path.with_name(output_path.stem + "_metrics.csv")
        pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
        print_tagged_metrics(metrics)
        print(f"[predict] Metrics written to: {metrics_path}")
        report["metrics_path"] = str(metrics_path)
        report["metrics"] = metrics
    elif args.target_col:
        print(f"[predict] Metrics skipped: target column '{args.target_col}' is not in output data.")

    if args.report_output:
        report_path = Path(args.report_output)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"[predict] Preprocessing report written to: {report_path}")

    print(f"Loaded model: {args.model_pkl}")
    print(f"Rows scored: {len(result):,}")
    print(f"Features used: {len(feature_cols):,}")
    print(f"Predictions written to: {output_path}")


def nearby_feature_file(model_pkl: str | Path) -> Path | None:
    model_path = Path(model_pkl)
    candidates = [
        model_path.with_name(f"{model_path.stem}_features.csv"),
        model_path.with_name("features.csv"),
        model_path.with_name("feature_columns.csv"),
    ]
    candidates.extend(sorted(model_path.parent.glob("*features.csv")))
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def continue_fitted_estimator(base_model, features, target):
    """Continue training from an existing fitted estimator when possible.

    The continuation strategy is chosen in this order:
      1. ``partial_fit`` for incremental estimators.
      2. Booster-style continuation for LightGBM / XGBoost / CatBoost wrappers.
      3. ``warm_start`` for sklearn ensemble estimators that can append trees.

    Raises when the estimator does not expose a supported continuation path so
    callers do not silently fall back to training from scratch.
    """
    is_pipeline = hasattr(base_model, "steps") and isinstance(base_model.steps, list) and len(base_model.steps) > 0
    estimator = base_model.steps[-1][1] if is_pipeline else base_model

    transformed_features = features
    if is_pipeline:
        for _, step in base_model.steps[:-1]:
            if hasattr(step, "transform"):
                transformed_features = step.transform(transformed_features)

    if hasattr(estimator, "partial_fit"):
        estimator.partial_fit(transformed_features, target)
        return base_model, "partial_fit"

    fit_method = getattr(estimator, "fit", None)
    fit_signature = None
    if fit_method:
        try:
            fit_signature = inspect.signature(fit_method)
        except (TypeError, ValueError):
            fit_signature = None

    if hasattr(estimator, "booster_") and fit_signature and "init_model" in fit_signature.parameters:
        estimator.fit(transformed_features, target, init_model=estimator.booster_)
        return base_model, "init_model=booster_"

    if hasattr(estimator, "get_booster") and fit_signature and "xgb_model" in fit_signature.parameters:
        if hasattr(estimator, "set_params"):
            try:
                estimator.set_params(enable_categorical=True)
            except Exception:
                pass
        estimator.fit(transformed_features, target, xgb_model=estimator.get_booster())
        return base_model, "xgb_model=get_booster()"

    if fit_signature and "init_model" in fit_signature.parameters:
        estimator.fit(transformed_features, target, init_model=estimator)
        return base_model, "init_model=self"

    if hasattr(estimator, "get_params"):
        params = estimator.get_params(deep=False)
        can_warm_start_rf = "warm_start" in params and "n_estimators" in params and hasattr(estimator, "estimators_")
        if can_warm_start_rf:
            current_estimators = len(getattr(estimator, "estimators_", []) or [])
            current_target = int(params.get("n_estimators") or 0)
            next_target = max(current_target + max(current_estimators, 1), current_estimators + 1)
            estimator.set_params(warm_start=True, n_estimators=next_target)
            estimator.fit(transformed_features, target)
            return base_model, f"warm_start (+{next_target - current_target} estimators)"

        can_warm_start_hist = "warm_start" in params and "max_iter" in params and hasattr(estimator, "n_iter_")
        if can_warm_start_hist:
            current_estimators = getattr(estimator, "n_iter_", 0)
            current_target = int(params.get("max_iter") or 0)
            next_target = max(current_target + max(current_estimators, 1), current_estimators + 1)
            estimator.set_params(warm_start=True, max_iter=next_target)
            estimator.fit(transformed_features, target)
            return base_model, f"warm_start (+{next_target - current_target} max_iter)"

    raise ValueError(
        "This fitted model does not support continuation from existing weights. "
        "Supported paths are partial_fit, LightGBM/XGBoost/CatBoost continuation, "
        "or warm_start ensembles with n_estimators."
    )


def estimator_objective(model) -> str:
    if hasattr(model, "get_params"):
        try:
            objective = model.get_params(deep=False).get("objective")
            if objective:
                return str(objective).lower()
        except Exception:
            pass
    objective = getattr(model, "objective", None)
    return str(objective).lower() if objective else ""


def pkl_train(args: argparse.Namespace) -> None:
    print(f"[train] Base fitted model: {args.model_pkl}")
    print(f"[train] Dataset path:      {args.data}")
    print(f"[train] Target col:        {args.target_col}")

    loaded_model = joblib.load(args.model_pkl)
    bundled_feature_cols: list[str] = []
    if isinstance(loaded_model, dict):
        bundled_feature_cols = [str(col) for col in (loaded_model.get("feature_cols") or [])]
        if loaded_model.get("pipeline") is not None:
            base_model = loaded_model["pipeline"]
        else:
            base_model = loaded_model.get("estimator") or loaded_model.get("model") or loaded_model
    else:
        base_model = loaded_model
    df = read_csv(args.data)
    original_shape = df.shape
    df = apply_column_map(df, parse_mapping(args.column_map))
    df = add_basic_date_features(df, args.date_col)
    df = apply_one_hot(df, comma_list(args.one_hot_cols))

    feature_cols = comma_list(args.feature_cols)
    feature_file = Path(args.feature_file) if args.feature_file else nearby_feature_file(args.model_pkl)
    if feature_file:
        print(f"[train] Feature file:      {feature_file}")
        feature_cols = load_feature_file(feature_file)
    if not feature_cols and bundled_feature_cols:
        feature_cols = bundled_feature_cols
    if not feature_cols:
        feature_cols = infer_model_features(base_model)
    if not feature_cols:
        feature_cols = infer_dataset_features_by_count(
            df,
            base_model,
            target_col=args.target_col,
            date_col=args.date_col,
            id_cols=comma_list(args.id_cols),
        )
        if feature_cols:
            print(f"[train] Inferred {len(feature_cols)} feature columns from dataset order using model.n_features_in_.")
    if not feature_cols:
        raise ValueError(
            "Could not infer model features from the fitted .pkl. Pass --feature-cols, place a *features.csv file next to it, or use a dataset whose non-target columns exactly match model.n_features_in_."
        )

    validate_columns(df, [args.target_col], "training data")
    default_values = parse_mapping(args.default_values)
    missing_features = [col for col in feature_cols if col not in df.columns]
    default_filled_features = []
    for col in missing_features:
        if col in default_values:
            df[col] = default_values[col]
            default_filled_features.append(col)

    still_missing = [col for col in feature_cols if col not in df.columns]
    if still_missing and not args.fill_missing_features:
        raise ValueError(
            "Training data is missing model feature columns: "
            + ", ".join(still_missing)
            + ". Pass --default-values for specific values, or use --fill-missing-features if a global fill is valid."
        )
    for col in still_missing:
        df[col] = parse_scalar(args.missing_value)

    global_filled_features = still_missing if args.fill_missing_features else []
    assert_minimum_feature_coverage(
        feature_cols,
        default_filled_features,
        global_filled_features,
        "Training data",
    )

    for col in comma_list(args.categorical_cols):
        if col in df.columns:
            df[col] = df[col].astype("category")

    if is_lightgbm_model(base_model) or is_xgboost_model(base_model):
        for col in feature_cols:
            if col in df.columns and df[col].dtype.name in {"object", "bool"}:
                df[col] = df[col].astype("category")

    trainable = df.dropna(subset=[args.target_col]).copy()
    if trainable.empty:
        raise ValueError(f"No non-null target values found in '{args.target_col}'.")

    objective = estimator_objective(base_model)
    should_clip_targets = args.clip_negative_targets or "tweedie" in objective
    negative_target_count = int((trainable[args.target_col] < 0).sum())
    if negative_target_count and should_clip_targets:
        reason = "LightGBM Tweedie objective requires non-negative labels" if "tweedie" in objective else "--clip-negative-targets was set"
        print(f"[train] Clipping {negative_target_count} negative target value(s) in '{args.target_col}' to 0.0 ({reason}).")
        trainable.loc[trainable[args.target_col] < 0, args.target_col] = 0.0

    ordered = trainable.sort_values(args.date_col).copy() if args.date_col and args.date_col in trainable.columns else trainable
    split_index = int(len(ordered) * (1 - args.validation_fraction))
    split_index = max(1, min(split_index, len(ordered) - 1))
    train_df = ordered.iloc[:split_index].copy()
    validation_df = ordered.iloc[split_index:].copy()

    train_features = prepare_estimator_features(train_df, feature_cols, base_model)
    model, continuation_mode = continue_fitted_estimator(base_model, train_features, train_df[args.target_col])
    print(f"[train] Continued training mode: {continuation_mode}")

    predictions = model.predict(prepare_estimator_features(validation_df, feature_cols, model))
    if args.clip_negative_predictions:
        predictions = np.clip(predictions, 0, None)

    metrics = prediction_metric_rows(validation_df[args.target_col], predictions)
    metrics.update(
        {
            "model_path": args.model_pkl,
            "data_path": args.data,
            "target_col": args.target_col,
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(validation_df)),
        }
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "estimator": model,
        "model": model,
        "config": {
            "source_model_pkl": str(args.model_pkl),
            "target_col": args.target_col,
            "date_col": args.date_col,
            "id_cols": comma_list(args.id_cols),
            "feature_cols": feature_cols,
            "categorical_cols": comma_list(args.categorical_cols),
            "one_hot_cols": comma_list(args.one_hot_cols),
            "column_map": parse_mapping(args.column_map),
            "default_values": parse_mapping(args.default_values),
            "fill_missing_features": args.fill_missing_features,
            "missing_value": args.missing_value,
            "clip_negative_targets": should_clip_targets,
            "clip_negative_predictions": args.clip_negative_predictions,
        },
        "feature_cols": feature_cols,
    }
    joblib.dump(bundle, output_dir / "model_bundle.joblib")

    output_cols = [
        col
        for col in [*comma_list(args.id_cols), args.date_col, args.target_col]
        if col and col in validation_df.columns
    ]
    validation_predictions = validation_df[output_cols].copy() if output_cols else pd.DataFrame(index=validation_df.index)
    validation_predictions["prediction"] = predictions
    validation_predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    pd.DataFrame([metrics]).to_csv(output_dir / "metrics.csv", index=False)
    pd.Series(feature_cols, name="feature").to_csv(output_dir / "feature_columns.csv", index=False)
    (output_dir / "preprocessing_report.json").write_text(
        json.dumps(
            {
                "input_path": args.data,
                "source_model_pkl": args.model_pkl,
                "original_rows": int(original_shape[0]),
                "original_columns": int(original_shape[1]),
                "features": feature_cols,
                "default_filled_features": default_filled_features,
                "global_filled_features": global_filled_features,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    write_validation_forecast_plot(
        validation_predictions=validation_predictions,
        output_dir=output_dir,
        model_label=Path(args.model_pkl).stem,
        target_col=args.target_col,
        date_col=args.date_col,
    )

    print_tagged_metrics(metrics)
    print("Training complete.")
    print(f"Model bundle: {output_dir / 'model_bundle.joblib'}")
    print(f"Metrics: {output_dir / 'metrics.csv'}")

    # Promote newly trained artifact to active
    dataset_name = getattr(args, "dataset_name", "") or ""
    train_job_id_str = os.environ.get("JOB_ID", "")
    train_job_id = int(train_job_id_str) if train_job_id_str.isdigit() else None
    write_active_model_meta(output_dir, dataset_name, train_job_id)


def main() -> None:
    args = parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    elif args.command == "pkl-predict":
        pkl_predict(args)
    elif args.command == "pkl-train":
        pkl_train(args)


if __name__ == "__main__":
    main()
