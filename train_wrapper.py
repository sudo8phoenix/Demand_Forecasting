from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def dataset_columns(path: str | None) -> list[str]:
    if not path:
        return []
    data_path = Path(path)
    if data_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_schema(data_path).names
    return list(pd.read_csv(data_path, nrows=0).columns)


def comma_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def safe_dataset_dir_name(name: str) -> str:
    safe = "".join(ch for ch in str(name).strip() if ch.isalnum() or ch == "-").strip("-")
    return safe[:120] or "dataset"

def infer_target_col(csv_path: str | None, explicit: str | None) -> str:
    if explicit:
        return explicit
    if not csv_path:
        raise ValueError("Training a tabular model requires --dataset_path and --target_col.")
    columns = dataset_columns(csv_path)
    if "units_sold" in columns and any(col in columns for col in ["item_id", "store_id", "d"]):
        return "units_sold"
    for candidate in ["target", "units_sold", "sales"]:
        if candidate in columns:
            return candidate
    raise ValueError(
        "Could not infer target column. Pass --target_col. Preferred names are target, units_sold, or sales."
    )


def infer_date_col(csv_path: str | None, explicit: str | None) -> str | None:
    if explicit or not csv_path:
        return explicit
    columns = dataset_columns(csv_path)
    for candidate in ["date", "timestamp", "datetime", "time"]:
        if candidate in columns:
            return candidate
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launcher adapter for generic tabular model training.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--target_col", "--target-col", dest="target_col", default=None)
    parser.add_argument("--date_col", "--date-col", dest="date_col", default=None)
    parser.add_argument("--id_cols", "--id-cols", dest="id_cols", default="")
    parser.add_argument("--feature_cols", "--feature-cols", dest="feature_cols", default="")
    parser.add_argument("--categorical_cols", "--categorical-cols", dest="categorical_cols", default="")
    parser.add_argument("--numeric_cols", "--numeric-cols", dest="numeric_cols", default="")
    parser.add_argument("--model_type", "--model-type", dest="model_type", default="random_forest")
    parser.add_argument("--validation_fraction", "--validation-fraction", dest="validation_fraction", type=float, default=0.2)
    parser.add_argument("--validation_days", "--validation-days", dest="validation_days", type=int, default=None)
    parser.add_argument("--lag_days", "--lag-days", dest="lag_days", default="")
    parser.add_argument("--rolling_windows", "--rolling-windows", dest="rolling_windows", default="")
    parser.add_argument("--feature_file", "--feature-file", dest="feature_file", default=None)
    parser.add_argument("--one_hot_cols", "--one-hot-cols", dest="one_hot_cols", default="")
    parser.add_argument("--column_map", "--column-map", dest="column_map", default="")
    parser.add_argument("--default_values", "--default-values", dest="default_values", default="")
    parser.add_argument("--fill_missing_features", "--fill-missing-features", dest="fill_missing_features", action="store_true")
    parser.add_argument("--missing_value", "--missing-value", dest="missing_value", default="0")
    parser.add_argument("--clip_negative_targets", "--clip-negative-targets", dest="clip_negative_targets", action="store_true")
    parser.add_argument("--clip_negative_predictions", "--clip-negative-predictions", dest="clip_negative_predictions", action="store_true")
    parser.add_argument("--n_estimators", "--n-estimators", dest="n_estimators", type=int, default=300)
    parser.add_argument("--max_depth", "--max-depth", dest="max_depth", type=int, default=None)
    parser.add_argument("--learning_rate", "--learning-rate", dest="learning_rate", type=float, default=0.05)
    parser.add_argument("--random_state", "--random-state", dest="random_state", type=int, default=42)
    parser.add_argument("--continue_training", "--continue-training", dest="continue_training", action="store_true", help="Continue training from the active finetuned bundle if it exists.")
    return parser.parse_args()


def resolve_active_bundle(dataset: str, runtime_dir: Path) -> Path | None:
    dataset_dir = safe_dataset_dir_name(dataset)
    finetuned_dir = runtime_dir / "experiments" / "finetuned" / dataset_dir
    active_meta_path = finetuned_dir / "active_model.json"
    if active_meta_path.exists():
        try:
            import json
            meta = json.loads(active_meta_path.read_text(encoding="utf-8"))
            bundle_path_str = meta.get("active_bundle_path", "")
            if bundle_path_str:
                bundle_path = Path(bundle_path_str)
                if bundle_path.exists():
                    return bundle_path
        except Exception:
            pass
    candidate = finetuned_dir / "model_bundle.joblib"
    if candidate.exists():
        return candidate
    return None


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    wrapper = script_dir / "model_wrapper.py"
    if not args.dataset_path:
        raise ValueError("--dataset_path is required for generic tabular training.")

    runtime_dir = Path.cwd()
    job_out = os.environ.get("JOB_OUTPUT_DIR", "")
    output_dir = (
        Path(job_out)
        if job_out
        else runtime_dir / "experiments" / "finetuned" / safe_dataset_dir_name(args.dataset)
    )
    target_col = infer_target_col(args.dataset_path, args.target_col)
    date_col = infer_date_col(args.dataset_path, args.date_col)

    if args.continue_training:
        active_bundle = resolve_active_bundle(args.dataset, runtime_dir)
        if active_bundle and active_bundle.exists():
            print(f"[train] Found active finetuned bundle, continuing from: {active_bundle}")
            args.model = str(active_bundle)

    if args.model and Path(args.model).suffix.lower() in {".pkl", ".joblib"}:
        cmd = [
            sys.executable,
            str(wrapper),
            "pkl-train",
            "--model-pkl",
            args.model,
            "--data",
            args.dataset_path,
            "--target-col",
            target_col,
            "--output-dir",
            str(output_dir),
            "--validation-fraction",
            str(args.validation_fraction),
            "--dataset-name",
            args.dataset,
        ]
        optional_pairs = [
            ("--date-col", date_col),
            ("--id-cols", args.id_cols),
            ("--feature-cols", args.feature_cols),
            ("--feature-file", args.feature_file),
            ("--categorical-cols", args.categorical_cols),
            ("--one-hot-cols", args.one_hot_cols),
            ("--column-map", args.column_map),
            ("--default-values", args.default_values),
            ("--missing-value", args.missing_value),
        ]
        for flag, value in optional_pairs:
            if value:
                cmd.extend([flag, value])
        if args.fill_missing_features:
            cmd.append("--fill-missing-features")
        if args.clip_negative_targets:
            cmd.append("--clip-negative-targets")
        if args.clip_negative_predictions:
            cmd.append("--clip-negative-predictions")
    else:
        cmd = [
            sys.executable,
            str(wrapper),
            "train",
            "--data",
            args.dataset_path,
            "--target-col",
            target_col,
            "--model",
            args.model_type,
            "--output-dir",
            str(output_dir),
            "--validation-fraction",
            str(args.validation_fraction),
            "--n-estimators",
            str(args.n_estimators),
            "--learning-rate",
            str(args.learning_rate),
            "--random-state",
            str(args.random_state),
            "--dataset-name",
            args.dataset,
        ]
        optional_pairs = [
            ("--date-col", date_col),
            ("--id-cols", args.id_cols),
            ("--feature-cols", args.feature_cols),
            ("--categorical-cols", args.categorical_cols),
            ("--numeric-cols", args.numeric_cols),
            ("--lag-days", args.lag_days),
            ("--rolling-windows", args.rolling_windows),
        ]
        for flag, value in optional_pairs:
            if value:
                cmd.extend([flag, value])
        if args.validation_days is not None:
            cmd.extend(["--validation-days", str(args.validation_days)])
        if args.max_depth is not None:
            cmd.extend(["--max-depth", str(args.max_depth)])
        if args.clip_negative_predictions:
            cmd.append("--clip-negative-predictions")

    print(f"[train] Dataset:      {args.dataset}")
    print(f"[train] Dataset path: {args.dataset_path}")
    print(f"[train] Output dir:   {output_dir}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f'[ERROR] Model script exited with code {e.returncode}', file=sys.stderr)
        sys.exit(e.returncode or 1)


if __name__ == "__main__":
    main()
