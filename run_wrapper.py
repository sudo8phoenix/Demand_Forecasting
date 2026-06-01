from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

def safe_dataset_dir_name(name: str) -> str:
    safe = "".join(ch for ch in str(name).strip() if ch.isalnum() or ch == "-").strip("-")
    return safe[:120] or "dataset"


def candidate_bundle_paths(dataset: str, model_path: str | None, runtime_dir: Path) -> list[Path]:
    dataset_dir = safe_dataset_dir_name(dataset)
    candidates = [runtime_dir / "experiments" / "finetuned" / dataset_dir / "model_bundle.joblib"]
    if model_path:
        resolved_model = Path(model_path).resolve()
        model_dirs = [resolved_model] if resolved_model.is_dir() else [resolved_model.parent]
        for model_dir in model_dirs:
            candidates.append(model_dir / "experiments" / "finetuned" / dataset_dir / "model_bundle.joblib")
    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            deduped.append(candidate)
            seen.add(key)
    return deduped


def bundle_looks_usable(bundle_path: Path) -> bool:
    report_path = bundle_path.with_name("preprocessing_report.json")
    if not report_path.exists():
        return True
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        return True
    features = report.get("features") or []
    global_fills = report.get("global_filled_features") or []
    if not features:
        return True
    fill_ratio = len(global_fills) / len(features)
    if fill_ratio >= 0.6:
        print(
            f"[run] Ignoring finetuned bundle at {bundle_path}: "
            f"{len(global_fills)}/{len(features)} features were auto-filled during training."
        )
        return False
    return True


def infer_target_col(csv_path: str | None, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    if not csv_path:
        return None
    columns = list(pd.read_csv(csv_path, nrows=0).columns)
    if "units_sold" in columns and any(col in columns for col in ["item_id", "store_id", "d"]):
        return "units_sold"
    for candidate in ["target", "units_sold", "sales"]:
        if candidate in columns:
            return candidate
    return None


def infer_date_col(csv_path: str | None, explicit: str | None) -> str | None:
    if explicit or not csv_path:
        return explicit
    columns = list(pd.read_csv(csv_path, nrows=0).columns)
    for candidate in ["date", "timestamp", "datetime", "time"]:
        if candidate in columns:
            return candidate
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launcher adapter for generic tabular prediction.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_path", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--target_col", "--target-col", dest="target_col", default=None)
    parser.add_argument("--date_col", "--date-col", dest="date_col", default=None)
    parser.add_argument("--id_cols", "--id-cols", dest="id_cols", default="")
    parser.add_argument("--feature_cols", "--feature-cols", dest="feature_cols", default="")
    parser.add_argument("--feature_file", "--feature-file", dest="feature_file", default=None)
    parser.add_argument("--categorical_cols", "--categorical-cols", dest="categorical_cols", default="")
    parser.add_argument("--one_hot_cols", "--one-hot-cols", dest="one_hot_cols", default="")
    parser.add_argument("--column_map", "--column-map", dest="column_map", default="")
    parser.add_argument("--default_values", "--default-values", dest="default_values", default="")
    parser.add_argument("--fill_missing_features", "--fill-missing-features", dest="fill_missing_features", action="store_true")
    parser.add_argument("--missing_value", "--missing-value", dest="missing_value", default="0")
    parser.add_argument("--clip_negative_predictions", "--clip-negative-predictions", dest="clip_negative_predictions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    wrapper = script_dir / "model_wrapper.py"
    if not args.dataset_path:
        raise ValueError("--dataset_path is required for generic tabular prediction.")

    runtime_dir = Path.cwd()
    bundle_candidates = candidate_bundle_paths(args.dataset, args.model, runtime_dir)
    bundle = next(
        (candidate for candidate in bundle_candidates if candidate.exists() and bundle_looks_usable(candidate)),
        bundle_candidates[0],
    )
    output_dir = runtime_dir / "experiments" / "forecasts" / safe_dataset_dir_name(args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "predictions.csv"

    print(f"[run] Dataset:      {args.dataset}")
    print(f"[run] Dataset path: {args.dataset_path}")
    date_col = infer_date_col(args.dataset_path, args.date_col)

    if bundle.exists():
        print(f"[run] Using finetuned bundle: {bundle}")
        cmd = [
            sys.executable,
            str(wrapper),
            "predict",
            "--data",
            args.dataset_path,
            "--model-bundle",
            str(bundle),
            "--output",
            str(output),
        ]
    else:
        if not args.model:
            raise ValueError("No finetuned bundle found and --model was not provided.")
        print("[run] No finetuned bundle found in any expected location:")
        for candidate in bundle_candidates:
            print(f"[run]   - {candidate}")
        print(f"[run] No finetuned bundle found; using fitted model: {args.model}")
        target_col = infer_target_col(args.dataset_path, args.target_col)
        cmd = [
            sys.executable,
            str(wrapper),
            "pkl-predict",
            "--model-pkl",
            args.model,
            "--data",
            args.dataset_path,
            "--output",
            str(output),
            "--report-output",
            str(output_dir / "preprocessing_report.json"),
        ]
        optional_pairs = [
            ("--target-col", target_col),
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
        if args.clip_negative_predictions:
            cmd.append("--clip-negative-predictions")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f'[ERROR] Model script exited with code {e.returncode}', file=sys.stderr)
        sys.exit(e.returncode or 1)
    print(f"[run] Predictions written to: {output}")


if __name__ == "__main__":
    main()
