from __future__ import annotations

import argparse
import json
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


def safe_dataset_dir_name(name: str) -> str:
    safe = "".join(ch for ch in str(name).strip() if ch.isalnum() or ch == "-").strip("-")
    return safe[:120] or "dataset"


def resolve_active_bundle(dataset: str, runtime_dir: Path) -> tuple[Path, str]:
    """Return (bundle_path, resolution_method) for the active trained model.

    Resolution order
    ----------------
    1. Read ``experiments/finetuned/<dataset>/active_model.json`` for an
       explicit pointer written by write_active_model_meta() after training.
    2. Fall back to the raw ``model_bundle.joblib`` in that directory if no
       ``active_model.json`` exists (backward-compat with pre-existing bundles).

    The second element of the tuple is a short string describing how the
    bundle was found, for logging.
    """
    dataset_dir = safe_dataset_dir_name(dataset)
    finetuned_dir = runtime_dir / "experiments" / "finetuned" / dataset_dir

    # ── Path 1: explicit active_model.json ───────────────────────────────────
    active_meta_path = finetuned_dir / "active_model.json"
    if active_meta_path.exists():
        try:
            meta = json.loads(active_meta_path.read_text(encoding="utf-8"))
            bundle_path_str = meta.get("active_bundle_path", "")
            if bundle_path_str:
                bundle_path = Path(bundle_path_str)
                if bundle_path.exists():
                    return bundle_path, "active_model.json"
                # The pointed-to file is missing — warn and fall through
                print(
                    f"[run] WARNING: active_model.json points to a missing file: {bundle_path}. "
                    "Falling back to legacy scan.",
                    file=sys.stderr,
                )
        except Exception as exc:
            print(f"[run] WARNING: could not parse {active_meta_path}: {exc}. "
                  "Falling back to legacy scan.", file=sys.stderr)

    # ── Path 2: legacy fallback — scan for model_bundle.joblib ───────────────
    candidate = finetuned_dir / "model_bundle.joblib"
    return candidate, "legacy_scan"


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
    columns = dataset_columns(csv_path)
    if "units_sold" in columns and any(col in columns for col in ["item_id", "store_id", "d"]):
        return "units_sold"
    for candidate in ["target", "units_sold", "sales"]:
        if candidate in columns:
            return candidate
    return None


def infer_date_col(csv_path: str | None, explicit: str | None) -> str | None:
    if explicit or not csv_path:
        return explicit
    columns = dataset_columns(csv_path)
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
    parser.add_argument("--model_bundle_path", "--model-bundle-path", dest="model_bundle_path", default=None,
                        help="Explicit path to model_bundle.joblib or active_model.json. "
                             "Bypasses dataset-folder-based resolution.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    wrapper = script_dir / "model_wrapper.py"
    if not args.dataset_path:
        raise ValueError("--dataset_path is required for generic tabular prediction.")

    runtime_dir = Path.cwd()

    # ── Model resolution: 3-tier priority ────────────────────────────────────
    # 1. --model-bundle-path (explicit, from server.js or Airflow)
    # 2. resolve_active_bundle() (active_model.json → legacy scan)
    # 3. --model (base .pkl fallback)
    bundle = None
    resolution_method = "none"

    # Priority 1: explicit bundle path from orchestrator
    if args.model_bundle_path:
        explicit = Path(args.model_bundle_path)
        if explicit.name == "active_model.json" and explicit.exists():
            try:
                meta = json.loads(explicit.read_text(encoding="utf-8"))
                bundle_path_str = meta.get("active_bundle_path", "")
                if bundle_path_str:
                    bundle = Path(bundle_path_str)
                    if bundle.exists():
                        resolution_method = "explicit_active_model.json"
                        print(f"[run] Model resolved from explicit active_model.json: {bundle}")
                    else:
                        print(f"[run] WARNING: explicit active_model.json points to missing file: {bundle}", file=sys.stderr)
                        bundle = None
            except Exception as exc:
                print(f"[run] WARNING: could not parse explicit {explicit}: {exc}", file=sys.stderr)
        elif explicit.suffix == ".joblib" and explicit.exists():
            bundle = explicit
            resolution_method = "explicit_joblib"
            print(f"[run] Model resolved from explicit bundle path: {bundle}")
        else:
            print(f"[run] WARNING: explicit --model-bundle-path not found or unsupported: {explicit}", file=sys.stderr)

    # Priority 2: active_model.json / legacy scan (existing logic)
    if bundle is None:
        bundle, resolution_method = resolve_active_bundle(args.dataset, runtime_dir)
        if resolution_method == "active_model.json":
            print(f"[run] Active model resolved from active_model.json: {bundle}")
        else:
            print(f"[run] Active model resolved by fallback scan: {bundle}")

    # Also apply the usability filter (skip bundles with >60% auto-filled features)
    if bundle.exists() and not bundle_looks_usable(bundle):
        print(f"[run] Finetuned bundle at {bundle} failed usability check; will attempt base model.")
        if not args.model:
            raise ValueError(
                "Finetuned bundle failed usability check and --model was not provided."
            )
        bundle = Path(args.model)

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
        print("[run] No finetuned bundle found in any expected location.")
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

    try:
        import matplotlib.pyplot as plt
        import pandas as pd
        import numpy as np

        df = pd.read_csv(output)
        
        pred_col = None
        for col in ["prediction", "sales", "target"]:
            if col in df.columns:
                pred_col = col
                break
                
        if pred_col:
            df = df.sort_values(by=pred_col).reset_index(drop=True)
            
            plt.figure(figsize=(10, 5))
            plt.plot(df.index, df[pred_col], color='blue', label='Median Prediction')
            
            # If interval columns exist, plot them
            if "lower" in df.columns and "upper" in df.columns:
                plt.fill_between(df.index, df["lower"], df["upper"], color='skyblue', alpha=0.4, label='Prediction Interval (10th - 90th)')
            elif "q10" in df.columns and "q90" in df.columns:
                plt.fill_between(df.index, df["q10"], df["q90"], color='skyblue', alpha=0.4, label='Prediction Interval (10th - 90th)')
            else:
                # To match the requested aesthetic roughly, if no interval data is present,
                # we don't plot the interval. The user can add quantile outputs to their model later.
                pass
                
            model_str = str(args.model) + str(bundle)
            plt.title("Prediction Interval using LightGBM Quantile Regression" if "lightgbm" in model_str.lower() else "Prediction Graph")
            plt.xlabel("Test Sample")
            plt.ylabel("Target Value")
            plt.grid(True)
            plt.legend()
            
            plot_path = output_dir / "forecast.png"
            plt.savefig(plot_path, bbox_inches='tight')
            plt.close()
            print(f"[run] Forecast plot saved to: {plot_path}")
    except Exception as e:
        print(f"[run] Warning: Could not generate forecast.png: {e}")


if __name__ == "__main__":
    main()
