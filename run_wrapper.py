from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

def dataset_columns(path: str | None) -> list[str]:
    if not path:
        return []
    data_path = Path(path)
    if data_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_schema(data_path).names
    import pandas as pd
    return list(pd.read_csv(data_path, nrows=0).columns)


def safe_dataset_dir_name(name: str) -> str:
    safe = "".join(ch for ch in str(name).strip() if ch.isalnum() or ch == "-").strip("-")
    return safe[:120] or "dataset"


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


def render_forecast_plot(
    df: Any,
    output_path: Path,
    pred_col: str = "prediction",
    date_col: str | None = None,
    actual_col: str | None = None,
) -> None:
    import pandas as pd
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_df = df.copy()
    if pred_col not in plot_df.columns:
        return

    plot_df[pred_col] = pd.to_numeric(plot_df[pred_col], errors="coerce")
    plot_df = plot_df.dropna(subset=[pred_col]).copy()
    if plot_df.empty:
        return

    resolved_actual_col = actual_col if actual_col in plot_df.columns else None
    if resolved_actual_col is None:
        for candidate in ["target", "sales", "units_sold", "actual"]:
            if candidate in plot_df.columns and candidate != pred_col:
                resolved_actual_col = candidate
                break

    if resolved_actual_col:
        plot_df[resolved_actual_col] = pd.to_numeric(plot_df[resolved_actual_col], errors="coerce")

    use_dates = False
    if date_col and date_col in plot_df.columns:
        plot_df[date_col] = pd.to_datetime(plot_df[date_col], errors="coerce")
        if plot_df[date_col].notna().any():
            plot_df = plot_df.sort_values(by=date_col, kind="stable").reset_index(drop=True)
            use_dates = True
        else:
            plot_df = plot_df.reset_index(drop=True)
    else:
        plot_df = plot_df.reset_index(drop=True)

    x_values = plot_df[date_col] if use_dates else plot_df.index
    x_label = date_col if use_dates else "Row Index"

    plt.figure(figsize=(10, 5))
    if resolved_actual_col:
        plt.plot(x_values, plot_df[resolved_actual_col], color="#7a8793", linewidth=1.3, label="Actual")
    plt.plot(x_values, plot_df[pred_col], color="#00d4ff", linewidth=1.5, label="Prediction")

    lower_col = next((col for col in ("lower", "q10") if col in plot_df.columns), None)
    upper_col = next((col for col in ("upper", "q90") if col in plot_df.columns), None)
    if lower_col and upper_col:
        lower = pd.to_numeric(plot_df[lower_col], errors="coerce")
        upper = pd.to_numeric(plot_df[upper_col], errors="coerce")
        band_mask = lower.notna() & upper.notna()
        if band_mask.any():
            plt.fill_between(
                x_values[band_mask],
                lower[band_mask],
                upper[band_mask],
                color="skyblue",
                alpha=0.25,
                label="Prediction Interval",
            )

    title = "Prediction Forecast"
    if resolved_actual_col:
        title = "Forecast vs Actual"
    if use_dates:
        title += " (Time Ordered)"

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("Target Value")
    plt.grid(True, alpha=0.3)
    plt.legend()
    if use_dates:
        plt.gcf().autofmt_xdate()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", dpi=120)
    plt.close()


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
                        help="Explicit path to model_bundle.joblib. "
                             "Bypasses any local fallback resolution.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    wrapper = script_dir / "model_wrapper.py"
    if not args.dataset_path:
        raise ValueError("--dataset_path is required for generic tabular prediction.")

    runtime_dir = Path.cwd()

    # ── Model resolution ─────────────────────────────────────────────────────
    # 1. --model-bundle-path (explicit, from server.js or Airflow)
    # 2. --model (base .pkl fallback)
    bundle = None

    # Priority 1: explicit bundle path from orchestrator
    if args.model_bundle_path:
        explicit = Path(args.model_bundle_path)
        if explicit.suffix == ".joblib" and explicit.exists():
            bundle = explicit
            print(f"[run] Model resolved from explicit bundle path: {bundle}")
        else:
            print(f"[run] WARNING: explicit --model-bundle-path not found or unsupported: {explicit}", file=sys.stderr)

    # Priority 2: explicit base model path
    if bundle is None:
        if not args.model:
            raise ValueError("No explicit model bundle was provided and --model was not set.")
        bundle = Path(args.model)

    job_out = os.environ.get("JOB_OUTPUT_DIR", "")
    output_dir = Path(job_out) if job_out else runtime_dir / "experiments" / "forecasts" / safe_dataset_dir_name(args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "predictions.csv"

    print(f"[run] Dataset:      {args.dataset}")
    print(f"[run] Dataset path: {args.dataset_path}")
    date_col = infer_date_col(args.dataset_path, args.date_col)

    if bundle.exists() and bundle.is_file():
        print(f"[run] Using explicit bundle file: {bundle}")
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
        print(f"[run] Using explicit model path: {bundle}")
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
        import pandas as pd
        df = pd.read_csv(output)
        columns = list(df.columns)
        pred_col = next((col for col in ["prediction", "sales", "target"] if col in df.columns), None)
        if pred_col:
            actual_col = next((col for col in ["target", "sales", "units_sold", "actual"] if col in df.columns and col != pred_col), None)
            plot_path = output_dir / "forecast_inference.png"
            render_forecast_plot(
                df=df,
                output_path=plot_path,
                pred_col=pred_col,
                date_col=date_col,
                actual_col=actual_col,
            )
            print(f"[run] Forecast plot saved to: {plot_path}")
        else:
            print(f"[run] Warning: no forecast plot generated at {output}")
            print(f"[run] CSV columns: {columns}")
            print("[run] Reason: no prediction column found in predictions.csv")
    except Exception as e:
        print(f"[run] Warning: Could not generate forecast_inference.png at {output}: {e}")
        try:
            print(f"[run] CSV columns: {list(df.columns)}")
        except Exception:
            print("[run] CSV columns: unavailable")


if __name__ == "__main__":
    main()
