"""
run_wrapper.py — Run inference with Chronos-2 on a GluonTS dataset.
Called by the AI launcher as:
    python run_wrapper.py --dataset <dataset_name> [--prediction_length N]
                          [--num_samples N] [--device cpu|cuda]
"""
import argparse
import sys
import os
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from itertools import islice

from shared_dataset_utils import load_dataset_universal, make_period_index

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",           type=str, required=True)
    p.add_argument("--dataset_path", type=str, default=None,
               help="Path to local CSV or JSON file (overrides GluonTS registry)")
    p.add_argument("--model",             type=str, default=None,
                   help="Path to model folder (passed by launcher)")
    p.add_argument("--prediction_length", type=int, default=None)
    p.add_argument("--num_samples",       type=int, default=20)
    p.add_argument("--num_series",        type=int, default=4)
    p.add_argument("--device",            type=str, default="cpu")
    p.add_argument("--target_col",        type=str, default=None,
                   help="Target column name")
    p.add_argument("--date_col",          type=str, default=None,
                   help="Date column name")
    p.add_argument("--max_series",        type=int, default=500,
                   help="Max number of series to load (default 500)")
    return p.parse_args()

def main():
    args = parse_args()
    script_dir = Path(__file__).parent

    # ── load dataset ──────────────────────────────────────────────────────────
    print(f"[run] Loading dataset: {args.dataset}")
    try:
        dataset = load_dataset_universal(args.dataset, getattr(args, 'dataset_path', None),
                                          target_col=args.target_col,
                                          date_col=args.date_col,
                                          max_series=args.max_series)
        print("  Dataset loaded.")
    except Exception as e:
        print(f"[ERROR] Could not load dataset '{args.dataset}': {e}")
        sys.exit(1)

    prediction_length = args.prediction_length or dataset.metadata.prediction_length
    print(f"[run] Prediction length: {prediction_length}")

    # ── load model (finetuned takes priority over base) ───────────────────────
    finetuned_path = script_dir / "experiments" / "finetuned" / args.dataset
    base_model_path =    str(args.model or script_dir)

    if finetuned_path.exists() and any(finetuned_path.iterdir()):
        model_path = str(finetuned_path)
        print(f"[run] Finetuned weights found for '{args.dataset}', loading from: {model_path}")
    else:
        model_path = base_model_path
        print(f"[run] No finetuned weights found, loading base model from: {model_path}")

    try:
        from chronos import Chronos2Pipeline
        pipeline = Chronos2Pipeline.from_pretrained(
            model_path,
            device_map=args.device,
        )
        print("[run] Chronos-2 loaded.")
    except Exception as e:
        print(f"[ERROR] Could not load Chronos-2: {e}")
        sys.exit(1)
        
    # ── build tss ─────────────────────────────────────────────────────────────
    test_list = list(dataset.test)
    tss = []
    freq = dataset.metadata.freq
    for entry in test_list:
        start = entry["start"]
        tss.append(pd.Series(
            entry["target"],
            index=pd.period_range(start=start, periods=len(entry["target"]), freq=freq),
        ))

    # ── run inference ─────────────────────────────────────────────────────────────
    total = len(test_list)
    print(f"\n[run] Generating forecasts for {total} series (num_samples={args.num_samples})...")


    forecasts = []
    for i, (entry, ts) in enumerate(zip(test_list, tss)):
        # Build a DataFrame in the format Chronos-2 expects
        context_df = pd.DataFrame({
            "id": 0,
            "timestamp": ts.index[:-prediction_length].to_timestamp(),
            "target": entry["target"][:-prediction_length],
        })

        pred_df = pipeline.predict_df(
            context_df,
            prediction_length=prediction_length,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )

        forecasts.append(pred_df)
        pct = ((i + 1) / total) * 100
        print(f"[run] Series {i+1}/{total} done ({pct:.1f}%)")

    print(f"[run] Generated {len(forecasts)} forecasts.")
    # ── evaluate ──────────────────────────────────────────────────────────────
    print("\n[run] Evaluating...")
    agg_metrics = {}
    try:
        from gluonts.evaluation import Evaluator
        from gluonts.model.forecast import SampleForecast


        gluonts_forecasts = []
        for i, (fc, ts) in enumerate(zip(forecasts, tss)):
            start_date = ts.index[-prediction_length]
            median_col = "predictions" if "predictions" in fc.columns else "0.5"
            median_vals = fc[median_col].to_numpy().reshape(1, -1)
            gluonts_forecasts.append(SampleForecast(
                samples=median_vals,
                start_date=start_date,
            ))

        evaluator = Evaluator()
        agg_metrics, _ = evaluator(iter(tss), iter(gluonts_forecasts))
        print("\n[run] ── Evaluation Results ──────────────────────")
        for k in ["MASE", "MAPE", "sMAPE", "RMSE", "mean_wQuantileLoss"]:
            if k in agg_metrics:
                print(f"  {k:25s}: {agg_metrics[k]:.4f}")
        print("[run] ─────────────────────────────────────────────")
    except Exception as e:
        print(f"[run] Evaluation skipped: {e}")
        agg_metrics = {}

    job_out = os.environ.get("JOB_OUTPUT_DIR")
    out_dir = Path(job_out) if job_out else script_dir / "experiments" / "forecasts" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "forecast.png"

    # ── emit metrics for the launcher and persist them beside the forecast ───
    if agg_metrics and "sMAPE" in agg_metrics:
        smape_pct = float(agg_metrics["sMAPE"] * 100)
        rmse_val = agg_metrics.get("RMSE")
        # Compute WAPE from raw actuals vs median forecast
        # WAPE = sum(|actual - forecast|) / sum(|actual|)   [0-1 fraction]
        try:
            all_actuals = np.concatenate([np.asarray(entry["target"][-prediction_length:], dtype=float)
                                           for entry in test_list])
            all_preds = np.concatenate([np.asarray(fc["predictions" if "predictions" in fc.columns else "0.5"].values, dtype=float)
                                         for fc in forecasts])
            wape_val = float(np.abs(all_actuals - all_preds).sum() /
                             max(np.abs(all_actuals).sum(), 1e-9))
        except Exception:
            wape_val = None
        metrics_row = {
            "rows": sum(len(ts) for ts in tss),
            "series_count": len(tss),
            "rmse": rmse_val,
            "smape": smape_pct,
            "wape": round(wape_val, 6) if wape_val is not None else None,
            "model": "chronos2",
            "prediction_length": prediction_length,
        }
        metrics_path = out_dir / "metrics.csv"
        pd.DataFrame([metrics_row]).to_csv(metrics_path, index=False)
        print(f"Metrics: {metrics_path}", flush=True)
        if wape_val is not None:
            print(f"[WAPE]     {wape_val:.6f}", flush=True)
        print(f"[SMAPE]    {smape_pct:.4f}", flush=True)
        if rmse_val is not None:
            print(f"[RMSE]     {rmse_val:.4f}", flush=True)
    else:
        print("[SMAPE] unavailable", flush=True)

    # ── plot ──────────────────────────────────────────────────────────────────

    n = min(args.num_series, len(forecasts))
    if n == 0:
        print('[run] No forecasts generated')
        sys.exit(0)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n))
    if n == 1:
        axes = [axes]

    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#070a0e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2530")

    for i, (pred_df, ts) in enumerate(islice(zip(forecasts, tss), n)):
        ax = axes[i]
        history = ts[-3 * prediction_length:]
        forecast_index = pred_df["timestamp"]
        ax.plot(history.index.to_timestamp(), history.values,
                color="#5a8a9f", linewidth=1.2, label="History")
        ax.plot(forecast_index, pred_df["predictions"],
                color="#00d4ff", linewidth=1.5, label="Median forecast")
        ax.fill_between(forecast_index,
                pred_df["0.1"], pred_df["0.9"],
                alpha=0.25, color="#00d4ff", label="80% interval")
        ax.set_title(f"Series {i+1}", color="#7a8fa3", fontsize=10, pad=6)
        ax.tick_params(colors="#4a5568", labelsize=8)
        ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(mdates.AutoDateLocator()))
        if i == 0:
            ax.legend(fontsize=8, facecolor="#0d1117", labelcolor="#7a8fa3",
                    edgecolor="#1e2530")

    plt.tight_layout(pad=1.5)
    plt.savefig(str(plot_path), dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n[run] Forecast plot saved to: {plot_path}")
    print("[run] Done.")

if __name__ == "__main__":
    main()
