"""
run_wrapper.py — Run inference with Lag-Llama (zero-shot or fine-tuned).
Called by the AI launcher as:
    python run_wrapper.py --dataset <dataset_name> [--ckpt <path>]
                          [--finetuned] [--prediction_length N]
                          [--context_length N] [--num_samples N]
By default runs zero-shot from the pretrained checkpoint.
Pass --finetuned to load the fine-tuned predictor saved by train_wrapper.py.
Outputs forecasts and evaluation metrics to stdout, and saves a
forecast plot to JOB_OUTPUT_DIR/forecast.png (or experiments/forecasts/<dataset>/forecast.png).
"""
import argparse
import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from itertools import islice

sys.path.insert(0, str(Path(__file__).parent))
from shared_dataset_utils import load_dataset_universal, make_period_index




def compute_smape_manual(test_list, forecasts, prediction_length):
    """
    Compute sMAPE directly from raw targets and forecast medians.
    Bypasses the GluonTS Evaluator index-alignment requirement entirely.
    Returns sMAPE as a percentage (0-100).
    """
    all_smape = []
    for entry, forecast in zip(test_list, forecasts):
        actual    = np.asarray(entry["target"][-prediction_length:], dtype=float)
        predicted = forecast.quantile(0.5)
        n         = min(len(actual), len(predicted))
        if n == 0:
            continue
        a, p  = actual[:n], predicted[:n]
        denom = np.abs(a) + np.abs(p)
        ratio = np.where(denom == 0, 0.0, 2 * np.abs(a - p) / denom)
        all_smape.append(float(np.mean(ratio) * 100))
    return float(np.mean(all_smape)) if all_smape else None


def compute_rmse_manual(test_list, forecasts, prediction_length):
    all_rmse = []
    for entry, forecast in zip(test_list, forecasts):
        actual    = np.asarray(entry["target"][-prediction_length:], dtype=float)
        predicted = forecast.quantile(0.5)
        n         = min(len(actual), len(predicted))
        if n == 0:
            continue
        all_rmse.append(float(np.sqrt(np.mean((actual[:n] - predicted[:n]) ** 2))))
    return float(np.mean(all_rmse)) if all_rmse else None


def compute_wape_manual(test_list, forecasts, prediction_length):
    """Compute WAPE = sum(|actual - forecast|) / sum(|actual|) across all series.

    Returns a 0-1 fraction (multiply by 100 for a percentage).
    """
    total_abs_error = 0.0
    total_abs_actual = 0.0
    for entry, forecast in zip(test_list, forecasts):
        actual    = np.asarray(entry["target"][-prediction_length:], dtype=float)
        predicted = forecast.quantile(0.5)
        n         = min(len(actual), len(predicted))
        if n == 0:
            continue
        total_abs_error  += float(np.abs(actual[:n] - predicted[:n]).sum())
        total_abs_actual += float(np.abs(actual[:n]).sum())
    return float(total_abs_error / max(total_abs_actual, 1e-9)) if total_abs_actual > 0 else None


def parse_args():
    p = argparse.ArgumentParser(description="Run Lag-Llama inference on a Monash dataset")
    p.add_argument("--dataset",           type=str,  required=True)
    p.add_argument("--dataset_path", type=str, default=None,
               help="Path to local CSV, JSON file, or folder (overrides GluonTS registry)")
    p.add_argument("--ckpt",              type=str,  default="lag-llama.ckpt")
    p.add_argument("--model",             type=str,  default=None)
    p.add_argument("--finetuned",         action="store_true")
    p.add_argument("--prediction_length", type=int,  default=None)
    p.add_argument("--context_length",    type=int,  default=32)
    p.add_argument("--num_samples",       type=int,  default=100)
    p.add_argument("--num_series",        type=int,  default=4)
    p.add_argument("--device",            type=str,  default="cpu")
    p.add_argument("--target_col",        type=str,  default=None,
               help="Name of the target column in CSV (auto-detected if not set)")
    p.add_argument("--date_col",          type=str,  default=None,
               help="Name of the date column in CSV (auto-detected if not set)")
    p.add_argument("--max_series",        type=int,  default=None,
               help="Maximum number of series to load from CSV/folder")
    return p.parse_args()


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    args = parse_args()
    script_dir = Path(__file__).parent

    # ── lazy-import heavy deps ────────────────────────────────────────────────
    from gluonts.evaluation import Evaluator
    from lag_llama.gluon.estimator import LagLlamaEstimator

    # ── load dataset ──────────────────────────────────────────────────────────
    print(f"[run] Loading dataset: {args.dataset}")
    try:
        dataset = load_dataset_universal(
            args.dataset,
            dataset_path=getattr(args, 'dataset_path', None),
            target_col=getattr(args, 'target_col', None),
            date_col=getattr(args, 'date_col', None),
            max_series=getattr(args, 'max_series', None),
        )
        print("  Dataset loaded.")
    except Exception as e:
        print(f"[ERROR] Could not load dataset '{args.dataset}': {e}")
        sys.exit(1)

    prediction_length = args.prediction_length or dataset.metadata.prediction_length
    print(f"[run] Prediction length: {prediction_length}")

    test_list = list(dataset.test)
    freq = dataset.metadata.freq
    tss = []
    for entry in test_list:
        idx = make_period_index(entry, len(entry["target"]), freq)
        tss.append(pd.Series(entry["target"], index=idx))

    # ── load predictor ────────────────────────────────────────────────────────
    model_root = Path(args.model).resolve() if args.model else script_dir
    finetuned_dir = model_root / "experiments" / "finetuned" / args.dataset
    if finetuned_dir.exists() and any(finetuned_dir.iterdir()):
        from gluonts.model.predictor import Predictor
        print(f"[run] Loading fine-tuned predictor from: {finetuned_dir}")
        predictor = Predictor.deserialize(finetuned_dir)
    elif args.finetuned and args.model:
        from gluonts.model.predictor import Predictor
        explicit_model = Path(args.model)
        if explicit_model.exists() and explicit_model.is_dir():
            print(f"[run] Loading explicit fine-tuned predictor from: {explicit_model}")
            predictor = Predictor.deserialize(explicit_model)
        else:
            print(f"[ERROR] No fine-tuned predictor found at {explicit_model}")
            sys.exit(1)
    else:
        ckpt_path = Path(args.ckpt)
        if not ckpt_path.is_absolute():
            ckpt_path = script_dir / ckpt_path
        if not ckpt_path.exists():
            print(f"[ERROR] Checkpoint not found: {ckpt_path}")
            sys.exit(1)
        print(f"[run] Loading pretrained checkpoint: {ckpt_path}")
        ckpt = torch.load(str(ckpt_path), map_location=args.device, weights_only=False)
        print("[run] Checkpoint loaded")
        estimator_args = ckpt["hyper_parameters"]["model_kwargs"]
        estimator = LagLlamaEstimator(
            ckpt_path=str(ckpt_path),
            prediction_length=prediction_length,
            context_length=args.context_length,
            input_size=estimator_args["input_size"],
            n_layer=estimator_args["n_layer"],
            n_embd_per_head=estimator_args["n_embd_per_head"],
            n_head=estimator_args["n_head"],
            scaling=estimator_args["scaling"],
            time_feat=estimator_args["time_feat"],
            num_parallel_samples=args.num_samples,
            trainer_kwargs={"accelerator": "cpu"},
        )
        print("[run] Estimator created")
        lightning_module = estimator.create_lightning_module()
        print("[run] Lightning module created")
        transformation = estimator.create_transformation()
        print("[run] Transformation created")
        predictor = estimator.create_predictor(transformation, lightning_module)
        print("[run] Predictor ready")
        predictor.batch_size = 1

    # ── run inference ─────────────────────────────────────────────────────────
    print(f"\n[run] Generating forecasts (num_samples={args.num_samples})...")
    total = len(test_list)
    print(f"[run] Total test instances: {total}")
    from gluonts.dataset.common import ListDataset
    freq = dataset.metadata.freq
    forecasts = []
    for i, entry in enumerate(test_list):
        single  = ListDataset([entry], freq=freq)
        fc_list = list(predictor.predict(single))
        if fc_list:
            forecasts.append(fc_list[0])
        pct = ((i + 1) / total) * 100
        print(f"[run] Series {i+1}/{total} done ({pct:.1f}%)")
    print(f"[run] Generated {len(forecasts)} forecasts.")

    # ── evaluate ──────────────────────────────────────────────────────────────
    # FIX 1: always initialise agg_metrics before the try block
    # FIX 2: on AssertionError (index alignment), fall back to manual numpy sMAPE
    # FIX 3: GluonTS returns sMAPE in 0-1 range — multiply by 100 before emitting
    print("\n[run] Evaluating...")
    agg_metrics = {}
    try:
        evaluator = Evaluator()
        agg_metrics, _ = evaluator(iter(tss), iter(forecasts))
        print("\n[run] ── Evaluation Results ──────────────────────")
        for k in ["MASE", "MAPE", "sMAPE", "RMSE", "mean_wQuantileLoss"]:
            if k in agg_metrics:
                print(f"  {k:25s}: {agg_metrics[k]:.4f}")
        print("[run] ─────────────────────────────────────────────")
    except AssertionError:
        print("[run] GluonTS evaluator failed (index alignment) — computing sMAPE manually...")
        smape_manual = compute_smape_manual(test_list, forecasts, prediction_length)
        rmse_manual  = compute_rmse_manual(test_list, forecasts, prediction_length)
        if smape_manual is not None:
            # Store in the same 0-1 scale as GluonTS for consistent downstream handling
            agg_metrics = {"sMAPE": smape_manual / 100}
            if rmse_manual is not None:
                agg_metrics["RMSE"] = rmse_manual
            print(f"[run] Manual sMAPE : {smape_manual:.4f}%")
            if rmse_manual is not None:
                print(f"[run] Manual RMSE  : {rmse_manual:.4f}")
        else:
            print("[run] Manual evaluation also failed — no valid series to compare.")

    # ── emit tagged lines for the launcher to parse ──────────────────────
    # These exact formats are matched by parseMetrics() in server.js:
    #   [WAPE]  <0-1 fraction, e.g. 0.0876>
    #   [SMAPE] <0-200 percentage, e.g. 14.73>
    #   [RMSE]  <value in original units>
    if agg_metrics and "sMAPE" in agg_metrics:
        # GluonTS sMAPE is 0-1, convert to percentage
        smape_pct = agg_metrics["sMAPE"] * 100
        # Always compute WAPE manually (GluonTS Evaluator does not expose WAPE)
        wape_val = compute_wape_manual(test_list, forecasts, prediction_length)
        if wape_val is not None:
            print(f"[WAPE]     {wape_val:.6f}", flush=True)
        print(f"[SMAPE]    {smape_pct:.4f}", flush=True)
        if "RMSE" in agg_metrics:
            print(f"[RMSE]     {agg_metrics['RMSE']:.4f}", flush=True)
    else:
        print("[SMAPE] unavailable", flush=True)

    # ── plot ──────────────────────────────────────────────────────────────────
    job_out = os.environ.get("JOB_OUTPUT_DIR")
    out_dir = Path(job_out) if job_out else script_dir / "experiments" / "forecasts" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "forecast.png"

    n = min(args.num_series, len(forecasts))
    if n == 0:
        print("[run] No forecasts to plot.")
        sys.exit(0)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n))
    if n == 1:
        axes = [axes]

    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#070a0e")
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e2530")

    for i, (forecast, ts) in enumerate(islice(zip(forecasts, tss), n)):
        ax      = axes[i]
        history = ts[-3 * prediction_length:]
        ax.plot(history.index.to_timestamp(), history.values,
                color="#5a8a9f", linewidth=1.2, label="History")
        fc_idx = pd.period_range(start=forecast.start_date, periods=forecast.prediction_length)
        fc_dates = fc_idx.to_timestamp()
        ax.plot(fc_dates, forecast.quantile(0.5),
                color="#00d4ff", linewidth=1.5, label="Median forecast")
        ax.fill_between(
            fc_dates,
            forecast.quantile(0.1),
            forecast.quantile(0.9),
            alpha=0.25, color="#00d4ff", label="80% interval",
        )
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
