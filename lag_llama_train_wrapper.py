"""
train_wrapper.py — Fine-tune Lag-Llama on a Monash TSF dataset.

Called by the AI launcher as:
    python train_wrapper.py --dataset <dataset_name> [--prediction_length N]
                            [--context_length N] [--max_epochs N] [--lr FLOAT]

The dataset name must be one of the monash_tsf subsets, e.g.:
    weather, exchange_rate, electricity_hourly, traffic, ett_h1, ett_m2,
    pedestrian_counts, beijing_pm25, m4_hourly, m4_daily, m4_monthly ...

The fine-tuned checkpoint is saved to:
    experiments/finetuned/<dataset_name>/lag-llama-finetuned.ckpt
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import lightning as L

# Lag-Llama lives in the same repo folder — make sure it's importable
sys.path.insert(0, str(Path(__file__).parent))
from shared_dataset_utils import load_dataset_universal, make_period_index




def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune Lag-Llama on a Monash dataset")
    p.add_argument("--dataset",          type=str,   required=True,
                   help="Monash TSF dataset name, e.g. 'weather' or 'exchange_rate'")
    p.add_argument("--dataset_path", type=str, default=None,
               help="Path to local CSV, JSON file, or folder (overrides GluonTS registry)")               
    p.add_argument("--ckpt",             type=str,   default="lag-llama.ckpt",
                   help="Path to the pretrained checkpoint (default: lag-llama.ckpt)")
    p.add_argument("--prediction_length",type=int,   default=None,
                   help="Forecast horizon (default: dataset default)")
    p.add_argument("--context_length",   type=int,   default=32,
                   help="Context length fed to the model (default: 32)")
    p.add_argument("--max_epochs",       type=int,   default=5,
                   help="Max training epochs (default: 5)")
    p.add_argument("--lr",               type=float, default=5e-4,
                   help="Learning rate (default: 5e-4)")
    p.add_argument("--batch_size",       type=int,   default=64,
                   help="Batch size (default: 64)")
    p.add_argument("--num_samples",      type=int,   default=100,
                   help="Number of forecast samples for evaluation (default: 100)")
    p.add_argument("--device",           type=str,   default="cpu",
                   help="Device: cpu or cuda (default: cpu)")
    p.add_argument("--target_col",       type=str,   default=None,
                   help="Name of the target column in CSV (auto-detected if not set)")
    p.add_argument("--date_col",         type=str,   default=None,
                   help="Name of the date column in CSV (auto-detected if not set)")
    p.add_argument("--max_series",       type=int,   default=None,
                   help="Maximum number of series to load from CSV/folder")
    return p.parse_args()


def main():
    sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
    args = parse_args()
    script_dir = Path(__file__).parent

    # ── lazy-import heavy deps ────────────────────────────────────────────────
    from gluonts.evaluation import make_evaluation_predictions, Evaluator
    from lag_llama.gluon.estimator import LagLlamaEstimator

    # ── resolve checkpoint ────────────────────────────────────────────────
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = script_dir / ckpt_path
    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        print("  Download it with:")
        print("  huggingface-cli download time-series-foundation-models/Lag-Llama lag-llama.ckpt --local-dir .")
        sys.exit(1)

    # ── load dataset ──────────────────────────────────────────────────────────
    # GluonTS datasets are more reliable than HF Monash on Windows.
    # Try GluonTS first, which has its own copies of most Monash datasets.
    print(f"[train] Loading dataset: {args.dataset}")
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
    print(f"[train] Prediction length: {prediction_length}")
    print(f"[train] Context length:    {args.context_length}")
    print(f"[train] Max epochs:        {args.max_epochs}")
    print(f"[train] Learning rate:     {args.lr}")
    print(f"[train] Batch size:        {args.batch_size}")
    print(f"[train] Device:            {args.device}")

    # ── load pretrained weights ───────────────────────────────────────────────
    print(f"\n[train] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=args.device, weights_only=False)
    estimator_args = ckpt["hyper_parameters"]["model_kwargs"]

    # ── build estimator ───────────────────────────────────────────────────────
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
        batch_size=args.batch_size,
        num_parallel_samples=args.num_samples,
        trainer_kwargs={
            "max_epochs": args.max_epochs,
            "accelerator": args.device if args.device != "cpu" else "cpu",
            "enable_progress_bar": True,
        },
        lr=args.lr,
    )

    # ── train ─────────────────────────────────────────────────────────────────
    print("\n[train] Starting fine-tuning...\n")
    predictor = estimator.train(
        training_data=dataset.train,
        shuffle_buffer_length=1000,
    )

    # ── save fine-tuned predictor ─────────────────────────────────────────────
    job_out = os.environ.get("JOB_OUTPUT_DIR", "")
    out_dir = Path(job_out) if job_out else script_dir / "experiments" / "finetuned" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    predictor.serialize(out_dir)
    print(f"\n[train] Fine-tuned predictor saved to: {out_dir}")

    # ── quick evaluation ──────────────────────────────────────────────────
    print("\n[train] Running evaluation on test set...")

    import pandas as pd
    test_list = list(dataset.test)
    freq = dataset.metadata.freq
    tss = []
    for entry in test_list:
        idx = make_period_index(entry, len(entry["target"]), freq)
        tss.append(pd.Series(entry["target"], index=idx))

    try:
        forecast_it, _ = make_evaluation_predictions(
            dataset=dataset.test,
            predictor=predictor,
            num_samples=args.num_samples,
        )
        forecasts = list(forecast_it)

        evaluator = Evaluator()
        agg_metrics, _ = evaluator(iter(tss), iter(forecasts))

        smape = agg_metrics.get('sMAPE')
        rmse = agg_metrics.get('RMSE')
        
        wape = float(agg_metrics.get("abs_error", 0) / max(agg_metrics.get("abs_target_sum", 1), 1e-9))
        accuracy = round(max(0, min(100, 100 - wape * 100)), 2)

        metrics_row = {
            "rows": sum(len(ts) for ts in tss),
            "mae": agg_metrics.get("abs_error", 0) / max(sum(len(ts) for ts in tss), 1),
            "rmse": rmse,
            "wape": wape,
            "bias": 0.0,
            "r2": None,
            "model": "lag_llama",
            "train_rows": None,
            "validation_rows": sum(len(ts) for ts in tss),
            "target_col": getattr(args, "target_col", None)
        }

        metrics_csv_path = os.path.join(str(out_dir), "metrics.csv")
        pd.DataFrame([metrics_row]).to_csv(metrics_csv_path, index=False)
        
        print(f"\nMetrics: {metrics_csv_path}\n")
        print(pd.DataFrame([metrics_row]).to_string(index=False))
        print()

        if smape is not None:
            smape_pct = smape * 100
            print(f'[SMAPE] {smape_pct:.4f}')
            print(f'[ACCURACY] {accuracy:.2f}')
        if rmse is not None:
            print(f'[RMSE] {rmse:.4f}')
    except Exception as e:
        print(f"[train] Evaluation failed (non-fatal): {e}")


if __name__ == "__main__":
    main()