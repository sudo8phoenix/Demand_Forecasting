"""
train_wrapper.py — Fine-tune Chronos-2 on a GluonTS or CSV dataset.
Called by the AI launcher as:
    python train_wrapper.py --dataset <name> [--dataset_path <path>]
                            [--max_epochs N] [--lr FLOAT] [--batch_size N]
                            [--device cpu|cuda]
"""
import argparse
import sys
import math
import shutil
from pathlib import Path
import os

import torch
import pandas as pd
import numpy as np

from shared_dataset_utils import load_dataset_universal, make_period_index

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)



# ── Args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",           type=str, required=True)
    p.add_argument("--dataset_path",      type=str, default=None)
    p.add_argument("--model",             type=str, default=None)
    p.add_argument("--prediction_length", type=int, default=None)
    p.add_argument("--context_length",    type=int, default=256)
    p.add_argument("--max_epochs",        type=int, default=5)
    p.add_argument("--lr",                type=float, default=1e-4)
    p.add_argument("--batch_size",        type=int, default=8)
    p.add_argument("--device",            type=str, default="cpu")
    p.add_argument("--target_col",        type=str, default=None,
                   help="Target column name")
    p.add_argument("--date_col",          type=str, default=None,
                   help="Date column name")
    p.add_argument("--max_series",        type=int, default=500,
                   help="Max number of series to load (default 500)")
    p.add_argument("--num_samples",       type=int, default=None,
                   help="Alias for max_series for UI compatibility")
    return p.parse_args()


# ── Window dataset ────────────────────────────────────────────────────────────

class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, train_list, context_length, prediction_length):
        self.windows = []
        stride = max(1, context_length // 2)
        for entry in train_list:
            target = np.array(entry["target"], dtype=np.float32)
            total  = context_length + prediction_length
            if len(target) < total:
                continue
            # Generate multiple sliding windows with stride
            for start_idx in range(0, len(target) - total + 1, stride):
                ctx = target[start_idx : start_idx + context_length]
                tgt = target[start_idx + context_length : start_idx + total]
                self.windows.append((ctx, tgt))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        ctx, tgt = self.windows[idx]
        return torch.tensor(ctx), torch.tensor(tgt)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args       = parse_args()
    script_dir = Path(__file__).parent

    print(f"[train] Dataset:        {args.dataset}")
    print(f"[train] Dataset path:   {args.dataset_path or '(GluonTS built-in)'}")
    print(f"[train] Max epochs:     {args.max_epochs}")
    print(f"[train] Learning rate:  {args.lr}")
    print(f"[train] Batch size:     {args.batch_size}")
    print(f"[train] Context length: {args.context_length}")
    print(f"[train] Device:         {args.device}")

    # ── Load dataset ──────────────────────────────────────────────────────────
    print(f"\n[train] Loading dataset '{args.dataset}'...")
    try:
        dataset = load_dataset_universal(args.dataset, args.dataset_path,
                                          target_col=args.target_col,
                                          date_col=args.date_col,
                                          max_series=args.max_series)
        print("  Dataset loaded.")
    except Exception as e:
        print(f"[ERROR] Could not load dataset '{args.dataset}': {e}")
        sys.exit(1)

    prediction_length = args.prediction_length or dataset.metadata.prediction_length
    freq              = dataset.metadata.freq
    print(f"[train] Prediction length: {prediction_length}  freq: {freq}")

    # ── Load model ────────────────────────────────────────────────────────────
    model_path = str(args.model or script_dir)
    print(f"\n[train] Loading Chronos-2 from: {model_path}")
    try:
        from chronos import Chronos2Pipeline
        pipeline = Chronos2Pipeline.from_pretrained(model_path, device_map=args.device)
        model    = pipeline.model
        model.train()
        print(f"[train] Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    except Exception as e:
        print(f"[ERROR] Could not load model: {e}")
        sys.exit(1)

    # ── Build training windows ────────────────────────────────────────────────
    print("\n[train] Building training windows...")
    train_list = list(dataset.train)
    ds = WindowDataset(train_list, args.context_length, prediction_length)
    if len(ds) == 0:
        print("[ERROR] No valid training windows — series too short for "
              f"context_length={args.context_length} + prediction_length={prediction_length}.")
        print(f"[ERROR] Longest series has "
              f"{max((len(e['target']) for e in train_list), default=0)} values.")
        sys.exit(1)
    print(f"[train] Training windows: {len(ds)}")

    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=min(args.batch_size, len(ds)),
        shuffle=True,
        drop_last=False,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    output_patch_size  = model.chronos_config.output_patch_size
    num_output_patches = math.ceil(prediction_length / output_patch_size)
    optimizer          = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"\n[train] Starting fine-tuning for {args.max_epochs} epochs...")
    print(f"[train] Max epochs:    {args.max_epochs}")

    total_failed_batches = 0
    total_batches = 0
    for epoch in range(args.max_epochs):
        epoch_loss, n_steps = 0.0, 0
        epoch_failed = 0
        for ctx_batch, tgt_batch in loader:
            total_batches += 1
            ctx_batch = ctx_batch.to(args.device)
            tgt_batch = tgt_batch.to(args.device)
            optimizer.zero_grad()
            try:
                group_ids = torch.arange(ctx_batch.shape[0], device=args.device)
                output    = model(
                    context=ctx_batch,
                    group_ids=group_ids,
                    future_target=tgt_batch,
                    num_output_patches=num_output_patches,
                )
                output.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += output.loss.item()
                n_steps    += 1
            except Exception as e:
                print(f"[train] Batch skipped: {e}")
                epoch_failed += 1
                continue

        total_failed_batches += epoch_failed
        if n_steps == 0:
            print(f"[ERROR] All batches failed in epoch {epoch + 1}. "
                  f"({epoch_failed} failures)")

        avg_loss = epoch_loss / max(n_steps, 1)
        pct      = ((epoch + 1) / args.max_epochs) * 100
        print(f"[train] Epoch {epoch + 1}/{args.max_epochs} — loss: {avg_loss:.4f} ({pct:.0f}%)")
        sys.stdout.flush()

    # If ALL batches across ALL epochs failed, abort
    if total_batches > 0 and total_failed_batches == total_batches:
        print(f"[ERROR] All {total_failed_batches} batches failed across all epochs. Aborting.")
        sys.exit(1)

    # ── Save ──────────────────────────────────────────────────────────────────
    job_out = os.environ.get("JOB_OUTPUT_DIR", "")
    out_dir = Path(job_out) if job_out else script_dir / "experiments" / "finetuned" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[train] Saving fine-tuned model to: {out_dir}")
    try:
        model.save_pretrained(str(out_dir))
        for fname in ["config.json", "tokenizer_config.json",
                      "chronos_config.json", "preprocessor_config.json"]:
            src = Path(model_path) / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)
        print("[train] Model saved.")
    except Exception as e:
        print(f"[ERROR] Save failed: {e}")
        sys.exit(1)

    # ── Evaluation ────────────────────────────────────────────────────────────
    print("\n[train] Running evaluation on test set (first 20 series)...")
    model.eval()
    try:
        test_list = list(dataset.test)
        n_eval    = min(20, len(test_list))

        tss = []
        for entry in test_list[:n_eval]:
            idx = make_period_index(entry, len(entry["target"]), freq)
            tss.append(pd.Series(entry["target"], index=idx))

        forecasts = []
        for i, (entry, ts) in enumerate(zip(test_list[:n_eval], tss)):
            context_ts = ts.iloc[:-prediction_length]
            context_df = pd.DataFrame({
                "id":        0,
                "timestamp": context_ts.index.to_timestamp(),
                "target":    context_ts.values,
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
            print(f"[train] Eval {i + 1}/{n_eval}")

        from gluonts.evaluation import Evaluator
        from gluonts.model.forecast import QuantileForecast

        gluonts_forecasts = []
        for fc, ts in zip(forecasts, tss):
            start_period = ts.index[-prediction_length]
            q50 = fc["predictions"].values
            q10 = fc["0.1"].values if "0.1" in fc.columns else q50
            q90 = fc["0.9"].values if "0.9" in fc.columns else q50
            gluonts_forecasts.append(QuantileForecast(
                forecast_arrays=[q10, q50, q90],
                forecast_keys=["0.1", "0.5", "0.9"],
                start_date=start_period,
            ))

        evaluator = Evaluator()
        agg_metrics, _ = evaluator(iter(tss), iter(gluonts_forecasts))

        smape    = agg_metrics.get("sMAPE")
        rmse     = agg_metrics.get("RMSE")
        
        wape = float(agg_metrics.get("abs_error", 0) / max(agg_metrics.get("abs_target_sum", 1), 1e-9))
        accuracy = round(max(0, min(100, 100 - wape * 100)), 2)

        metrics_row = {
            "rows": sum(len(ts) for ts in tss),
            "mae": agg_metrics.get("abs_error", 0) / max(sum(len(ts) for ts in tss), 1),
            "rmse": rmse,
            "wape": wape,
            "bias": 0.0,
            "r2": None,
            "model": "chronos",
            "train_rows": None,
            "validation_rows": sum(len(ts) for ts in tss),
            "target_col": getattr(args, "target_col", None)
        }

        metrics_csv_path = os.path.join(str(out_dir), "metrics.csv")
        pd.DataFrame([metrics_row]).to_csv(metrics_csv_path, index=False)
        
        print(f"\nMetrics: {metrics_csv_path}\n")
        print(pd.DataFrame([metrics_row]).to_string(index=False))
        print()

        # Emit tagged lines so server.js parseMetrics() can pick them up
        if smape    is not None: print(f"[SMAPE]    {smape * 100:.4f}")
        if rmse     is not None: print(f"[RMSE]     {rmse:.4f}")
        if accuracy is not None: print(f"[ACCURACY] {accuracy:.2f}")

    except Exception as e:
        print(f"[train] Evaluation skipped: {e}")

    print("\n[train] Done.")


if __name__ == "__main__":
    main()