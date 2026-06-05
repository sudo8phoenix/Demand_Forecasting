from __future__ import annotations

import os
import subprocess
import requests
import re
import json
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


LAUNCHER_CONTAINER = os.environ.get("M5_LAUNCHER_CONTAINER", "launcher-app")
M5_SCRIPT = os.environ.get("M5_SCRIPT", "/app/m5_etl.py")
DEFAULT_BUNDLE_DIR = os.environ.get("M5_BUNDLE_DIR", "/app/datasets/m5_bundle")
DEFAULT_WORK_DIR = os.environ.get("M5_WORK_DIR", "/app/m5_runs")
DEFAULT_MODELS_DIR = os.environ.get("M5_MODELS_DIR") or os.environ.get("MODELS_DIR") or "/app/models"
LAUNCHER_URL = os.environ.get("LAUNCHER_URL", "http://host.docker.internal:5557")

default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def _conf(ctx, key: str, default: str = "") -> str:
    value = (ctx["dag_run"].conf or {}).get(key, default)
    return str(value) if value is not None else default


def _run_m5(command: str, **ctx) -> None:
    run_id = _conf(ctx, "run_id", ctx["dag_run"].run_id.replace(":", "_").replace("+", "_"))
    max_train_rows_default = "2000000" if command == "train" else "0"
    args = [
        "docker",
        "exec",
        LAUNCHER_CONTAINER,
        "python3",
        "-u",
        M5_SCRIPT,
        command,
        "--bundle-dir",
        _conf(ctx, "bundle_dir", DEFAULT_BUNDLE_DIR),
        "--work-dir",
        _conf(ctx, "work_dir", DEFAULT_WORK_DIR),
        "--models-dir",
        _conf(ctx, "models_dir", DEFAULT_MODELS_DIR),
        "--run-id",
        run_id,
        "--version",
        _conf(ctx, "version", run_id),
        "--model-type",
        _conf(ctx, "model_type", "hist_gradient_boosting"),
        "--max-train-rows",
        _conf(ctx, "max_train_rows", max_train_rows_default),
        "--transform-chunk-series",
        _conf(ctx, "transform_chunk_series", "500"),
    ]
    
    if _conf(ctx, "learning_rate"):
        args.extend(["--learning-rate", _conf(ctx, "learning_rate")])
    if _conf(ctx, "n_estimators"):
        args.extend(["--n-estimators", _conf(ctx, "n_estimators")])
    if _conf(ctx, "num_leaves"):
        args.extend(["--num-leaves", _conf(ctx, "num_leaves")])
    if _conf(ctx, "max_depth"):
        args.extend(["--max-depth", _conf(ctx, "max_depth")])
        
    print(f"[m5_airflow] running task={command} container={LAUNCHER_CONTAINER} run_id={run_id}")
    try:
        res = subprocess.run(args, check=True, capture_output=True, text=True)
        print(res.stdout)
        if res.stderr:
            print(res.stderr)
        
        if command == "train":
            smape = re.search(r'\[SMAPE\]\s+([\d.]+)', res.stdout)
            accuracy = re.search(r'\[ACCURACY\]\s+([\d.]+)', res.stdout)
            rmse = re.search(r'\[RMSE\]\s+([\d.]+)', res.stdout)
            wape = re.search(r'\[WAPE\]\s+([\d.]+)', res.stdout)
            
            smape_val = float(smape.group(1)) if smape else None
            accuracy_val = float(accuracy.group(1)) if accuracy else None
            rmse_val = float(rmse.group(1)) if rmse else None
            wape_val = float(wape.group(1)) if wape else None
            
            def _resolve_launcher_job_id() -> int | None:
                try:
                    jobs_resp = requests.get(f"{LAUNCHER_URL}/api/jobs", timeout=10)
                    jobs_resp.raise_for_status()
                    jobs_list = jobs_resp.json().get("jobs", [])
                except Exception as exc:
                    print(f"[m5_airflow] Could not fetch job list: {exc}")
                    return None

                candidates = []
                for job in jobs_list:
                    if job.get("type") != "pipeline":
                        continue
                    extra = str(job.get("extra_args") or "")
                    if "m5_pipeline_train" not in extra:
                        continue
                    if run_id in extra or ctx["dag_run"].run_id in extra or "m5_pipeline_train" in extra:
                        candidates.append(job)

                if not candidates:
                    candidates = [
                        job for job in jobs_list
                        if job.get("type") == "pipeline" and "m5_pipeline_train" in str(job.get("extra_args") or "")
                    ]

                if not candidates:
                    return None

                def started_ms(job):
                    try:
                        return int(job.get("started_at") or 0)
                    except Exception:
                        return 0

                candidates.sort(key=started_ms, reverse=True)
                return candidates[0].get("id")

            job_id = _resolve_launcher_job_id()
            if job_id is None:
                print("[m5_airflow] Could not determine launcher job id for forecast upload")
            
            try:
                dataset_name = _conf(ctx, "dataset_name", "") or _conf(ctx, "bundle_dir", "").rstrip("/").split("/")[-1] or "m5_bundle"
                metrics = {
                    "model_name": "m5_pipeline_train",
                    "dataset_name": dataset_name,
                    "smape": smape_val,
                    "rmse": rmse_val,
                    "wape": wape_val,
                    "accuracy": accuracy_val,
                    "job_id": job_id if job_id is not None else 0,
                }
                requests.post(f"{LAUNCHER_URL}/api/accuracy", json=metrics, timeout=10)
                print(f"[m5_airflow] Posted metrics to {LAUNCHER_URL}/api/accuracy")
                
                if job_id is not None:
                    # Upload the generated forecast.png to the launcher via the new endpoint
                    # m5_etl.py writes to models_dir / "m5_versions" / safe_name(version)
                    def safe_name(value: str) -> str:
                        safe = "".join(ch for ch in str(value).strip() if ch.isalnum() or ch in {"-", "_"}).strip("-_")
                        return safe[:120] or "m5"
                    version_val = safe_name(_conf(ctx, "version", run_id))
                    version_dir = f"{_conf(ctx, 'models_dir', DEFAULT_MODELS_DIR)}/m5_versions/{version_val}"
                    cat_res = subprocess.run([
                        "docker", "exec", LAUNCHER_CONTAINER, "cat", f"{version_dir}/forecast.png"
                    ], capture_output=True, check=False)
                    if cat_res.returncode == 0 and cat_res.stdout:
                        requests.post(f"{LAUNCHER_URL}/api/jobs/{job_id}/forecast.png", 
                                      data=cat_res.stdout, 
                                      headers={"Content-Type": "image/png"}, 
                                      timeout=10)
                        print(f"[m5_airflow] Posted forecast.png to {LAUNCHER_URL}/api/jobs/{job_id}/forecast.png")
                    else:
                        print(f"[m5_airflow] Could not fetch forecast.png from container: {cat_res.stderr}")
            except Exception as exc:
                print(f"[m5_airflow] Could not post metrics/image: {exc}")

    except FileNotFoundError as exc:
        raise RuntimeError(
            "docker CLI is not available inside the Airflow task environment. "
            "Install Docker CLI and mount the Docker socket for Airflow, or run this DAG where docker exec can reach the launcher container."
        ) from exc
    except subprocess.CalledProcessError as exc:
        if exc.stdout:
            print(exc.stdout)
        if exc.stderr:
            print(exc.stderr)
        raise RuntimeError(f"M5 task '{command}' failed with exit code {exc.returncode}; see task log above for structured m5_error details.") from exc


with DAG(
    dag_id="m5_pipeline_train",
    default_args=default_args,
    description="M5 bundle ETL -> contract validation -> train -> smoke test -> promote",
    schedule_interval=None,
    start_date=datetime(2026, 5, 11),
    catchup=False,
    tags=["launcher", "m5", "training"],
    params={
        "bundle_dir": DEFAULT_BUNDLE_DIR,
        "work_dir": DEFAULT_WORK_DIR,
        "models_dir": DEFAULT_MODELS_DIR,
        "model_type": "hist_gradient_boosting",
        "max_train_rows": "2000000",
        "transform_chunk_series": "500",
    },
) as dag:
    extract = PythonOperator(task_id="extract", python_callable=lambda **ctx: _run_m5("extract", **ctx))
    validate_bundle = PythonOperator(task_id="validate_bundle", python_callable=lambda **ctx: _run_m5("validate-bundle", **ctx))
    transform = PythonOperator(task_id="transform", python_callable=lambda **ctx: _run_m5("transform", **ctx))
    load = PythonOperator(task_id="load", python_callable=lambda **ctx: _run_m5("load", **ctx))
    validate_contract = PythonOperator(task_id="validate_contract", python_callable=lambda **ctx: _run_m5("validate-contract", **ctx))
    train = PythonOperator(task_id="train", python_callable=lambda **ctx: _run_m5("train", **ctx))
    smoke_test = PythonOperator(task_id="smoke_test", python_callable=lambda **ctx: _run_m5("smoke-test", **ctx))
    promote_model = PythonOperator(task_id="promote_model", python_callable=lambda **ctx: _run_m5("promote-model", **ctx))

    extract >> validate_bundle >> transform >> load >> validate_contract >> train >> smoke_test >> promote_model
