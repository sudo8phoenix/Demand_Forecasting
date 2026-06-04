from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator


LAUNCHER_CONTAINER = os.environ.get("M5_LAUNCHER_CONTAINER", "launcher-app")
M5_SCRIPT = os.environ.get("M5_SCRIPT", "/app/m5_etl.py")
DEFAULT_WORK_DIR = os.environ.get("M5_WORK_DIR", "/app/m5_runs")
DEFAULT_MODELS_DIR = os.environ.get("M5_MODELS_DIR") or os.environ.get("MODELS_DIR") or "/app/models"

default_args = {
    "owner": "airflow",
    "retries": 0,
    "retry_delay": timedelta(minutes=1),
}


def _conf(ctx, key: str, default: str = "") -> str:
    value = (ctx["dag_run"].conf or {}).get(key, default)
    return str(value) if value is not None else default


def rollback(**ctx) -> None:
    run_id = _conf(ctx, "run_id", ctx["dag_run"].run_id.replace(":", "_").replace("+", "_"))
    version = _conf(ctx, "version", "")
    args = [
        "docker",
        "exec",
        LAUNCHER_CONTAINER,
        "python3",
        "-u",
        M5_SCRIPT,
        "rollback",
        "--work-dir",
        _conf(ctx, "work_dir", DEFAULT_WORK_DIR),
        "--models-dir",
        _conf(ctx, "models_dir", DEFAULT_MODELS_DIR),
        "--run-id",
        run_id,
    ]
    if version:
        args.extend(["--version", version])
    print(f"[m5_airflow] running rollback container={LAUNCHER_CONTAINER} run_id={run_id} version={version or '(previous active)'}")
    try:
        subprocess.run(args, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "docker CLI is not available inside the Airflow task environment. "
            "Install Docker CLI and mount the Docker socket for Airflow, or run this DAG where docker exec can reach the launcher container."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"M5 rollback failed with exit code {exc.returncode}; see task log above for structured m5_error details.") from exc


with DAG(
    dag_id="m5_rollback",
    default_args=default_args,
    description="Restore previous or requested active M5 model version",
    schedule_interval=None,
    start_date=datetime(2026, 5, 11),
    catchup=False,
    tags=["launcher", "m5", "rollback"],
) as dag:
    rollback_model = PythonOperator(task_id="rollback_model", python_callable=rollback)
