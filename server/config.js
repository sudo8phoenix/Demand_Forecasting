const path = require("path");

const ROOT_DIR = path.resolve(__dirname, "..");

function intFromEnv(name, fallback) {
  const raw = process.env[name];
  const parsed = parseInt(raw || String(fallback), 10);
  return Number.isFinite(parsed) ? parsed : fallback;
}

module.exports = {
  ROOT_DIR,
  PORT: intFromEnv("LAUNCHER_PORT", 5557),
  JOB_TRAIN_TIMEOUT_MS: intFromEnv("JOB_TRAIN_TIMEOUT_MS", 3_600_000),
  JOB_RUN_TIMEOUT_MS: intFromEnv("JOB_RUN_TIMEOUT_MS", 1_800_000),
  DB_PATH: process.env.DB_PATH ? path.resolve(process.env.DB_PATH) : path.join(ROOT_DIR, "jobs.db"),
  MINIO_ENDPOINT: process.env.MINIO_ENDPOINT || "localhost",
  MINIO_PORT: intFromEnv("MINIO_PORT", 9000),
  MINIO_ACCESS_KEY: process.env.MINIO_ACCESS_KEY || "",
  MINIO_SECRET_KEY: process.env.MINIO_SECRET_KEY || "",
  AIRFLOW_URL: process.env.AIRFLOW_URL || "http://localhost:8080",
  AIRFLOW_USERNAME: process.env.AIRFLOW_USERNAME || "admin",
  AIRFLOW_PASSWORD: process.env.AIRFLOW_PASSWORD || "admin",
  DATA_DIR: process.env.DATA_DIR || process.env.CONTAINER_DAGS_PATH || "/app/dags",
  DAGS_PATH: process.env.HOST_DAGS_PATH
    ? path.resolve(ROOT_DIR, process.env.HOST_DAGS_PATH.trim())
    : path.join(ROOT_DIR, "airflow-launcher", "dags"),
  MODELS_ROOT: process.env.MODELS_ROOT?.trim() || process.env.MODELS_DIR?.trim() || "",
  MODELS_ROOT_FALLBACK: path.join(ROOT_DIR, "models"),
  MODELS_ROOT_DEFAULT: "/app/models",
  LOGS_DIR: process.env.LOGS_DIR?.trim() || path.join(ROOT_DIR, "logs"),
  DATASETS_ROOT: process.env.DATASETS_ROOT?.trim() || path.join(ROOT_DIR, "datasets"),
  PUBLIC_DIR: path.join(ROOT_DIR, "public"),
  ALLOWED_MODEL_EXTS: [".pkl", ".joblib", ".py", ".json", ".txt", ".md", ".yaml", ".yml", ".pt", ".pth", ".bin", ".csv"],
  ALLOWED_DATASET_EXTS: [".csv", ".json", ".parquet", ".txt", ".tsv"],
};
