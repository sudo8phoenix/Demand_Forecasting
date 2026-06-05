const express    = require("express");
const { spawn, exec, spawnSync } = require("child_process");
const path       = require("path");
const fs         = require("fs");
const multer     = require("multer");
require("dotenv").config();
const archiver = require("archiver");
const recordedJobs = new Set();

const DAGS_PATH_RAW = process.env.HOST_DAGS_PATH
  ? process.env.HOST_DAGS_PATH.trim()
  : path.join(__dirname, "airflow-launcher", "dags");
const DAGS_PATH = path.resolve(__dirname, DAGS_PATH_RAW);
const DAG_TEMPLATE = path.join(DAGS_PATH, "dag_template.py.txt");
const DAG_CONFIG   = path.join(DAGS_PATH, "dag_config.json");

function readDagConfig() {
  try { return JSON.parse(fs.readFileSync(DAG_CONFIG, "utf8")); } catch (_) { return {}; }
}
function writeDagConfig(cfg) {
  fs.writeFileSync(DAG_CONFIG, JSON.stringify(cfg, null, 2));
}

function safeDagSegment(str) {
  return str.toLowerCase().replace(/[^a-z0-9]+/g, "").replace(/^_+|_+$/g, "").slice(0, 40);
}

function cronFieldMatches(value, field) {
  const f = String(field).trim();
  if (f === "*") return true;
  if (f.includes(",")) return f.split(",").some(part => cronFieldMatches(value, part.trim()));
  if (f.includes("-")) {
    const [a, b] = f.split("-").map(n => parseInt(n, 10));
    return value >= a && value <= b;
  }
  if (f.startsWith("*/")) {
    const step = parseInt(f.slice(2), 10);
    return step > 0 && value % step === 0;
  }
  return value === parseInt(f, 10);
}

function nextCronUtcDate(cronExpr) {
  const parts = cronExpr.trim().split(/\s+/);
  if (parts.length !== 5) throw new Error(`Invalid cron: "${cronExpr}"`);
  const [minF, hourF, domF, monF, dowF] = parts;
  const start = new Date();
  start.setUTCSeconds(0, 0);
  start.setUTCMinutes(start.getUTCMinutes() + 1);
  for (let i = 0; i < 366 * 24 * 60; i++) {
    const d = new Date(start.getTime() + i * 60000);
    if (
      cronFieldMatches(d.getUTCMinutes(), minF) &&
      cronFieldMatches(d.getUTCHours(), hourF) &&
      cronFieldMatches(d.getUTCDate(), domF) &&
      cronFieldMatches(d.getUTCMonth() + 1, monF) &&
      cronFieldMatches(d.getUTCDay(), dowF)
    ) return d;
  }
  throw new Error(`Could not find next run for cron: ${cronExpr}`);
}

function istToUtcCron(hour12, minute, ampm, days) {
  let istHour = parseInt(hour12, 10);
  if (ampm === "pm" && istHour !== 12) istHour += 12;
  if (ampm === "am" && istHour === 12) istHour = 0;
  let utcMinute = (parseInt(minute, 10) || 0) - 30;
  let utcHour   = istHour - 5;
  if (utcMinute < 0) { utcMinute += 60; utcHour -= 1; }
  if (utcHour < 0) utcHour += 24;
  return `${utcMinute} ${utcHour} * * ${days}`;
}

function istWallTimeToUtcDate(year, month, day, istHour, istMinute) {
  const istAsUtcMs = Date.UTC(year, month - 1, day, istHour, istMinute, 0);
  return new Date(istAsUtcMs - (5 * 60 + 30) * 60 * 1000);
}

function istCalendarParts(d = new Date()) {
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Kolkata",
    year: "numeric", month: "2-digit", day: "2-digit",
  }).formatToParts(d);
  const get = (t) => parseInt(parts.find((p) => p.type === t).value, 10);
  return { year: get("year"), month: get("month"), day: get("day") };
}

function dagStartDateUtc() {
  return new Date(Date.now() - 24 * 60 * 60 * 1000);
}

function cronMatchesInstant(d, cronExpr) {
  const [minF, hourF, domF, monF, dowF] = cronExpr.trim().split(/\s+/);
  return (
    cronFieldMatches(d.getUTCMinutes(), minF) &&
    cronFieldMatches(d.getUTCHours(), hourF) &&
    cronFieldMatches(d.getUTCDate(), domF) &&
    cronFieldMatches(d.getUTCMonth() + 1, monF) &&
    cronFieldMatches(d.getUTCDay(), dowF)
  );
}

function firstRunUtcFromIst(hour12, minute, ampm, days) {
  const cron = istToUtcCron(hour12, minute, ampm, days);
  let istHour = parseInt(hour12, 10);
  if (ampm === "pm" && istHour !== 12) istHour += 12;
  if (ampm === "am" && istHour === 12) istHour = 0;
  const istMin = parseInt(minute, 10) || 0;
  const now = new Date();
  const { year, month, day } = istCalendarParts(now);
  const todayRun = istWallTimeToUtcDate(year, month, day, istHour, istMin);
  if (todayRun.getTime() > Date.now() + 15_000 && cronMatchesInstant(todayRun, cron)) {
    return todayRun;
  }
  return nextCronUtcDate(cron);
}

function cronUtcToPendulum(d) {
  return `pendulum.datetime(${d.getUTCFullYear()}, ${d.getUTCMonth() + 1}, ${d.getUTCDate()}, ${d.getUTCHours()}, ${d.getUTCMinutes()}, tz="UTC")`;
}

function writeFileAtomic(filePath, content) {
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmpPath, content, { encoding: "utf8" });
  try { const fd = fs.openSync(tmpPath, "r+"); fs.fsyncSync(fd); fs.closeSync(fd); } catch (_) {}
  if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  fs.renameSync(tmpPath, filePath);
  const now = new Date();
  try { fs.utimesSync(filePath, now, now); } catch (_) {}
}

function writeDagFile({ dagId, modelName, datasetName, datasetPath, cron, createdAt }) {
  if (!fs.existsSync(DAG_TEMPLATE)) {
    throw new Error(`dag_template.py.txt not found at: ${DAG_TEMPLATE}`);
  }
  let tmpl = fs.readFileSync(DAG_TEMPLATE, "utf8");
  const replacements = {
    "<<<DAG_ID>>>":       dagId,
    "<<<MODEL_NAME>>>":   modelName,
    "<<<DATASET_NAME>>>": datasetName,
    "<<<DATASET_PATH>>>": (datasetPath || "").replace(/\\/g, "/"),
    "<<<CRON>>>":         cron,
    "<<<START_DATE>>>":   cronUtcToPendulum(dagStartDateUtc()),
    "<<<CREATED_AT>>>":   createdAt || new Date().toISOString(),
  };
  for (const [key, val] of Object.entries(replacements)) {
    tmpl = tmpl.split(key).join(val);
  }
  const filePath = path.join(DAGS_PATH, `dag_${dagId}.py`);
  writeFileAtomic(filePath, tmpl);
  console.log(`[dag] wrote DAG file: ${filePath}`);
  return filePath;
}

function triggerAirflowDagRescan(dagId) {
  if (process.env.AIRFLOW_TRIGGER_RESCAN === "0") return Promise.resolve();
  const container = process.env.AIRFLOW_SCHEDULER_CONTAINER || "airflow-launcher-airflow-scheduler-1";
  return execPromise(`docker exec ${container} airflow dags reserialize`, 120000)
    .then(() => { console.log(`[airflow] reserialize completed${dagId ? ` (${dagId})` : ""}`); })
    .catch((e) => {
      const detail = (e.stderr || e.stdout || e.message || "").trim();
      console.warn(`[airflow] reserialize failed${dagId ? ` (${dagId})` : ""}: ${detail}`);
      return false;
    });
}

function dagFilePaths(dagId) {
  return [
    path.join(DAGS_PATH, `dag_${dagId}.py`),
    path.join(DAGS_PATH, `${dagId}.py`),
  ];
}

function deleteDagFiles(dagId) {
  let deleted = false;
  for (const fp of dagFilePaths(dagId)) {
    if (fs.existsSync(fp)) {
      fs.unlinkSync(fp);
      deleted = true;
      console.log(`[dag] deleted file: ${fp}`);
    }
  }
  return deleted;
}

function removeDagConfigEntry(dagId) {
  const cfg = readDagConfig(); 
  if (!cfg[dagId]) return false;
  delete cfg[dagId];
  writeDagConfig(cfg);
  return true;
}

function isSystemDagId(dagId) {
  return dagId === "eia_ingest" || dagId === "launcher_pipeline" || dagId === "m5_pipeline_train" || dagId === "m5_inference" || dagId === "m5_rollback";
}

function execPromise(cmd, timeout = 120000) {
  return new Promise((resolve, reject) => {
    exec(cmd, { timeout }, (err, stdout, stderr) => {
      if (err) reject(Object.assign(new Error(err.message), { stdout, stderr }));
      else resolve({ stdout, stderr });
    });
  });
}

async function deleteDagFromAirflow(dagId) {
  try {
    await airflowFetch(`/dags/${encodeURIComponent(dagId)}`, { method: "DELETE" });
    console.log(`[airflow] REST deleted DAG: ${dagId}`);
    return true;
  } catch (e) {
    console.warn(`[airflow] REST DELETE ${dagId}: ${e.message}`);
  }
  if (process.env.AIRFLOW_TRIGGER_RESCAN === "0") return false;
  const container = process.env.AIRFLOW_SCHEDULER_CONTAINER || "airflow-launcher-airflow-scheduler-1";
  try {
    await execPromise(`docker exec ${container} airflow dags delete ${dagId} --yes`, 25_000);
    console.log(`[airflow] CLI deleted DAG: ${dagId}`);
    return true;
  } catch (e) {
    const detail = (e.stderr || e.stdout || e.message || "").trim();
    console.warn(`[airflow] CLI delete ${dagId}: ${detail}`);
    return false;
  }
}

async function airflowFetch(urlPath, options = {}) {
  const auth = Buffer.from(`${AIRFLOW_USER}:${AIRFLOW_PASS}`).toString("base64");
  const url  = `${AIRFLOW_URL}/api/v1${urlPath}`;
  const res  = await fetch(url, {
    ...options,
    headers: {
      "Content-Type":  "application/json",
      "Authorization": `Basic ${auth}`,
      ...(options.headers || {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Airflow ${options.method || "GET"} ${urlPath} → ${res.status}: ${text}`);
  }
  if (res.status === 204) return {};
  return res.json();
}

const M5_TRAIN_DAG_ID = "m5_pipeline_train";
const M5_INFERENCE_DAG_ID = "m5_inference";
const M5_ROLLBACK_DAG_ID = "m5_rollback";
const M5_REQUIRED_FILES = new Set(["calendar.csv", "sell_prices.csv", "sales_train_validation.csv"]);

function validateM5BundlePath(bundlePath) {
  if (!bundlePath) throw new Error("bundlePath required");
  const resolved = path.resolve(bundlePath);
  if (!fs.existsSync(resolved)) throw new Error(`M5 bundle path does not exist: ${resolved}`);
  if (!fs.statSync(resolved).isDirectory()) throw new Error(`M5 bundle path must be a directory: ${resolved}`);
  const files = fs.readdirSync(resolved, { withFileTypes: true }).filter(e => e.isFile()).map(e => e.name);
  
  const hasCalendar = files.some(f => f.includes("calendar"));
  const hasSellPrices = files.some(f => f.includes("sell_prices"));
  const hasSalesTrain = files.some(f => f.includes("sales_train"));
  
  const missing = [];
  if (!hasCalendar) missing.push("calendar");
  if (!hasSellPrices) missing.push("sell_prices");
  if (!hasSalesTrain) missing.push("sales_train");

  if (missing.length) {
    throw new Error(`Invalid M5 V1 bundle; expected files containing: calendar, sell_prices, sales_train (missing: ${missing.join(", ")})`);
  }
  return { path: resolved, files };
}

function datasetLooksLikeM5Bundle(datasetPath) {
  if (!datasetPath || !fs.existsSync(datasetPath)) return false;
  try {
    if (!fs.statSync(datasetPath).isDirectory()) return false;
    validateM5BundlePath(datasetPath);
    return true;
  } catch (_) {
    return false;
  }
}

async function triggerAirflowDag(dagId, conf = {}) {
  const dag = await airflowFetch(`/dags/${encodeURIComponent(dagId)}`);
  if (dag.is_paused) {
    await airflowFetch(`/dags/${encodeURIComponent(dagId)}`, { method: "PATCH", body: JSON.stringify({ is_paused: false }) });
  }
  return airflowFetch(`/dags/${encodeURIComponent(dagId)}/dagRuns`, {
    method: "POST",
    body: JSON.stringify({ conf }),
  });
}

function m5StatePath(modelsDir = "") {
  const root = modelsDir ? path.resolve(modelsDir) : (MODELS_ROOT_ENV || MODELS_ROOT_FALLBACK);
  return path.join(root, "m5_active", "state.json");
}

// ── SQLite via sql.js ───────────────────────────────────────────────────────────
const initSqlJs = require("sql.js");
const DB_PATH = process.env.DB_PATH
  ? path.resolve(process.env.DB_PATH)
  : path.join(__dirname, 'jobs.db');
let db;

// ── Config from environment ─────────────────────────────────────────────────────
const PORT           = parseInt(process.env.LAUNCHER_PORT     || "5557");
const MINIO_ENDPOINT = process.env.MINIO_ENDPOINT             || "localhost";
const MINIO_PORT     = parseInt(process.env.MINIO_PORT        || "9000");
const JOB_TRAIN_TIMEOUT = parseInt(process.env.JOB_TRAIN_TIMEOUT_MS || "3600000");
const JOB_RUN_TIMEOUT   = parseInt(process.env.JOB_RUN_TIMEOUT_MS   || "1800000");
const MINIO_ACCESS   = process.env.MINIO_ACCESS_KEY           || "";
const MINIO_SECRET   = process.env.MINIO_SECRET_KEY           || "";
const AIRFLOW_URL    = process.env.AIRFLOW_URL                || "http://localhost:8080";
const AIRFLOW_USER   = process.env.AIRFLOW_USERNAME           || "admin";
const AIRFLOW_PASS   = process.env.AIRFLOW_PASSWORD           || "admin";

// ── Metric parsing ──────────────────────────────────────────────────────────────
// All wrappers now emit:
//   [WAPE]  <0-1 fraction>          e.g. 0.087600
//   [SMAPE] <0-200 percentage>      e.g. 14.7300
//   [RMSE]  <value in units>        e.g. 1843.2100
// No derived accuracy field — WAPE and SMAPE are stored and displayed directly.
function parseMetrics(logText) {
  const grab = (tag) => {
    const m = logText.match(new RegExp(`\\[${tag}\\]\\s+([-+]?\\d*\\.?\\d+(?:e[-+]?\\d+)?)`, "i"));
    return m ? parseFloat(m[1]) : null;
  };
  const grabKeyValue = (key) => {
    const m = logText.match(new RegExp(`\\b${key}\\b\\s*[:=]\\s*([-+]?\\d*\\.?\\d+(?:e[-+]?\\d+)?)`, "i"));
    return m ? parseFloat(m[1]) : null;
  };
  const grabTableMetric = (metric) => {
    const lines = String(logText || "").split(/\r?\n/);
    for (let i = 0; i < lines.length - 1; i++) {
      const headers = lines[i].trim().split(/\s+/);
      const values = lines[i + 1].trim().split(/\s+/);
      const idx = headers.findIndex(h => h.toLowerCase() === metric.toLowerCase());
      if (idx === -1 || idx >= values.length) continue;
      const parsed = parseFloat(values[idx]);
      if (Number.isFinite(parsed)) return parsed;
    }
    return null;
  };
  const smape = grab("SMAPE") ?? grabKeyValue("smape") ?? grabTableMetric("smape");
  const wape  = grab("WAPE")  ?? grabKeyValue("wape")  ?? grabTableMetric("wape");
  const rmse  = grab("RMSE")  ?? grabKeyValue("rmse")  ?? grabTableMetric("rmse");
  // Return raw metrics only — no derived accuracy, no fallback conversions.
  return { smape, wape, rmse };
}

function argValueFromArray(argsArray = [], names = []) {
  for (let i = 0; i < argsArray.length; i++) {
    if (names.includes(argsArray[i])) return argsArray[i + 1] ?? "";
  }
  return "";
}

function resolveModelArtifactPath(targetPath, baseDir = "") {
  if (!targetPath) return "";
  if (path.isAbsolute(targetPath)) return targetPath;
  return baseDir ? path.join(baseDir, targetPath) : targetPath;
}

function readResolvedEstimatorName(dirPath) {
  if (!dirPath || !fs.existsSync(dirPath)) return "";
  const configPath = path.join(dirPath, "config.json");
  if (fs.existsSync(configPath)) {
    try {
      const cfg = JSON.parse(fs.readFileSync(configPath, "utf8"));
      if (cfg?.model_name) return String(cfg.model_name);
    } catch (_) {}
  }
  const metricsPath = path.join(dirPath, "metrics.csv");
  if (fs.existsSync(metricsPath)) {
    try {
      const [headerRow = "", firstRow = ""] = fs.readFileSync(metricsPath, "utf8").trim().split(/\r?\n/);
      if (headerRow && firstRow) {
        const headers = headerRow.split(",").map((part) => part.trim().toLowerCase());
        const values = firstRow.split(",");
        const modelIdx = headers.findIndex((header) => header === "model" || header === "model_name");
        if (modelIdx !== -1 && values[modelIdx]) return String(values[modelIdx]).trim();
      }
    } catch (_) {}
  }
  return "";
}

function resolveActualModelName(type, argsArray, meta, jobCwd = "") {
  const modelPathArg = argValueFromArray(argsArray, ["--model_path", "--model-path"]);
  const resolvedModelPath = resolveModelArtifactPath(modelPathArg, jobCwd);
  if (resolvedModelPath && fs.existsSync(resolvedModelPath) && fs.statSync(resolvedModelPath).isDirectory()) {
    const resolved = readResolvedEstimatorName(resolvedModelPath);
    if (resolved) return resolved;
  }

  if (type === "train") {
    const outputDir = argValueFromArray(argsArray, ["--output-dir", "--output_dir"]);
    const resolved = readResolvedEstimatorName(resolveModelArtifactPath(outputDir, jobCwd));
    if (resolved) return resolved;
    const explicitEstimator = argValueFromArray(argsArray, ["--model"]);
    if (explicitEstimator && !explicitEstimator.includes("/") && !explicitEstimator.includes("\\")) {
      return explicitEstimator;
    }
  }

  return meta.modelName;
}

function resolveActualModelNameFromLog(type, logText, fallbackName, jobCwd = "") {
  if (type !== "train" || !logText) return fallbackName;
  const bundleMatch = logText.match(/Model bundle:\s+(.+)/);
  if (bundleMatch?.[1]) {
    const bundlePath = resolveModelArtifactPath(bundleMatch[1].trim(), jobCwd);
    const resolved = readResolvedEstimatorName(path.dirname(bundlePath));
    if (resolved) return resolved;
  }
  const runningMatch = logText.match(/\[train_wrapper\] Running:.* --model ([a-z_]+)\b/);
  if (runningMatch?.[1]) return runningMatch[1];
  return fallbackName;
}

function looksLikeMetricValueName(value) {
  return /^[-+]?\d+(?:\.\d+)?$/.test(String(value || "").trim());
}

function modelNameFromPath(modelPath) {
  if (!modelPath) return "";
  const cfg = loadModelConfig(modelPath);
  if (cfg?.name && !looksLikeMetricValueName(cfg.name)) return cfg.name;
  const base = path.basename(modelPath, path.extname(modelPath));
  return looksLikeMetricValueName(base) ? "" : base;
}

function repairMetricModelName(modelName, jobId = null, fallbackPath = "") {
  if (!looksLikeMetricValueName(modelName)) return modelName;
  const job = jobId ? dbGet(`SELECT model_path FROM jobs WHERE id = ?`, [jobId]) : null;
  const modelPath = job?.model_path || fallbackPath;
  if (modelPath) {
    const row = dbGet(`SELECT name FROM models WHERE path = ?`, [modelPath]);
    if (row?.name && !looksLikeMetricValueName(row.name)) return row.name;
    const fromPath = modelNameFromPath(modelPath);
    if (fromPath) return fromPath;
  }
  return modelName;
}

function isAirflowBackedJob(job = null) {
  return !!job?.model_path && String(job.model_path).startsWith("airflow://");
}

function parseAirflowJobMeta(job = null) {
  if (!job?.extra_args) return null;
  try {
    const parsed = JSON.parse(job.extra_args);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch (_) {
    return null;
  }
}

function airflowJobStatus(state = "") {
  const normalized = String(state || "").toLowerCase();
  if (normalized === "success") return "done";
  if (normalized === "failed") return "failed";
  if (normalized === "queued" || normalized === "running") return "running";
  return normalized || "running";
}

function createAirflowBackedJob({ dagId, dagRunId, datasetName = "", description = "" }) {
  return dbInsert(
    `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, fail_reason, started_at)
     VALUES (?,?,?,?,?,'running',?,?)`,
    [
      "pipeline",
      dagId,
      `airflow://${dagId}`,
      datasetName,
      JSON.stringify({ dag_id: dagId, dag_run_id: dagRunId }),
      description,
      Date.now(),
    ]
  );
}

async function syncAirflowBackedJob(job) {
  if (!isAirflowBackedJob(job)) return enrichJob(job);
  const meta = parseAirflowJobMeta(job);
  if (!meta?.dag_id || !meta?.dag_run_id) return enrichJob(job);

  try {
    const run = await airflowFetch(
      `/dags/${encodeURIComponent(meta.dag_id)}/dagRuns/${encodeURIComponent(meta.dag_run_id)}`
    );
    const status = airflowJobStatus(run.state);
    const startedAt = run.start_date ? Date.parse(run.start_date) : job.started_at;
    const endedAt = run.end_date ? Date.parse(run.end_date) : null;
    const durationMs = endedAt && startedAt ? Math.max(0, endedAt - startedAt) : (status === "running" ? Date.now() - startedAt : job.duration_ms);
    const failReason = status === "failed"
      ? `Airflow DAG ${meta.dag_id} failed`
      : `Airflow DAG ${meta.dag_id} run ${meta.dag_run_id}`;

    dbRun(
      `UPDATE jobs SET status=?, started_at=?, ended_at=?, duration_ms=?, fail_reason=? WHERE id=?`,
      [status, startedAt, endedAt, durationMs, failReason, job.id]
    );
    
    if (status === "done") {
      console.log(`[airflow] job ${job.id} (${meta.dag_id}) completed — use POST /api/jobs/${job.id}/save-model to register the artifact.`);
    }
    
    return enrichJob({ ...job, status, started_at: startedAt, ended_at: endedAt, duration_ms: durationMs, fail_reason: failReason });
  } catch (e) {
    return enrichJob({ ...job, fail_reason: job.fail_reason || `Airflow sync pending: ${e.message}` });
  }
}

function recordAccuracy(modelName, datasetName, smape, wape, rmse, jobId, trainJobId = null) {
  modelName = repairMetricModelName(modelName, jobId);
  dbInsert(
    `INSERT INTO accuracy (model_name, dataset_name, smape, wape, rmse, job_id, train_job_id, recorded_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    [modelName, datasetName, smape ?? null, wape ?? null, rmse ?? null, jobId, trainJobId, Date.now()]
  );
  console.log(`[accuracy] model="${modelName}" dataset="${datasetName}" wape=${wape != null ? (wape * 100).toFixed(2) + '%' : 'null'} smape=${smape != null ? smape.toFixed(4) : 'null'} rmse=${rmse != null ? rmse.toFixed(4) : 'null'}`);
}

// ── MinIO ───────────────────────────────────────────────────────────────────────
const Minio = require("minio");
let minioClient = new Minio.Client({
  endPoint:  MINIO_ENDPOINT,
  port:      MINIO_PORT,
  useSSL:    false,
  accessKey: MINIO_ACCESS,
  secretKey: MINIO_SECRET,
});
const BUCKETS = { models: "models", datasets: "datasets", logs: "logs", outputs: "outputs" };
const MODELS_ROOT_DEFAULT = "/app/models";
const MODELS_ROOT_FALLBACK = path.join(__dirname, "models");
const MODELS_ROOT_ENV =
  process.env.MODELS_ROOT?.trim() ||
  process.env.MODELS_DIR?.trim() ||
  "";
const GENERIC_TABULAR_WRAPPER_DIR = __dirname;
const MODEL_REQUIREMENTS_SCRIPT = path.join(__dirname, "_model_requirements.py");
const ALLOWED_MODEL_EXTS = new Set([
  ".pkl", ".joblib", ".py", ".json", ".txt", ".md", ".yaml", ".yml", ".pt", ".pth", ".bin", ".csv"
]);

function safeUploadName(name) {
  return String(name || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "") || "model";
}

function safeRelativePath(input) {
  const rel = String(input || "").replace(/\\/g, "/").replace(/^\/+/, "");
  if (!rel || rel.includes("..")) return null;
  return rel;
}

const DATA_DIR = process.env.DATA_DIR || process.env.CONTAINER_DAGS_PATH || "/app/dags";

function normalizeDatasetPathForJob(inputPath) {
  const raw = String(inputPath || "").trim();
  if (!raw) return "";

  const normalized = raw.replace(/\\/g, "/");
  const filename = path.basename(normalized);
  const dataDirCandidate = filename ? path.join(DATA_DIR, filename) : "";
  const dagsCandidate = filename ? path.join(DAGS_PATH, filename) : "";

  if (path.isAbsolute(normalized) && fs.existsSync(normalized)) return normalized;
  if (normalized.startsWith(`${DATA_DIR.replace(/\\/g, "/")}/`)) return normalized;
  if (normalized.startsWith("/opt/airflow/dags/")) return path.join(DATA_DIR, filename);
  if (normalized.startsWith("/app/dags/")) return normalized;
  if (normalized.startsWith("app/dags/")) return path.join(DATA_DIR, filename);
  if (normalized.startsWith("airflow-launcher/dags/")) return path.join(DATA_DIR, filename);

  if (dataDirCandidate && fs.existsSync(dataDirCandidate)) return dataDirCandidate;
  if (dagsCandidate && fs.existsSync(dagsCandidate)) return dagsCandidate;

  return normalized;
}

function csvHeaderColumns(filePath) {
  try {
    if (path.extname(filePath).toLowerCase() === ".parquet") {
      const result = spawnSync("python3", ["-c", [
        "import json, sys",
        "import pyarrow.parquet as pq",
        "print(json.dumps(pq.read_schema(sys.argv[1]).names))",
      ].join("; "), filePath], { encoding: "utf8", maxBuffer: 1024 * 1024 });
      if (result.status === 0 && result.stdout) return JSON.parse(result.stdout);
      return [];
    }
    const fd = fs.openSync(filePath, "r");
    const buffer = Buffer.alloc(8192);
    const bytes = fs.readSync(fd, buffer, 0, buffer.length, 0);
    fs.closeSync(fd);
    const firstLine = buffer.toString("utf8", 0, bytes).split(/\r?\n/, 1)[0] || "";
    return firstLine.split(",").map((col) => col.trim().replace(/^"|"$/g, '')).filter(Boolean);
  } catch (_) {
    return [];
  }
}

function hasArg(args, names) {
  return args.some((arg) => names.includes(arg) || names.some((name) => arg.startsWith(`${name}=`)));
}

function splitArgs(value) {
  return String(value || "").trim().split(/\s+/).filter(Boolean);
}

function stripArgWithValue(args, names) {
  const cleaned = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    const inlineName = names.find((name) => arg.startsWith(`${name}=`));
    if (names.includes(arg)) {
      i += 1;
      continue;
    }
    if (inlineName) continue;
    cleaned.push(arg);
  }
  return cleaned;
}

function argValue(args, names) {
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    for (const name of names) {
      if (arg === name) return args[i + 1] || "";
      if (arg.startsWith(`${name}=`)) return arg.slice(name.length + 1);
    }
  }
  return "";
}

function modelRootCandidates({ includeMissing = false } = {}) {
  const candidates = [];
  if (MODELS_ROOT_ENV) candidates.push(MODELS_ROOT_ENV);
  candidates.push(MODELS_ROOT_FALLBACK);
  candidates.push(MODELS_ROOT_DEFAULT);
  const unique = [...new Set(candidates.filter(Boolean))];
  return includeMissing ? unique : unique.filter(candidate => fs.existsSync(candidate));
}

function normalizeModelName(name) {
  return String(name || "").trim().toLowerCase();
}

function normalizeResolvedPath(inputPath) {
  const raw = String(inputPath || "").trim();
  if (!raw) return "";
  try { return path.resolve(raw); } catch (_) { return raw; }
}

function pathWithinAnyModelRoot(candidatePath) {
  const resolved = normalizeResolvedPath(candidatePath);
  if (!resolved) return false;
  return modelRootCandidates({ includeMissing: true }).some(root => assertWithinRoot(root, resolved));
}

function upsertDeletedModelMarker(name, modelPath) {
  const normalizedName = normalizeModelName(name);
  const normalizedPath = normalizeResolvedPath(modelPath);
  if (!normalizedName && !normalizedPath) return;
  dbRun(`DELETE FROM deleted_models WHERE name = ? OR path = ?`, [normalizedName, normalizedPath]);
  dbRun(`INSERT INTO deleted_models (name, path, created_at) VALUES (?, ?, ?)`, [
    normalizedName,
    normalizedPath,
    Date.now(),
  ]);
}

function clearDeletedModelMarker(name, modelPath) {
  const normalizedName = normalizeModelName(name);
  const normalizedPath = normalizeResolvedPath(modelPath);
  dbRun(`DELETE FROM deleted_models WHERE name = ? OR path = ?`, [normalizedName, normalizedPath]);
}

function deletedModelLookup() {
  const rows = dbAll(`SELECT name, path FROM deleted_models`);
  return {
    names: new Set(rows.map(row => normalizeModelName(row.name)).filter(Boolean)),
    paths: new Set(rows.map(row => normalizeResolvedPath(row.path)).filter(Boolean)),
  };
}

function isDeletedModelCandidate(candidate, deletedLookup = deletedModelLookup()) {
  return deletedLookup.names.has(normalizeModelName(candidate?.name))
    || deletedLookup.paths.has(normalizeResolvedPath(candidate?.path));
}

function deleteModelFilesIfManaged(modelPath) {
  const resolved = normalizeResolvedPath(modelPath);
  if (!resolved || !fs.existsSync(resolved) || !pathWithinAnyModelRoot(resolved)) return false;
  fs.rmSync(resolved, { recursive: true, force: true });
  return true;
}

function deleteManagedPklCopy(modelPath) {
  const resolved = normalizeResolvedPath(modelPath);
  if (!resolved) return false;
  const ext = path.extname(resolved).toLowerCase();
  if (![".pkl", ".joblib"].includes(ext)) return false;
  const managedDirName = safeUploadName(path.basename(resolved, ext));
  let deleted = false;
  for (const root of modelRootCandidates({ includeMissing: true })) {
    const candidateDir = path.join(root, managedDirName);
    const candidateFile = path.join(candidateDir, path.basename(resolved));
    if (!fs.existsSync(candidateDir) || !fs.statSync(candidateDir).isDirectory()) continue;
    if (!fs.existsSync(candidateFile)) continue;
    fs.rmSync(candidateDir, { recursive: true, force: true });
    deleted = true;
  }
  return deleted;
}

function inferTrainArgsFromCsv(datasetPath, args) {
  if (!datasetPath || path.extname(datasetPath).toLowerCase() !== ".csv") return [];

  const columns = csvHeaderColumns(datasetPath);
  if (!columns.length) return [];

  const dateNames = new Set(["timestamp", "date", "datetime", "time", "ds", "date_time", "period"]);
  const targetNames = new Set(["target", "value", "demand", "sales", "quantity", "y",
    "consumption", "load", "volume", "count", "revenue", "orders", "units", "amount"]);

  const inferred = [];
  if (!hasArg(args, ["--target_col", "--target-col"])) {
    const target = columns.find((col) => targetNames.has(col.toLowerCase()))
      || columns.find((col) => !dateNames.has(col.toLowerCase()));
    if (target) inferred.push("--target_col", target);
  }
  if (!hasArg(args, ["--date_col", "--date-col"])) {
    const dateCol = columns.find((col) => dateNames.has(col.toLowerCase()));
    if (dateCol) inferred.push("--date_col", dateCol);
  }
  return inferred;
}

function assertWithinRoot(rootPath, candidatePath) {
  const root = path.resolve(rootPath);
  const candidate = path.resolve(candidatePath);
  return candidate === root || candidate.startsWith(root + path.sep);
}

function resolveWritableModelsRoot() {
  const candidates = modelRootCandidates({ includeMissing: true });
  for (const candidate of candidates) {
    try {
      fs.mkdirSync(candidate, { recursive: true });
      fs.accessSync(candidate, fs.constants.W_OK);
      return candidate;
    } catch (_) {}
  }
  throw new Error(`No writable models root. Tried: ${candidates.join(", ")}`);
}

function ensureManagedPklModel(sourcePath, modelName) {
  const root = resolveWritableModelsRoot();
  const managedDir = path.join(root, safeUploadName(modelName || path.basename(sourcePath, path.extname(sourcePath))));
  fs.mkdirSync(managedDir, { recursive: true });

  const copyIfFile = (src) => {
    if (!src || !fs.existsSync(src) || !fs.statSync(src).isFile()) return null;
    const dest = path.join(managedDir, path.basename(src));
    if (path.resolve(src) !== path.resolve(dest)) fs.copyFileSync(src, dest);
    return dest;
  };

  const managedPkl = copyIfFile(sourcePath);
  const sourceDir = path.dirname(sourcePath);
  for (const name of [
    `${path.basename(sourcePath, path.extname(sourcePath))}_features.csv`,
    "features.csv",
    "feature_columns.csv",
  ]) {
    copyIfFile(path.join(sourceDir, name));
  }
  for (const file of fs.readdirSync(sourceDir).filter(f => f.endsWith("features.csv"))) {
    copyIfFile(path.join(sourceDir, file));
  }

  return { managedDir, managedPkl: managedPkl || path.join(managedDir, path.basename(sourcePath)) };
}

const uploadStorage = multer.diskStorage({
  destination: (req, file, cb) => {
    const name = String(req.body?.name || "").trim();
    if (!name) return cb(new Error("name required"));
    let root;
    try { root = resolveWritableModelsRoot(); } catch (e) { return cb(e); }
    const modelDir = path.join(root, safeUploadName(name));
    const rel = safeRelativePath(file.originalname);
    if (!rel) return cb(new Error(`invalid path: ${file.originalname}`));
    const destDir = path.join(modelDir, path.dirname(rel));
    if (!assertWithinRoot(modelDir, destDir)) return cb(new Error(`invalid path: ${file.originalname}`));
    try { fs.mkdirSync(destDir, { recursive: true }); } catch (e) { return cb(e); }
    cb(null, destDir);
  },
  filename: (req, file, cb) => {
    const rel = safeRelativePath(file.originalname);
    if (!rel) return cb(new Error(`invalid path: ${file.originalname}`));
    cb(null, path.basename(rel));
  }
});

const uploadModelFiles = multer({
  storage: uploadStorage,
  limits: { files: 2000, fileSize: 1024 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const ext = path.extname(file.originalname || "").toLowerCase();
    if (!ALLOWED_MODEL_EXTS.has(ext)) return cb(new Error(`unsupported file type: ${file.originalname}`));
    cb(null, true);
  }
});

const DATASETS_ROOT = path.join(__dirname, "datasets");
const ALLOWED_DATASET_EXTS = new Set([".csv", ".json", ".parquet", ".txt", ".tsv"]);

const uploadDatasetStorage = multer.diskStorage({
  destination: (req, file, cb) => {
    const name = String(req.body?.name || "").trim();
    if (!name) return cb(new Error("name required"));
    const datasetDir = path.join(DATASETS_ROOT, safeUploadName(name));
    const rel = safeRelativePath(file.originalname);
    if (!rel) return cb(new Error(`invalid path: ${file.originalname}`));
    const destDir = path.join(datasetDir, path.dirname(rel));
    if (!assertWithinRoot(datasetDir, destDir)) return cb(new Error(`invalid path: ${file.originalname}`));
    try { fs.mkdirSync(destDir, { recursive: true }); } catch (e) { return cb(e); }
    cb(null, destDir);
  },
  filename: (req, file, cb) => {
    const rel = safeRelativePath(file.originalname);
    if (!rel) return cb(new Error(`invalid path: ${file.originalname}`));
    cb(null, path.basename(rel));
  }
});

const uploadDatasetFiles = multer({
  storage: uploadDatasetStorage,
  limits: { files: 10000, fileSize: 10 * 1024 * 1024 * 1024 },
  fileFilter: (req, file, cb) => {
    const ext = path.extname(file.originalname || "").toLowerCase();
    if (!ALLOWED_DATASET_EXTS.has(ext)) return cb(new Error(`unsupported dataset file type: ${file.originalname}`));
    cb(null, true);
  }
});

async function minioUpload(bucket, objectName, filePath) {
  await minioClient.fPutObject(bucket, objectName, filePath);
}
async function minioDownload(bucket, objectName, destPath) {
  await minioClient.fGetObject(bucket, objectName, destPath);
}
async function minioPutBuffer(bucket, objectName, buffer) {
  const buf = Buffer.isBuffer(buffer) ? buffer : Buffer.from(buffer, "utf8");
  await minioClient.putObject(bucket, objectName, buf, buf.length);
}
async function minioGetString(bucket, objectName) {
  return new Promise((resolve, reject) => {
    let data = "";
    minioClient.getObject(bucket, objectName, (err, stream) => {
      if (err) return reject(err);
      stream.on("data", chunk => data += chunk.toString());
      stream.on("end",  () => resolve(data));
      stream.on("error", reject);
    });
  });
}
async function minioExists(bucket, objectName) {
  try { await minioClient.statObject(bucket, objectName); return true; } catch (_) { return false; }
}

async function minioListObjects(bucket, prefix) {
  return new Promise((resolve, reject) => {
    const items = [];
    const stream = minioClient.listObjects(bucket, prefix, true);
    stream.on("data", obj => items.push(obj));
    stream.on("end",  () => resolve(items));
    stream.on("error", reject);
  });
}

// ── HTTP helpers ────────────────────────────────────────────────────────────────
const https = require("https");
const http  = require("http");

async function fetchDatasetFromUrl(datasetName, url, maxRedirects = 5) {
  if (maxRedirects <= 0) throw new Error(`Too many redirects for ${url}`);
  console.log(`[scheduler] fetching dataset "${datasetName}" from ${url}`);
  const folderName = datasetName.toLowerCase().replace(/\s+/g, "-");
  const ext        = url.includes(".csv") ? ".csv" : url.includes(".json") ? ".json" : ".csv";
  const tmpFile    = path.join(require("os").tmpdir(), `${folderName}_fresh${ext}`);
  await new Promise((resolve, reject) => {
    const proto = url.startsWith("https") ? https : http;
    const file  = fs.createWriteStream(tmpFile);
    proto.get(url, res => {
      if (res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
        file.close();
        return fetchDatasetFromUrl(datasetName, res.headers.location, maxRedirects - 1).then(resolve).catch(reject);
      }
      if (res.statusCode !== 200) return reject(new Error(`HTTP ${res.statusCode} from ${url}`));
      res.pipe(file);
      file.on("finish", () => file.close(resolve));
      file.on("error", reject);
    }).on("error", reject);
  });
  const objectName = `${folderName}/latest${ext}`;
  await minioUpload(BUCKETS.datasets, objectName, tmpFile);
  const localDir  = path.join(__dirname, "datasets", folderName);
  fs.mkdirSync(localDir, { recursive: true });
  const localFile = path.join(localDir, `latest${ext}`);
  fs.copyFileSync(tmpFile, localFile);
  fs.unlinkSync(tmpFile);
  return localFile;
}

// ── Scheduled pipeline ──────────────────────────────────────────────────────────
async function runScheduledPipeline(modelId, datasetId, extraArgs = "", trainExtraArgs = "", runExtraArgs = "") {
  console.log(`[scheduler] pipeline starting — model=${modelId} dataset=${datasetId}`);
  const model   = dbGet(`SELECT * FROM models   WHERE id = ?`, [modelId]);
  const dataset = dbGet(`SELECT * FROM datasets WHERE id = ?`, [datasetId]);
  if (!model)   throw new Error("model not found");
  if (!dataset) throw new Error("dataset not found");

  let freshDataPath = normalizeDatasetPathForJob(dataset.path || dataset.name);
  if (dataset.url) {
    try {
      freshDataPath = await fetchDatasetFromUrl(dataset.name, dataset.url);
      dbRun(`UPDATE datasets SET path = ? WHERE id = ?`, [freshDataPath, datasetId]);
    } catch (e) {
      console.error(`[scheduler] dataset fetch failed, using existing: ${e.message}`);
    }
  }

  const cfg = loadModelConfig(model.path);
  if (!cfg) throw new Error("could not load model config");
  const scriptDir = cfg._folder || model.path;
  const jobCwd = cfg._cwd || scriptDir;
  const runtimeModelPath = cfg._cwd || model.path;
  const trainScript = path.join(scriptDir, cfg.train_script);
  if (!fs.existsSync(trainScript)) throw new Error("train script not found");

  const effectiveTrainArgs = trainExtraArgs.trim() || extraArgs.trim();
  const trainArgs = ["--dataset", dataset.name];
  if (freshDataPath && freshDataPath !== dataset.name) trainArgs.push("--dataset_path", freshDataPath);
  if (cfg.model_param) trainArgs.push(cfg.model_param, cfg._runtimeModelValue || cfg._pklFile || model.path);
  trainArgs.push(...inferTrainArgsFromCsv(freshDataPath, trainArgs));
  if (effectiveTrainArgs) trainArgs.push(...effectiveTrainArgs.split(/\s+/));
  assertModelPreflight({ modelPath: model.path, datasetPath: freshDataPath, extraArgs: effectiveTrainArgs }, trainArgs);

  const trainJobId = await startJob("train", trainScript, trainArgs, jobCwd, {
    modelName: model.name, modelPath: runtimeModelPath, dataset: dataset.name, extraArgs,
  });
  await new Promise(resolve => {
    const check = setInterval(() => { if (!procs.has(trainJobId)) { clearInterval(check); resolve(); } }, 5000);
  });
  const trainJob = dbGet(`SELECT status FROM jobs WHERE id = ?`, [trainJobId]);
  if (trainJob?.status !== "done") throw new Error(`train job ${trainJobId} did not complete (${trainJob?.status})`);

  const runScript = path.join(scriptDir, cfg.run_script);
  if (!fs.existsSync(runScript)) throw new Error("run script not found");
  const testPath = normalizeDatasetPathForJob(dataset.test_path || freshDataPath);
  const effectiveRunArgs = runExtraArgs.trim() || extraArgs.trim();
  const runArgs = ["--dataset", dataset.name];
  if (testPath && testPath !== dataset.name) runArgs.push("--dataset_path", testPath);
  if (cfg.model_param) runArgs.push(cfg.model_param, cfg._runtimeModelValue || cfg._pklFile || model.path);
  if (effectiveRunArgs) runArgs.push(...effectiveRunArgs.split(/\s+/));
  assertModelPreflight({ modelPath: model.path, datasetPath: testPath, extraArgs: effectiveRunArgs }, runArgs);

  const runJobId = await startJob("run", runScript, runArgs, jobCwd, {
    modelName: model.name, modelPath: runtimeModelPath, dataset: dataset.name, extraArgs,
    fromPipeline: true,
  });
  await new Promise(resolve => {
    const check = setInterval(() => { if (!procs.has(runJobId)) { clearInterval(check); resolve(); } }, 5000);
  });

  let logText = "";
  const lp = logPath(runJobId);
  if (fs.existsSync(lp)) {
    logText = fs.readFileSync(lp, "utf8");
  } else {
    try { logText = await minioGetString(BUCKETS.logs, `job_${runJobId}.log`); }
    catch (e) { console.error(`[scheduler] could not read log:`, e.message); }
  }

  const { smape, wape, rmse } = parseMetrics(logText);
  if (smape !== null || wape !== null || rmse !== null) {
    const runJobRow = dbGet(`SELECT model_name FROM jobs WHERE id = ?`, [runJobId]);
    try { recordAccuracy(runJobRow?.model_name || model.name, dataset.name, smape, wape, rmse, runJobId, trainJobId); }
    catch (e) { console.error(`[scheduler] recordAccuracy failed:`, e.message); }
  }
}

// ── Naming helpers (single declaration) ────────────────────────────────────────
function safeDatasetDirName(dataset) {
  const raw = String(dataset || "dataset").trim();
  const safe = raw
    .replace(/[/\\]+/g, "")
    .replace(/[^a-zA-Z0-9-]+/g, "")
    .replace(/^-+|-+$/g, "")
    .slice(0, 120);
  return safe || "dataset";
}

function safeModelFolderName(name) {
  const raw = String(name || "model").trim().toLowerCase();
  const safe = raw
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 120);
  return safe || "model";
}

function finetunedBundlePathForDataset(primaryModelPath, datasetName) {
  if (!primaryModelPath || !datasetName) return "";
  const baseDir = fs.existsSync(primaryModelPath) && fs.statSync(primaryModelPath).isDirectory()
    ? primaryModelPath
    : path.dirname(primaryModelPath);
  return path.join(baseDir, "experiments", "finetuned", safeDatasetDirName(datasetName), "model_bundle.joblib");
}

function finetunedBundleLooksUsable(bundlePath) {
  if (!bundlePath || !fs.existsSync(bundlePath)) return false;
  const reportPath = path.join(path.dirname(bundlePath), "preprocessing_report.json");
  if (!fs.existsSync(reportPath)) return true;
  try {
    const report = JSON.parse(fs.readFileSync(reportPath, "utf8"));
    const features = Array.isArray(report.features) ? report.features : [];
    const globalFills = Array.isArray(report.global_filled_features) ? report.global_filled_features : [];
    if (!features.length) return true;
    return (globalFills.length / features.length) < 0.6;
  } catch (_) {
    return true;
  }
}

// ── MinIO model sync ────────────────────────────────────────────────────────────
async function syncModelFromMinio(modelName, localModelPath) {
  const folderName = safeModelFolderName(modelName);
  const objects = await minioListObjects(BUCKETS.models, `${folderName}/`);
  const baseObjects = objects.filter(obj => {
    const relative = obj.name.slice(`${folderName}/`.length);
    return !relative.includes("/");
  });
  let syncedCount = 0;
  let skippedExisting = 0;
  for (const obj of baseObjects) {
    const fileName = path.basename(obj.name);
    const destPath = path.join(localModelPath, fileName);
    if (fs.existsSync(destPath)) {
      skippedExisting += 1;
      continue;
    }
    await minioDownload(BUCKETS.models, obj.name, destPath);
    syncedCount += 1;
  }
  console.log(
    `[minio] synced ${syncedCount} base file(s) into ${localModelPath}`
    + (skippedExisting ? ` (${skippedExisting} existing file(s) preserved)` : "")
  );
}

async function syncFinetunedModelFromMinio(modelName, localModelPath, datasetName) {
  const folderName  = safeModelFolderName(modelName);
  const safeDataset = safeDatasetDirName(datasetName);
  const prefix      = `${folderName}/finetuned/${safeDataset}/`;
  let objects;
  try {
    objects = await minioListObjects(BUCKETS.models, prefix);
  } catch (e) {
    console.warn(`[minio] finetuned sync list failed (${prefix}): ${e.message}`);
    return false;
  }
  if (!objects.length) {
    console.log(`[minio] no finetuned weights found for model="${modelName}" dataset="${datasetName}" — will use base model`);
    return false;
  }
  const localFinetunedDir = path.join(localModelPath, "experiments", "finetuned", safeDataset);
  fs.mkdirSync(localFinetunedDir, { recursive: true });
  for (const obj of objects) {
    const relative = obj.name.slice(prefix.length);
    const destPath = path.join(localFinetunedDir, ...relative.split("/"));
    fs.mkdirSync(path.dirname(destPath), { recursive: true });
    try {
      await minioDownload(BUCKETS.models, obj.name, destPath);
    } catch (e) {
      console.error(`[minio] finetuned download failed for ${obj.name}: ${e.message}`);
    }
  }
  console.log(`[minio] synced ${objects.length} finetuned file(s) into ${localFinetunedDir}`);
  return true;
}

// ── Upload finetuned model to MinIO after training ──────────────────────────────
async function uploadFineTunedModel(modelName, modelPath, datasetName) {
  if (!modelName || !modelPath || !datasetName) return;
  const folderName   = safeModelFolderName(modelName);
  const safeDataset  = safeDatasetDirName(datasetName);
  const finetunedDir = path.join(modelPath, "experiments", "finetuned", safeDataset);
  if (!fs.existsSync(finetunedDir)) return;

  let ok = true;
  try { await minioClient.listBuckets(); }
  catch (e) { console.warn(`[finetune] MinIO unreachable; skipping upload: ${e.message}`); ok = false; }
  if (!ok) return;

  const files = collectFiles(finetunedDir).filter(f => {
    const relative = path.relative(finetunedDir, f).replace(/\\/g, "/");
    return !relative.split("/").some(part => part.startsWith('.'));
  });
  if (!files.length) return;

  console.log(`[finetune] uploading finetuned model for dataset="${datasetName}" from ${finetunedDir}`);
  for (const fullPath of files) {
    const relative = path.relative(finetunedDir, fullPath).replace(/\\/g, "/");
    try {
      await minioUpload(BUCKETS.models, `${folderName}/finetuned/${safeDataset}/${relative}`, fullPath);
    } catch (e) {
      console.error(`[finetune] upload failed for ${relative}: ${e.message}`);
    }
  }
  console.log(`[finetune] uploaded finetuned model: ${folderName}/finetuned/${safeDataset}/`);
}

// ── Cron scheduler ──────────────────────────────────────────────────────────────
const cron = require("node-cron");
function registerSchedule(s) {
  if (cronTasks.has(s.id)) { cronTasks.get(s.id).stop(); cronTasks.delete(s.id); }
  if (!s.enabled) return;
  if (!cron.validate(s.cron_time)) { console.error(`[scheduler] invalid cron "${s.cron_time}"`); return; }
  const task = cron.schedule(s.cron_time, () => {
    dbRun(`UPDATE schedules SET last_run=?, last_status='running' WHERE id=?`, [Date.now(), s.id]);
    runScheduledPipeline(s.model_id, s.dataset_id, s.extra_args || "", s.train_extra_args || "", s.run_extra_args || "")
      .then(() => dbRun(`UPDATE schedules SET last_status='done' WHERE id=?`, [s.id]))
      .catch(e => { console.error(`[scheduler] error:`, e.message); dbRun(`UPDATE schedules SET last_status='failed' WHERE id=?`, [s.id]); });
  });
  cronTasks.set(s.id, task);
  console.log(`[scheduler] registered schedule ${s.id} @ "${s.cron_time}"`);
}
function initScheduler() {
  const schedules = dbAll(`SELECT * FROM schedules WHERE enabled=1`);
  schedules.forEach(registerSchedule);
  console.log(`[scheduler] ${schedules.length} schedule(s) loaded`);
}

// ── DB init ─────────────────────────────────────────────────────────────────────
async function initDb() {
  const SQL = await initSqlJs();
  db = fs.existsSync(DB_PATH)
    ? new SQL.Database(fs.readFileSync(DB_PATH))
    : new SQL.Database();

  db.run(`CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, type TEXT NOT NULL, model_name TEXT NOT NULL,
    model_path TEXT NOT NULL, dataset TEXT NOT NULL DEFAULT '', extra_args TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'running', exit_code INTEGER, fail_reason TEXT, log_file TEXT,
    started_at INTEGER NOT NULL, ended_at INTEGER, duration_ms INTEGER)`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_started ON jobs(started_at DESC)`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_status  ON jobs(status)`);
  db.run(`CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL, created_at INTEGER NOT NULL)`);
  db.run(`CREATE TABLE IF NOT EXISTS deleted_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL)`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_deleted_models_name ON deleted_models(name)`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_deleted_models_path ON deleted_models(path)`);
  db.run(`CREATE TABLE IF NOT EXISTS schedules (
    id INTEGER PRIMARY KEY AUTOINCREMENT, model_id INTEGER NOT NULL, dataset_id INTEGER NOT NULL,
    cron_time TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1, last_run INTEGER,
    last_status TEXT, created_at INTEGER NOT NULL)`);
  try { db.run(`ALTER TABLE schedules ADD COLUMN extra_args TEXT NOT NULL DEFAULT ''`); } catch (_) {}
  try { db.run(`ALTER TABLE schedules ADD COLUMN train_extra_args TEXT NOT NULL DEFAULT ''`); } catch (_) {}
  try { db.run(`ALTER TABLE schedules ADD COLUMN run_extra_args TEXT NOT NULL DEFAULT ''`); } catch (_) {}
  db.run(`CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE,
    path TEXT NOT NULL DEFAULT '', created_at INTEGER NOT NULL)`);
  try { db.run(`ALTER TABLE datasets ADD COLUMN url       TEXT NOT NULL DEFAULT ''`); } catch (_) {}
  try { db.run(`ALTER TABLE datasets ADD COLUMN test_path TEXT NOT NULL DEFAULT ''`); } catch (_) {}
  db.run(`CREATE TABLE IF NOT EXISTS accuracy (
    id INTEGER PRIMARY KEY AUTOINCREMENT, model_name TEXT NOT NULL, dataset_name TEXT NOT NULL,
    accuracypercentage REAL, smape REAL, wape REAL, rmse REAL, job_id INTEGER NOT NULL,
    train_job_id INTEGER, recorded_at INTEGER NOT NULL)`);
  try { db.run(`ALTER TABLE accuracy ADD COLUMN smape REAL`); } catch (_) {}
  try { db.run(`ALTER TABLE accuracy ADD COLUMN rmse  REAL`); } catch (_) {}
  try { db.run(`ALTER TABLE accuracy ADD COLUMN accuracypercentage REAL`); } catch (_) {}
  try { db.run(`ALTER TABLE accuracy ADD COLUMN wape  REAL`); } catch (_) {}
  db.run(`CREATE INDEX IF NOT EXISTS idx_accuracy_model ON accuracy(model_name)`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_accuracy_time  ON accuracy(recorded_at DESC)`);
  db.run(`CREATE TABLE IF NOT EXISTS dag_registry (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    dag_id       TEXT NOT NULL UNIQUE,
    model_id     INTEGER,
    dataset_id   INTEGER,
    model_name   TEXT NOT NULL DEFAULT '',
    dataset_name TEXT NOT NULL DEFAULT '',
    cron         TEXT NOT NULL DEFAULT '',
    is_hardcoded INTEGER NOT NULL DEFAULT 0,
    description  TEXT NOT NULL DEFAULT '',
    created_at   INTEGER NOT NULL
  )`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_dag_registry ON dag_registry(dag_id)`);
  db.run(`CREATE TABLE IF NOT EXISTS active_models (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name   TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    bundle_path  TEXT NOT NULL,
    train_job_id INTEGER NOT NULL,
    hash_sha256  TEXT,
    artifact_mtime_ms INTEGER,
    promoted_at  INTEGER NOT NULL,
    UNIQUE(model_name, dataset_name)
  )`);
  // ── models table schema migrations ─────────────────────────────────────────
  try { db.run(`ALTER TABLE models ADD COLUMN source           TEXT NOT NULL DEFAULT 'uploaded'`); } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN source_kind      TEXT NOT NULL DEFAULT ''`);          } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN parent_model_id  INTEGER`);                           } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN parent_model_name TEXT NOT NULL DEFAULT ''`);         } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN original_model_id INTEGER`);                          } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN job_id           INTEGER`);                           } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN source_job_id    INTEGER`);                           } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN dataset_name     TEXT NOT NULL DEFAULT ''`);          } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN artifact_hash_sha256 TEXT NOT NULL DEFAULT ''`);     } catch (_) {}
  try { db.run(`ALTER TABLE models ADD COLUMN artifact_path    TEXT NOT NULL DEFAULT ''`);          } catch (_) {}
  persist();
  console.log("[db] ready →", DB_PATH);
}

// ── DB helpers ──────────────────────────────────────────────────────────────────
function persist() { fs.writeFileSync(DB_PATH, Buffer.from(db.export())); }
function dbRun(sql, params = []) { db.run(sql, params); persist(); }
function dbInsert(sql, params = []) {
  db.run(sql, params);
  const result = db.exec("SELECT last_insert_rowid()");
  persist();
  return result[0].values[0][0];
}
function dbGet(sql, params = []) {
  const stmt = db.prepare(sql); stmt.bind(params);
  const row  = stmt.step() ? stmt.getAsObject() : null;
  stmt.free(); return row;
}
function dbAll(sql, params = []) {
  const stmt = db.prepare(sql); stmt.bind(params);
  const rows = [];
  while (stmt.step()) rows.push(stmt.getAsObject());
  stmt.free(); return rows;
}

function candidateModelPathsForRow(row) {
  const candidates = [];
  const original = row.path || "";
  if (original) candidates.push(original);
  const baseNames = [
    safeUploadName(row.name),
    path.basename(original || ""),
    path.basename(original || "", path.extname(original || "")),
  ].filter(Boolean);
  for (const root of modelRootCandidates()) {
    for (const base of baseNames) {
      candidates.push(path.join(root, base));
      candidates.push(path.join(root, `${base}.pkl`));
      candidates.push(path.join(root, `${base}.joblib`));
    }
  }
  return [...new Set(candidates)];
}

function repairStaleModelRows() {
  const deleted = deletedModelLookup();
  for (const row of dbAll(`SELECT * FROM models`)) {
    if (isDeletedModelCandidate(row, deleted)) {
      dbRun(`DELETE FROM models WHERE id = ?`, [row.id]);
      continue;
    }
    if (row.path && fs.existsSync(row.path) && detectModelConfig(row.path)) continue;
    const replacement = candidateModelPathsForRow(row).find(candidate => fs.existsSync(candidate) && detectModelConfig(candidate));
    if (replacement && replacement !== row.path) {
      console.log(`[models] repaired stale path for "${row.name}": ${replacement}`);
      dbRun(`UPDATE models SET path = ? WHERE id = ?`, [replacement, row.id]);
    }
    const cfg = row.path && fs.existsSync(row.path) ? loadModelConfig(row.path) : null;
    if (cfg?.name && cfg.name !== row.name) {
      dbRun(`UPDATE models SET name = ? WHERE id = ?`, [cfg.name, row.id]);
    }
  }
}

function discoverLocalModels() {
  repairStaleModelRows();
  const deleted = deletedModelLookup();
  const existing = dbAll(`SELECT * FROM models`);
  const existingNames = new Set(existing.map(row => row.name));
  const candidates = [];
  for (const root of modelRootCandidates()) {
    try {
      for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
        const full = path.join(root, entry.name);
        if (entry.isFile() && [".pkl", ".joblib"].includes(path.extname(entry.name).toLowerCase())) {
          candidates.push({ name: path.basename(entry.name, path.extname(entry.name)), path: full });
        } else if (entry.isDirectory() && detectModelConfig(full)) {
          const cfg = loadModelConfig(full);
          candidates.push({ name: cfg?.name || entry.name, path: full });
        }
      }
    } catch (e) {
      console.warn(`[models] discovery skipped ${root}: ${e.message}`);
    }
  }

  for (const candidate of candidates) {
    if (isDeletedModelCandidate(candidate, deleted)) continue;
    if (existingNames.has(candidate.name)) continue;
    try {
      dbRun(`INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`, [candidate.name, candidate.path, Date.now()]);
      existingNames.add(candidate.name);
      console.log(`[models] discovered local model "${candidate.name}" -> ${candidate.path}`);
    } catch (_) {}
  }
}

// ── Logs ────────────────────────────────────────────────────────────────────────
const LOGS_DIR = path.join(__dirname, "logs");
if (!fs.existsSync(LOGS_DIR)) fs.mkdirSync(LOGS_DIR, { recursive: true });
const logPath      = (id) => path.join(LOGS_DIR, `job_${id}.log`);
const jobOutputDir = (id) => path.join(LOGS_DIR, `job_${id}`);
const logBuffers   = new Map();

function writeLog(file, text) { if (!file) return; try { fs.appendFileSync(file, text); } catch (_) {} }
function writeLogMinio(jobId, text) { logBuffers.set(jobId, (logBuffers.get(jobId) || "") + text); }

setInterval(async () => {
  for (const [jobId, text] of logBuffers.entries()) {
    if (!text) continue;
    try {
      const objectName = `job_${jobId}.log`;
      let existing = "";
      try { existing = await minioGetString(BUCKETS.logs, objectName); } catch (_) {}
      await minioPutBuffer(BUCKETS.logs, objectName, existing + text);
      logBuffers.set(jobId, "");
    } catch (e) {
      console.error(`[minio] log flush failed for job ${jobId}:`, e.message);
    }
  }
}, 3000);

// ── Runtime state ───────────────────────────────────────────────────────────────
const procs     = new Map();
const progress  = new Map();
const cronTasks = new Map();

// ── Express ─────────────────────────────────────────────────────────────────────
const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

function fmtMs(ms) {
  const s = Math.floor(ms / 1000), m = Math.floor(s / 60);
  return m ? `${m}m ${s % 60}s` : `${s}s`;
}
function readJsonObjectIfExists(filePath) {
  if (!filePath || !fs.existsSync(filePath)) return null;
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf8"));
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch (_) {
    return null;
  }
}
function normalizeLabelToken(value) {
  return String(value || "").trim().toLowerCase().replace(/[\s_-]+/g, "_");
}
function capitalizedLabel(value) {
  const trimmed = String(value || "").trim();
  if (!trimmed) return "";
  return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
}
function friendlyModelTypeName(modelType) {
  const normalized = normalizeLabelToken(modelType);
  if (!normalized) return "";
  const known = {
    random_forest: "Random Forest",
    extra_trees: "Extra Trees",
    hist_gradient_boosting: "Hist Gradient Boosting",
    lightgbm: "LightGBM",
    xgboost: "XGBoost",
    chronos: "Chronos",
    chronos_2: "Chronos",
    chronos_bolt: "Chronos",
    moirai: "Moirai",
    timesfm: "TimesFM",
    lag_llama: "Lag-Llama",
    pipeline: "Pipeline",
    train: "Train",
    run: "Inference",
    inference: "Inference",
  };
  if (known[normalized]) return known[normalized];
  if (normalized.includes("chronos")) return "Chronos";
  if (normalized.includes("lightgbm")) return "LightGBM";
  if (normalized.includes("xgboost")) return "XGBoost";
  if (normalized.includes("random_forest")) return "Random Forest";
  if (normalized.includes("extra_trees")) return "Extra Trees";
  if (normalized.includes("hist_gradient_boosting")) return "Hist Gradient Boosting";
  if (normalized.includes("lag_llama")) return "Lag-Llama";
  if (normalized.includes("moirai")) return "Moirai";
  if (normalized.includes("timesfm")) return "TimesFM";
  if (normalized === "run" || normalized === "inference") return "Inference";
  if (normalized === "train") return "Train";
  if (normalized === "pipeline") return "Pipeline";
  return "";
}
function normalizeJobTypeLabel(type) {
  const normalized = normalizeLabelToken(type);
  if (!normalized) return "";
  if (normalized === "run" || normalized === "inference") return "Inference";
  if (normalized === "train") return "Train";
  if (normalized === "pipeline") return "Pipeline";
  return capitalizedLabel(normalized.replace(/_/g, " "));
}
function normalizeJobTypeClass(type) {
  const normalized = normalizeLabelToken(type);
  if (normalized === "run" || normalized === "inference") return "run";
  if (normalized === "train") return "train";
  if (normalized === "pipeline") return "run";
  return normalized || "run";
}
function pipelineJobModeLabel(job = null) {
  const meta = parseStoredJsonObject(job?.extra_args);
  const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
  const mode = normalizeLabelToken(conf?.mode || meta?.mode || job?.mode || "");
  if (mode === "inference" || mode === "run") return "Inference";
  if (mode === "train" || mode === "job" || mode === "pipeline" || mode === "") return "Train";
  return capitalizedLabel(mode.replace(/_/g, " "));
}
function pipelineJobModelName(job = null) {
  const meta = parseStoredJsonObject(job?.extra_args);
  const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
  const candidate = String(
    conf?.model_name ||
    conf?.modelName ||
    meta?.model_name ||
    meta?.modelName ||
    job?.model_name ||
    ""
  ).trim();
  if (!candidate) return "";
  const normalized = normalizeLabelToken(candidate);
  if (normalized === "launcher_pipeline" || normalized === "m5_pipeline_train" || normalized === "m5_inference") return "";
  return candidate;
}
function pipelineJobFallbackModelLabel(job = null) {
  const meta = parseStoredJsonObject(job?.extra_args);
  const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
  return friendlyModelTypeName(conf?.model_type || meta?.model_type || job?.model_type || "");
}
function isPipelineAliasName(value) {
  const normalized = normalizeLabelToken(value);
  return ["pipeline", "launcher_pipeline", "m5_pipeline_train", "m5_inference", "airflow_dag"].includes(normalized);
}
function findRegisteredModelForJob(job = null) {
  if (!job) return null;
  const clauses = [];
  const params = [];
  if (job.id !== undefined && job.id !== null) {
    clauses.push("source_job_id = ?");
    params.push(job.id);
    clauses.push("job_id = ?");
    params.push(job.id);
  }
  if (!clauses.length) return null;
  return dbGet(
    `SELECT * FROM models WHERE ${clauses.join(" OR ")} ORDER BY created_at DESC, id DESC LIMIT 1`,
    params
  );
}
function readSavedModelDisplayName(modelPath) {
  if (!modelPath || !fs.existsSync(modelPath) || !fs.statSync(modelPath).isDirectory()) return "";
  const metadata = readJsonObjectIfExists(path.join(modelPath, "metadata.json"));
  if (metadata?.name) return String(metadata.name).trim();
  const config = readJsonObjectIfExists(path.join(modelPath, "config.json"));
  if (config?.name) return String(config.name).trim();
  return "";
}
function resolveJobDisplayModelName(job = null) {
  if (!job) return "";
  const savedModelName = readSavedModelDisplayName(job.model_path);
  if (savedModelName) return savedModelName;

  const registeredModel = findRegisteredModelForJob(job);
  if (registeredModel?.name) return String(registeredModel.name).trim();

  const pipelineModelName = normalizeLabelToken(job.type) === "pipeline" ? pipelineJobModelName(job) : "";
  if (pipelineModelName) return pipelineModelName;

  if (normalizeLabelToken(job.type) === "pipeline") {
    const pipelineTypeLabel = pipelineJobFallbackModelLabel(job);
    if (pipelineTypeLabel) return pipelineTypeLabel;
  }

  const cfg = job.model_path ? loadModelConfig(job.model_path) : null;
  const typeLabel = friendlyModelTypeName(cfg?.model_type || cfg?.name || job.model_type || "");
  if (typeLabel) return typeLabel;

  if (normalizeLabelToken(job.type) === "pipeline") {
    return normalizeJobTypeLabel(job.type);
  }

  if (cfg?.name) {
    const resolvedCfgName = String(cfg.name).trim();
    if (resolvedCfgName) return resolvedCfgName;
  }

  return String(job.model_name || "").trim();
}
function resolveJobDisplayId(job = null) {
  return job?.id ?? null;
}
function resolveJobDisplayType(job = null) {
  if (!job) return "";
  const type = String(job.type || "").trim().toLowerCase();
  if (type === "pipeline") return pipelineJobModeLabel(job);
  return normalizeJobTypeLabel(type);
}
function resolveAccuracyDisplayRow(row = {}) {
  const job = row.job_id ? dbGet(`SELECT * FROM jobs WHERE id = ?`, [row.job_id]) : null;
  const trainJob = row.train_job_id ? dbGet(`SELECT * FROM jobs WHERE id = ?`, [row.train_job_id]) : null;
  const displayJob = job || trainJob || null;
  const jobModelName = resolveJobDisplayModelName(job);
  const trainJobModelName = resolveJobDisplayModelName(trainJob);
  const rowModelName = String(row.display_model_name || row.model_name || "").trim();
  const rowModelToken = normalizeLabelToken(rowModelName);
  const rowTypeLabel = rowModelToken === "m5_inference"
    ? "Inference"
    : rowModelToken === "m5_pipeline_train"
      ? "Train"
      : rowModelToken === "pipeline"
        ? "Train"
        : "";
  const displayModelName =
    jobModelName ||
    trainJobModelName ||
    (displayJob?.type === "pipeline" ? pipelineJobModelName(displayJob) : "") ||
    pipelineJobFallbackModelLabel(displayJob) ||
    (isPipelineAliasName(rowModelName) ? rowTypeLabel : rowModelName);
  return {
    ...row,
    display_model_name: displayModelName,
    job_type: displayJob?.type === "pipeline"
      ? pipelineJobModeLabel(displayJob)
      : normalizeJobTypeLabel(displayJob?.type || job?.type || trainJob?.type || row.job_type || rowTypeLabel || ""),
    job_display_id: resolveJobDisplayId(displayJob) ?? row.job_id ?? row.train_job_id ?? null,
  };
}
function enrichJob(j) {
  const running = procs.has(j.id);
  j.status      = running ? "running" : j.status;
  j.duration_ms = running ? Date.now() - j.started_at : j.duration_ms;
  j.display_model_name = resolveJobDisplayModelName(j);
  j.display_type = resolveJobDisplayType(j);
  return j;
}
function parseProgress(text, jobId) {
  const p = progress.get(jobId);
  if (!p) return;
  const sm = text.match(/Series\s+(\d+)\/(\d+)\s+done\s+([\d.]+)%/);
  if (sm) { p.percent = Math.min(100, parseFloat(sm[3])); p.detail = `Series ${sm[1]} / ${sm[2]}`; }
  const em = text.match(/Epoch\s+(\d+):\s+\S+\s+(\d+)\/(\d+)/);
  if (em) {
    const ep = parseInt(em[1]), step = parseInt(em[2]), tot = parseInt(em[3]);
    p.percent = Math.min(99, Math.round(((ep + step / tot) / p.totalEpochs) * 100));
    p.detail  = `Epoch ${ep + 1} / ${p.totalEpochs}`;
  }
  const me = text.match(/Max epochs:\s+(\d+)/);
  if (me) p.totalEpochs = parseInt(me[1]);
}

// ── Model config ────────────────────────────────────────────────────────────────
function detectModelConfig(modelPath) {
  if (!modelPath) return null;
  if (modelPath.startsWith("airflow://")) return "pipeline";
  if (!fs.existsSync(modelPath)) return null;
  // Single .pkl file registered directly
  if (modelPath.endsWith(".pkl") || modelPath.endsWith(".joblib")) return "pkl";
  if (!fs.statSync(modelPath).isDirectory()) return null;
  if (fs.existsSync(path.join(modelPath, "model.json")))  return "model.json";
  if (fs.existsSync(path.join(modelPath, "config.json"))) return "config.json";
  const files = fs.readdirSync(modelPath);
  if (files.some(f => f === "model.py" || f.startsWith("modeling_"))) return "model.py";
  // Folder containing a .pkl (e.g. LightGBM drop-in)
  if (files.some(f => f.endsWith(".pkl") || f.endsWith(".joblib"))) return "pkl_folder";
  return null;
}
function loadModelConfig(modelPath) {
  const kind = detectModelConfig(modelPath);
  if (!kind) return null;
  if (kind === "pipeline") {
    return {
      name: modelPath.replace("airflow://", ""),
      model_type: "pipeline",
      train_script: "N/A",
      run_script: "N/A",
    };
  }
  // Direct .pkl file — derive folder and use its train_wrapper / run_wrapper
  if (kind === "pkl") {
    const managed = ensureManagedPklModel(modelPath, path.basename(modelPath, path.extname(modelPath)));
    return {
      name: path.basename(modelPath, path.extname(modelPath)), model_type: "pkl",
      train_script: "train_wrapper.py", run_script: "run_wrapper.py",
      dataset_param: "--dataset", model_param: "--model",
      _pklFile: managed.managedPkl, _folder: GENERIC_TABULAR_WRAPPER_DIR, _cwd: managed.managedDir,
    };
  }
  // Folder with a .pkl inside — same as above but resolve the file
  if (kind === "pkl_folder") {
    const pklFile = fs.readdirSync(modelPath).find(f => f.endsWith(".pkl") || f.endsWith(".joblib"));
    const sourcePkl = path.join(modelPath, pklFile);
    const managed = ensureManagedPklModel(sourcePkl, path.basename(modelPath));
    return {
      name: path.basename(modelPath), model_type: "pkl",
      train_script: "train_wrapper.py", run_script: "run_wrapper.py",
      dataset_param: "--dataset", model_param: "--model",
      _pklFile: managed.managedPkl, _folder: GENERIC_TABULAR_WRAPPER_DIR, _cwd: managed.managedDir,
    };
  }
  if (kind === "model.json") {
    const cfg = JSON.parse(fs.readFileSync(path.join(modelPath, "model.json"), "utf8"));
    cfg.model_type = cfg.model_type || "custom";
    if (
      !cfg.available_estimators &&
      cfg.train_script === "train_wrapper.py" &&
      cfg.run_script === "run_wrapper.py" &&
      cfg.model_param === "--model_path"
    ) {
      cfg.available_estimators = ["random_forest", "extra_trees", "hist_gradient_boosting", "lightgbm"];
    }
    if (cfg.model_value) cfg._runtimeModelValue = cfg.model_value;
    return cfg;
  }
  if (kind === "config.json") {
    const hfCfg    = JSON.parse(fs.readFileSync(path.join(modelPath, "config.json"), "utf8"));
    const modelType = hfCfg.model_type || "unknown";
    const wrapperMap = {
      "chronos":      { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      "chronos_bolt": { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      "t5":           { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      "moirai":       { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      "timesfm":      { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      "lag-llama":    { train: "lag_llama_train_wrapper.py", run: "lag_llama_run_wrapper.py" },
    };
    const scripts = wrapperMap[modelType] || { train: "train_wrapper.py", run: "run_wrapper.py" };
    return {
      name: hfCfg.name || modelType, model_type: modelType,
      train_script: scripts.train, run_script: scripts.run,
      dataset_param: "--dataset", model_param: "--model_path",
      _folder: __dirname, _cwd: __dirname, _hf: hfCfg,
    };
  }
  if (kind === "model.py") {
    return {
      name: path.basename(modelPath), model_type: "research",
      train_script: "train_wrapper.py", run_script: "run_wrapper.py",
      dataset_param: "--dataset", model_param: "--model",
    };
  }
  return null;
}

function modelPrimaryPath(modelPath, cfg = null) {
  if (!modelPath) return "";
  const ext = path.extname(modelPath).toLowerCase();
  if (ext === ".pkl" || ext === ".joblib") return modelPath;
  if (cfg?._pklFile) return cfg._pklFile;
  if (fs.existsSync(modelPath) && fs.statSync(modelPath).isDirectory()) {
    const files = fs.readdirSync(modelPath).filter(f => [".pkl", ".joblib"].includes(path.extname(f).toLowerCase()));
    if (files.length) return path.join(modelPath, files[0]);
  }
  return modelPath;
}

function loadFeatureFileNames(filePath) {
  try {
    const ext = path.extname(filePath).toLowerCase();
    if (ext === ".json") {
      const data = JSON.parse(fs.readFileSync(filePath, "utf8"));
      if (Array.isArray(data)) return data.map(String).filter(Boolean);
      if (data && typeof data === "object") {
        for (const key of ["feature_cols", "features", "feature_names", "columns"]) {
          if (Array.isArray(data[key])) return data[key].map(String).filter(Boolean);
        }
      }
      return [];
    }
    const text = fs.readFileSync(filePath, "utf8").trim();
    if (!text) return [];
    let lines = text.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
    if (lines.length === 1 && lines[0].includes(",")) {
      return lines[0].split(",").map(item => item.trim()).filter(Boolean);
    }
    if (["feature", "features", "feature_name", "feature_names", "column", "columns"].includes(lines[0].toLowerCase())) {
      lines = lines.slice(1);
    }
    return lines.map(line => line.split(",", 1)[0].trim()).filter(Boolean);
  } catch (_) {
    return [];
  }
}

function findSidecarFiles(modelPath) {
  if (!modelPath || !fs.existsSync(modelPath)) return [];
  const stat = fs.statSync(modelPath);
  const dir = stat.isDirectory() ? modelPath : path.dirname(modelPath);
  const stem = stat.isFile() ? path.basename(modelPath, path.extname(modelPath)) : "";
  const names = [
    "feature_columns.csv", "features.csv", "features.txt", "features.json", "schema.json",
    "model.json", "config.json", "tokenizer.json", "preprocessor.json", "preprocessing_report.json",
  ];
  if (stem) names.unshift(`${stem}_features.csv`, `${stem}_features.txt`, `${stem}_features.json`);
  const found = new Map();
  for (const name of names) {
    const fp = path.join(dir, name);
    if (fs.existsSync(fp) && fs.statSync(fp).isFile()) found.set(path.resolve(fp), fp);
  }
  try {
    for (const f of fs.readdirSync(dir)) {
      if (/features?\.(csv|txt|json)$/i.test(f) || /\.(schema|config)\.json$/i.test(f)) {
        const fp = path.join(dir, f);
        if (fs.statSync(fp).isFile()) found.set(path.resolve(fp), fp);
      }
    }
  } catch (_) {}
  return [...found.values()].sort();
}

function inspectPklRequirements(modelPath) {
  if (!fs.existsSync(MODEL_REQUIREMENTS_SCRIPT)) {
    return { ok: false, artifact_type: "pkl", error: "_model_requirements.py missing" };
  }
  const python = process.platform === "win32" ? "python" : "python3";
  const result = spawnSync(python, [MODEL_REQUIREMENTS_SCRIPT, "--model", modelPath], {
    cwd: __dirname,
    encoding: "utf8",
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    maxBuffer: 1024 * 1024 * 20,
  });
  const raw = (result.stdout || "").trim();
  if (result.error) return { ok: false, artifact_type: "pkl", error: result.error.message };
  if (result.status !== 0 && !raw) {
    return { ok: false, artifact_type: "pkl", error: (result.stderr || `python exited ${result.status}`).trim() };
  }
  try {
    return JSON.parse(raw || "{}");
  } catch (e) {
    return { ok: false, artifact_type: "pkl", error: `Bad inspector output: ${e.message}`, raw: raw.slice(0, 500) };
  }
}

function folderModelRequirements(modelPath, cfg, kind) {
  const requiredFiles = [];
  const missingFiles = [];
  const scripts = [cfg?.train_script, cfg?.run_script].filter(Boolean);
  const configFile = kind === "model.json" ? "model.json" : kind === "config.json" ? "config.json" : null;
  if (configFile) requiredFiles.push(configFile);
  requiredFiles.push(...scripts);
  for (const file of requiredFiles) {
    if (!fs.existsSync(path.join(modelPath, file))) missingFiles.push(file);
  }
  const sidecars = findSidecarFiles(modelPath).map(fp => ({
    path: fp,
    name: path.basename(fp),
    feature_count: /features?|schema/i.test(path.basename(fp)) ? loadFeatureFileNames(fp).length : 0,
  }));
  return {
    ok: true,
    artifact_type: "folder",
    model_type: cfg?.model_type || "custom",
    required_files: requiredFiles,
    missing_files: missingFiles,
    sidecar_files: sidecars,
  };
}

function buildModelRequirements({ modelPath, datasetPath = "", extraArgs = "", args = null }) {
  const cfg = loadModelConfig(modelPath);
  const kind = detectModelConfig(modelPath);
  if (!cfg || !kind) {
    return { valid: false, error: "No recognised model config found.", requirements: null };
  }

  args = Array.isArray(args) ? args : splitArgs(extraArgs);
  const primary = modelPrimaryPath(modelPath, cfg);
  const req = {
    valid: true,
    model_path: modelPath,
    primary_model_path: primary,
    config: cfg,
    requirements: null,
    dataset: null,
    preflight: { ok: true, errors: [], warnings: [], suggested_args: [] },
  };

  if (kind === "pipeline") {
    req.requirements = { artifact_type: "pipeline" };
    return req;
  }

  if (cfg.model_type === "pkl") {
    const pklReq = inspectPklRequirements(primary);
    const explicitFeatureCols = argValue(args, ["--feature-cols", "--feature_cols"]);
    const explicitFeatureFile = argValue(args, ["--feature-file", "--feature_file"]);
    if (explicitFeatureCols) {
      pklReq.features = explicitFeatureCols.split(",").map(v => v.trim()).filter(Boolean);
      pklReq.feature_count = pklReq.features.length;
      pklReq.feature_source = "extraArgs.--feature-cols";
    } else if (explicitFeatureFile) {
      const featureFile = path.isAbsolute(explicitFeatureFile) ? explicitFeatureFile : path.join(path.dirname(primary), explicitFeatureFile);
      pklReq.features = loadFeatureFileNames(featureFile);
      pklReq.feature_count = pklReq.features.length;
      pklReq.feature_source = `extraArgs.--feature-file:${explicitFeatureFile}`;
    }
    req.requirements = pklReq;
    if (!pklReq.ok) {
      req.preflight.ok = false;
      req.preflight.errors.push(`Could not inspect model: ${pklReq.error}`);
    }
    if (!datasetPath) {
      req.preflight.ok = false;
      req.preflight.errors.push("A CSV or Parquet dataset is required for .pkl/.joblib models.");
    } else {
      const datasetExt = path.extname(datasetPath).toLowerCase();
      let isM5Bundle = false;
      if (fs.existsSync(datasetPath) && fs.statSync(datasetPath).isDirectory()) {
        try { validateM5BundlePath(datasetPath); isM5Bundle = true; } catch (_) {}
      }
      const cols = [".csv", ".parquet"].includes(datasetExt) ? csvHeaderColumns(datasetPath) : [];
      if (isM5Bundle) {
        // M5 bundles are now supported via generic Train/Run using decoupled wrappers.
        // We no longer block preflight.
      } else if (![".csv", ".parquet"].includes(datasetExt)) {
        req.preflight.ok = false;
        req.preflight.errors.push("A CSV or Parquet dataset is required for .pkl/.joblib models.");
      }
      const missing = (pklReq.features || []).filter(col => !cols.includes(col));
      req.dataset = {
        path: datasetPath,
        columns: cols,
        missing_feature_columns: missing,
        present_feature_count: (pklReq.features || []).length - missing.length,
      };
      if ((!pklReq.features || !pklReq.features.length) && pklReq.n_features_in && cols.length) {
        const inferred = cols.filter(col => !["target", "sales", "date", "d", "id"].includes(col));
        if (inferred.length === Number(pklReq.n_features_in)) {
          pklReq.features = inferred;
          pklReq.feature_count = inferred.length;
          pklReq.feature_source = "dataset_columns_matching_n_features_in";
          req.dataset.missing_feature_columns = [];
          req.dataset.present_feature_count = inferred.length;
        }
      }
      const featureCount = (pklReq.features || []).length;
      const presentCount = req.dataset.present_feature_count;
      const coverage = featureCount ? presentCount / featureCount : 0;
      const datasetName = argValue(args, ["--dataset"]) || "";
      const finetunedBundle = finetunedBundlePathForDataset(primary, datasetName);
      const hasUsableFinetunedBundle = finetunedBundleLooksUsable(finetunedBundle);
      if (isM5Bundle) {
        // M5 bundles are handled by generic decoupled wrappers, skip feature checks
      } else if (missing.length && coverage < 0.6 && !hasUsableFinetunedBundle) {
        req.preflight.ok = false;
        req.preflight.errors.push(
          `Dataset only provides ${presentCount}/${featureCount} required feature columns for this .pkl model. ` +
          `This model expects engineered features or a matching finetuned bundle, so auto-filling would produce misleading training or predictions.`
        );
      } else if (missing.length && coverage < 0.6 && hasUsableFinetunedBundle) {
        req.preflight.ok = false;
        req.preflight.errors.push(
          `Dataset only provides ${presentCount}/${featureCount} raw .pkl feature columns, but a usable finetuned bundle already exists for dataset '${datasetName}'. ` +
          `Use that finetuned bundle instead of retraining or scoring against mostly missing features.`
        );
      } else if (missing.length && !hasArg(args, ["--fill-missing-features", "--fill_missing_features"])) {
        req.preflight.warnings.push(`Dataset is missing ${missing.length} feature column(s): ${missing.join(", ")}. They will be auto-filled with defaults.`);
        // Auto-add --fill-missing-features so model_wrapper.py doesn't crash
        req.preflight.suggested_args.push("--fill-missing-features");
      }
    }
    if (pklReq.ok && (!pklReq.features || !pklReq.features.length)) {
      req.preflight.ok = false;
      req.preflight.errors.push("Could not infer required feature columns. Add a feature file, pass --feature-cols, or use a dataset whose non-target columns exactly match model.n_features_in_.");
      req.preflight.suggested_args.push("--feature-file /path/to/feature_columns.csv");
    }
  } else {
    req.requirements = folderModelRequirements(modelPath, cfg, kind);
    if (req.requirements.missing_files?.length) {
      req.preflight.ok = false;
      req.preflight.errors.push(`Model is missing required file(s): ${req.requirements.missing_files.join(", ")}`);
    }
  }

  return req;
}

function assertModelPreflight({ modelPath, datasetPath = "", extraArgs = "" }, argsArray = null) {
  const req = buildModelRequirements({ modelPath, datasetPath, extraArgs, args: argsArray });
  if (!req.valid) throw new Error(req.error || "Invalid model");
  if (!req.preflight.ok) {
    const msg = req.preflight.errors.join(" | ");
    const suggestion = req.preflight.suggested_args?.length ? ` Suggested args: ${req.preflight.suggested_args.join(" ")}` : "";
    throw new Error(`${msg}${suggestion}`);
  }
  // Log warnings (non-blocking)
  for (const w of req.preflight.warnings || []) {
    console.warn(`[preflight] ${w}`);
  }
  // Auto-inject suggested args (e.g. --fill-missing-features)
  if (argsArray && req.preflight.suggested_args?.length) {
    for (const arg of req.preflight.suggested_args) {
      if (!argsArray.includes(arg)) {
        argsArray.push(arg);
      }
    }
  }
  return req;
}

function assertGenericDatasetFile(datasetPath, action = "run") {
  if (!datasetPath) return;
  if (fs.existsSync(datasetPath) && fs.statSync(datasetPath).isDirectory()) {
    let isM5 = false;
    try { validateM5BundlePath(datasetPath); isM5 = true; } catch (_) {}
    if (isM5) {
      throw new Error(
        `Raw M5 bundle folders cannot be used with generic ${action}. ` +
        `Use the M5 Pipeline for '${path.basename(datasetPath)}', or select an engineered feature dataset like m5_features_sample for Train/Run.`
      );
    }
    throw new Error(`Generic ${action} requires a dataset file, not a directory: ${datasetPath}`);
  }
}

// ── Recursive file collector ────────────────────────────────────────────────────
function collectFiles(dirOrFile) {
  if (!fs.existsSync(dirOrFile)) return [];
  const stat = fs.statSync(dirOrFile);
  if (stat.isFile()) return [dirOrFile];
  const results = [];
  for (const entry of fs.readdirSync(dirOrFile, { withFileTypes: true })) {
    const full = path.join(dirOrFile, entry.name);
    if (entry.isDirectory()) results.push(...collectFiles(full));
    else results.push(full);
  }
  return results;
}

// ── Core job runner ─────────────────────────────────────────────────────────────
async function startJob(type, scriptPath, args, cwd, meta) {

  const { modelName, modelPath } = meta;
  const requestedArgs = [...args];
  const startedAt = Date.now();
  const jobId = dbInsert(
    `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at) VALUES (?,?,?,?,?,'running',?)`,
    [type, modelName, modelPath, meta.dataset || "", meta.extraArgs || "", startedAt]
  );
  const lp = logPath(jobId), outDir = jobOutputDir(jobId);
  dbRun(`UPDATE jobs SET log_file = ? WHERE id = ?`, [lp, jobId]);
  try { fs.mkdirSync(outDir, { recursive: true }); } catch (_) {}
  progress.set(jobId, { percent: 0, detail: "", totalEpochs: 50 });

  try { await syncModelFromMinio(modelName, modelPath); }
  catch (e) { console.warn(`[minio] base weight sync skipped: ${e.message}`); }

  if (type === "run" && meta.dataset) {
    try {
      const synced = await syncFinetunedModelFromMinio(modelName, modelPath, meta.dataset);
      if (synced) {
        console.log(`[minio] finetuned weights synced for model="${modelName}" dataset="${meta.dataset}"`);
      }
    } catch (e) {
      console.warn(`[minio] finetuned sync skipped: ${e.message}`);
    }
  }

  const header = [
    `[launcher] job #${jobId} — ${type} — ${new Date().toISOString()}`,
    `[launcher] $ python ${path.basename(scriptPath)} ${args.join(" ")}`,
    "",
  ].join("\n");
  fs.writeFileSync(lp, header);
  writeLogMinio(jobId, header);

  const python = process.platform === "win32" ? "python" : "python3";
  const child  = spawn(python, ["-u", scriptPath, ...args], {
    cwd,
    stdio: ["ignore", "pipe", "pipe"],
    env: {
      ...process.env,
      PYTHONUNBUFFERED: "1",
      PYTHONIOENCODING: "utf-8",
      JOB_OUTPUT_DIR: outDir,
      JOB_ID: String(jobId),
    },
  });
  procs.set(jobId, child);
  console.log(`[job ${jobId}] started PID ${child.pid}`);

  // Job timeout — configurable via JOB_TRAIN_TIMEOUT_MS / JOB_RUN_TIMEOUT_MS env vars
  const timeoutMs = type === "train" ? JOB_TRAIN_TIMEOUT : JOB_RUN_TIMEOUT;
  const jobTimer = setTimeout(() => {
    if (procs.has(jobId)) {
      console.warn(`[job ${jobId}] timed out after ${timeoutMs}ms, killing...`);
      try { child.kill("SIGTERM"); } catch (_) {}
      setTimeout(() => { try { child.kill("SIGKILL"); } catch (_) {} }, 5000);
      dbRun(`UPDATE jobs SET status='failed', fail_reason='Job timed out', ended_at=? WHERE id=? AND status='running'`, [Date.now(), jobId]);
      procs.delete(jobId);
    }
  }, timeoutMs);

  child.stdout.on("data", d => { const t = d.toString(); writeLog(lp, t); writeLogMinio(jobId, t); parseProgress(t, jobId); });
  child.stderr.on("data", d => { const t = d.toString(); writeLog(lp, t); writeLogMinio(jobId, t); });

  const cleanup = async () => {
    // outDir (JOB_OUTPUT_DIR = logs/job_<id>/) is intentionally preserved for save-model.
    // Only clean up in-memory log buffers after a delay.
    setTimeout(() => { logBuffers.delete(jobId); }, 30000);
  };

  child.on("close", async (code) => {
    clearTimeout(jobTimer);
    console.log(`[debug] close fired job=${jobId} type=${type} fromPipeline=${meta.fromPipeline}`);
    const endedAt = Date.now(), duration_ms = endedAt - startedAt;
    const resolvedModelName = resolveActualModelName(type, requestedArgs, meta, cwd);
    const row = dbGet(`SELECT status FROM jobs WHERE id = ?`, [jobId]);
    procs.delete(jobId);
    progress.delete(jobId);

    if (row?.status === "cancelled") {
      dbRun(`UPDATE jobs SET ended_at=?, duration_ms=? WHERE id=?`, [endedAt, duration_ms, jobId]);
      writeLog(lp, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
      writeLogMinio(jobId, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
    } else if (code === 0) {
      writeLog(lp, `\n[DONE] Duration: ${fmtMs(duration_ms)}\n`);
      writeLogMinio(jobId, `\n[DONE] Duration: ${fmtMs(duration_ms)}\n`);
      const logText = require("fs").existsSync(lp) ? require("fs").readFileSync(lp, "utf8") : "";
      const finalModelName = resolveActualModelNameFromLog(type, logText, resolvedModelName, cwd);
      const displayModelName = repairMetricModelName(finalModelName, jobId, meta.modelPath);
      dbRun(`UPDATE jobs SET status="done", model_name=?, exit_code=0, ended_at=?, duration_ms=? WHERE id=?`, [displayModelName, endedAt, duration_ms, jobId]);
      
      if (!meta.fromPipeline && !recordedJobs.has(jobId)) {
        recordedJobs.add(jobId);
        const { smape, wape, rmse } = parseMetrics(logText);
        console.log(`[debug] parsed metrics — smape=${smape} wape=${wape} rmse=${rmse}`);
        if (smape !== null || wape !== null || rmse !== null) {
          try { recordAccuracy(displayModelName, meta.dataset, smape, wape, rmse, jobId, null); }
          catch (e) { console.error(`[accuracy] recordAccuracy failed:`, e.message); }
        }
      }

      const jobRow = dbGet(`SELECT model_path FROM jobs WHERE id = ?`, [jobId]);
      const forecastFile = findForecastImage(jobId, jobRow?.model_path, startedAt);
      if (forecastFile) {
        try {
          await minioUpload(BUCKETS.outputs, `job_${jobId}/forecast.png`, forecastFile);
          console.log(`[minio] forecast uploaded for job ${jobId}`);
        } catch (e) {
          console.error(`[minio] forecast upload failed for job ${jobId}:`, e.message);
        }
      }
      // Training complete — artifact is in JOB_OUTPUT_DIR (logs/job_<id>/).
      // No auto-promotion: use POST /api/jobs/<id>/save-model to register.
    } else if (code !== null) {
      const reason = `Exited with code ${code}`;
      const displayModelName = repairMetricModelName(resolvedModelName, jobId, meta.modelPath);
      dbRun(`UPDATE jobs SET status='failed', model_name=?, exit_code=?, fail_reason=?, ended_at=?, duration_ms=? WHERE id=?`, [displayModelName, code, reason, endedAt, duration_ms, jobId]);
      writeLog(lp, `\n[ERROR] ${reason}. Duration: ${fmtMs(duration_ms)}\n`);
      writeLogMinio(jobId, `\n[ERROR] ${reason}. Duration: ${fmtMs(duration_ms)}\n`);
    } else {
      const displayModelName = repairMetricModelName(resolvedModelName, jobId, meta.modelPath);
      dbRun(`UPDATE jobs SET status='cancelled', model_name=?, ended_at=?, duration_ms=? WHERE id=?`, [displayModelName, endedAt, duration_ms, jobId]);
      writeLog(lp, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
      writeLogMinio(jobId, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
    }

    const finalBuf = logBuffers.get(jobId);
    if (finalBuf) {
      logBuffers.delete(jobId);
      try {
        const objectName = `job_${jobId}.log`;
        let existing = "";
        try { existing = await minioGetString(BUCKETS.logs, objectName); } catch (_) {}
        await minioPutBuffer(BUCKETS.logs, objectName, existing + finalBuf);
        console.log(`[minio] final log flushed for job ${jobId}`);
      } catch (e) {
        console.error(`[minio] final log flush failed for job ${jobId}:`, e.message);
      }
    }
    await cleanup();
  });

  child.on("error", err => {
    procs.delete(jobId); progress.delete(jobId);
    const endedAt = Date.now();
    dbRun(`UPDATE jobs SET status='failed', fail_reason=?, ended_at=?, duration_ms=? WHERE id=?`, [err.message, endedAt, endedAt - startedAt, jobId]);
    writeLog(lp, `\n[ERROR] ${err.message}\n`);
    writeLogMinio(jobId, `\n[ERROR] ${err.message}\n`);
    cleanup();
  });

  return jobId;
}

function findForecastImage(jobId, modelPath, startedAt) {
  const outDir = jobOutputDir(jobId);
  console.log(`[forecast] outDir: ${outDir}, exists: ${fs.existsSync(outDir)}`);

  if (fs.existsSync(outDir)) {
    const files = fs.readdirSync(outDir);
    console.log(`[forecast] files in outDir:`, files);
    const explicit = path.join(outDir, "forecast.png");
    if (fs.existsSync(explicit)) return explicit;
    const pngs = files.filter(f => f.toLowerCase().endsWith(".png"));
    if (pngs.length) return path.join(outDir, pngs[0]);
  }

  if (modelPath) {
    const candidates = [
      path.join(modelPath, "forecast.png"),
      path.join(modelPath, "outputs", "forecast.png"),
      path.join(modelPath, `forecast_${jobId}.png`),
    ];
    console.log(`[forecast] checking modelPath candidates:`, candidates.map(c => `${c} → ${fs.existsSync(c)}`));
    for (const candidate of candidates) {
      if (fs.existsSync(candidate)) {
        try {
          const st = fs.statSync(candidate);
          if (!startedAt || st.mtimeMs >= startedAt - 60000) return candidate;
        } catch (_) {}
      }
    }
  }

  const job = dbGet(`SELECT extra_args, model_path FROM jobs WHERE id = ?`, [jobId]);
  const meta = parseStoredJsonObject(job?.extra_args);
  const m5VersionDir = resolveSavedM5VersionDir(jobId, job, meta, resolveWritableModelsRoot());
  if (m5VersionDir) {
    const m5Forecast = path.join(m5VersionDir, "forecast.png");
    console.log(`[forecast] checking M5 version forecast: ${m5Forecast} → ${fs.existsSync(m5Forecast)}`);
    if (fs.existsSync(m5Forecast)) return m5Forecast;
  }

  console.warn(`[forecast] no PNG found for job ${jobId}`);
  return null;
}

// ── Active-model promotion ──────────────────────────────────────────────────

/**
 * Parse the [ACTIVE_MODEL] tagged line emitted by model_wrapper.py.
 * Returns the absolute bundle path or empty string.
 */
function parseActiveModelPath(logText) {
  if (!logText) return "";
  const m = logText.match(/^\[ACTIVE_MODEL\]\s+(.+)$/m);
  return m ? m[1].trim() : "";
}

/**
 * Read active_model.json from the finetuned dir and verify the bundle
 * was actually written during the current job (mtime >= job startedAt).
 * On success, upserts the active_models DB row.
 * On failure, leaves any existing active_models row unchanged.
 */
async function promoteTrainedModel(jobId, datasetName, modelPath, cwd, logText, startedAt, launcherModelName) {
  if (!datasetName) {
    console.log(`[promote] no dataset name for job ${jobId}; skipping promotion.`);
    return;
  }

  // Resolve the finetuned dir the same way train_wrapper / model_wrapper do
  const safeDataset = safeDatasetDirName(datasetName);
  const finetunedDir = path.join(cwd, "experiments", "finetuned", safeDataset);
  const activeMetaPath = path.join(finetunedDir, "active_model.json");

  if (!fs.existsSync(activeMetaPath)) {
    // Try modelPath-relative dir (for models whose cwd != project root)
    const alt = path.join(path.dirname(modelPath), "experiments", "finetuned", safeDataset, "active_model.json");
    if (!fs.existsSync(alt)) {
      console.warn(`[promote] active_model.json not found after job ${jobId}; skipping promotion.`);
      return;
    }
  }

  let meta;
  try {
    const metaFile = fs.existsSync(activeMetaPath) ? activeMetaPath
      : path.join(path.dirname(modelPath), "experiments", "finetuned", safeDataset, "active_model.json");
    meta = JSON.parse(fs.readFileSync(metaFile, "utf8"));
  } catch (e) {
    console.error(`[promote] could not read active_model.json after job ${jobId}: ${e.message}`);
    return;
  }

  const bundlePath = meta.active_bundle_path || "";
  if (!bundlePath || !fs.existsSync(bundlePath)) {
    console.error(`[promote] active_model.json points to missing bundle: ${bundlePath}; skipping promotion.`);
    return;
  }

  // Verification: bundle mtime must be >= job startedAt (proves fresh write)
  const bundleStat = fs.statSync(bundlePath);
  const bundleMtimeMs = Math.floor(bundleStat.mtimeMs);
  if (bundleMtimeMs < startedAt - 5000) {  // 5 s grace for filesystem clock skew
    console.error(
      `[promote] bundle mtime ${bundleMtimeMs} is older than job start ${startedAt}; ` +
      `artifact was not freshly written by job ${jobId}. Skipping promotion.`
    );
    return;
  }

  // Also cross-check with [ACTIVE_MODEL] log tag if present
  const loggedPath = parseActiveModelPath(logText);
  if (loggedPath && path.resolve(loggedPath) !== path.resolve(bundlePath)) {
    console.warn(
      `[promote] [ACTIVE_MODEL] log tag (${loggedPath}) differs from active_model.json ` +
      `(${bundlePath}). Using active_model.json.`
    );
  }

  // Use the original launcher model name, falling back to safeDatasetDirName
  const modelName = launcherModelName || safeDatasetDirName(datasetName);

  // Upsert the active_models row
  dbRun(
    `INSERT OR REPLACE INTO active_models
       (model_name, dataset_name, bundle_path, train_job_id, hash_sha256, artifact_mtime_ms, promoted_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
    [
      modelName,
      datasetName,
      bundlePath,
      jobId,
      meta.artifact_hash_sha256 || null,
      bundleMtimeMs,
      Date.now(),
    ]
  );

  console.log(
    `[promote] job ${jobId} → active model promoted for model="${modelName}" ` +
    `dataset="${datasetName}" bundle=${bundlePath} sha256=${(meta.artifact_hash_sha256 || "").slice(0, 12)}...`
  );
}

// ── REST endpoints ──────────────────────────────────────────────────────────────

app.get("/api/active-model", (req, res) => {
  const { modelName, datasetName } = req.query;
  if (!modelName || !datasetName) return res.status(400).json({ error: "modelName and datasetName required" });
  
  const row = dbGet(
    `SELECT * FROM active_models WHERE model_name = ? AND dataset_name = ?`,
    [modelName, datasetName]
  );
  if (!row) return res.status(404).json({ error: "No active model found for this model/dataset pair" });
  
  const modelRow = dbGet(`SELECT path FROM models WHERE name = ?`, [modelName]);
  const isLatest = (() => {
    if (!modelRow) return false;
    const latestTrain = dbGet(
      `SELECT id FROM jobs WHERE model_path = ? AND dataset = ? AND type = 'train' AND status = 'done' ORDER BY id DESC LIMIT 1`,
      [modelRow.path, datasetName]
    );
    return latestTrain ? latestTrain.id === row.train_job_id : true;
  })();
  
  res.json({
    active_bundle_path: row.bundle_path,
    source_train_job_id: row.train_job_id,
    dataset_name: row.dataset_name,
    artifact_hash_sha256: row.hash_sha256,
    artifact_mtime_ms: row.artifact_mtime_ms,
    promoted_at: row.promoted_at,
    newly_produced_by_latest_job: isLatest
  });
});

app.get("/api/models", (req, res) => {
  try { discoverLocalModels(); } catch (e) { console.warn(`[models] discovery failed: ${e.message}`); }
  res.json(dbAll(`SELECT * FROM models ORDER BY name ASC`));
});

function parseStoredJsonObject(raw) {
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch (_) {
    return {};
  }
}

function safeM5VersionName(value) {
  const safe = String(value || "")
    .trim()
    .replace(/[^a-zA-Z0-9-_]/g, "")
    .replace(/^[-_]+|[-_]+$/g, "")
    .slice(0, 120);
  return safe || "m5";
}

function copyDirectoryRecursive(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) {
      copyDirectoryRecursive(srcPath, destPath);
    } else {
      fs.copyFileSync(srcPath, destPath);
    }
  }
}

function buildSavedModelConfig(job, modelName) {
  const parentConfig = loadModelConfig(job.model_path) || {};
  const modelType = parentConfig.model_type || "pkl_folder";
  return {
    name: modelName,
    model_type: modelType === "pkl" ? "pkl_folder" : modelType,
    train_script: parentConfig.train_script || "train_wrapper.py",
    run_script: parentConfig.run_script || "run_wrapper.py",
    dataset_param: parentConfig.dataset_param || "--dataset",
    model_param: parentConfig.model_param || "--model",
  };
}

function resolveSavedM5VersionDir(jobId, job, meta, modelsRoot) {
  const candidates = new Set();
  const versionVals = [
    meta?.conf?.version,
    meta?.version,
    meta?.conf?.run_id,
    meta?.run_id,
    meta?.dag_run_id,
    meta?.dagRunId,
    `m5_${jobId}`,
  ].filter(Boolean);
  for (const value of versionVals) {
    candidates.add(safeM5VersionName(value));
    candidates.add(String(value).trim());
  }

  const roots = modelsRoot ? [modelsRoot] : modelRootCandidates({ includeMissing: true });
  for (const root of roots) {
    for (const version of candidates) {
      const versionDir = path.join(root, "m5_versions", version);
      if (fs.existsSync(versionDir) && fs.statSync(versionDir).isDirectory() && fs.readdirSync(versionDir).length > 0) {
        return versionDir;
      }
    }
  }
  return "";
}

// ── Save a completed training job as a registered model ─────────────────────────
app.post("/api/jobs/:id/save-model", async (req, res) => {
  const jobId = parseInt(req.params.id);
  if (!Number.isFinite(jobId)) return res.status(400).json({ error: "Invalid job id" });

  const job = dbGet(`SELECT * FROM jobs WHERE id = ?`, [jobId]);
  if (!job) return res.status(404).json({ error: `Job ${jobId} not found` });
  if (job.status !== "done") return res.status(400).json({ error: `Job must be done to save a model (current status: ${job.status})` });
  if (!["train", "pipeline"].includes(job.type)) {
    return res.status(400).json({ error: `Only train or pipeline jobs can be saved as models (job type: ${job.type})` });
  }

  const modelName = String(req.body?.modelName || req.body?.name || "").trim();
  if (!modelName) return res.status(400).json({ error: "modelName is required" });

  const duplicate = dbGet(`SELECT id FROM models WHERE name = ?`, [modelName]);
  if (duplicate) return res.status(409).json({ error: `A model named '${modelName}' already exists. Choose a different name.` });

  try {
    const root = resolveWritableModelsRoot();
    const safeName = safeUploadName(modelName);
    const savedModelDir = path.join(root, `${safeName}-${jobId}`);
    if (fs.existsSync(savedModelDir)) {
      return res.status(409).json({ error: `Target directory already exists: ${savedModelDir}` });
    }
    fs.mkdirSync(savedModelDir, { recursive: true });

    const meta = parseStoredJsonObject(job.extra_args);
    const isM5Job =
      String(job.model_path || "").startsWith("airflow://m5_pipeline_train") ||
      String(job.model_path || "").startsWith("airflow://m5_inference") ||
      job.model_name === "m5_pipeline_train" ||
      job.model_name === "m5_inference" ||
      meta.dag_id === M5_TRAIN_DAG_ID ||
      meta.dag_id === M5_INFERENCE_DAG_ID;
    const parentModel = job.model_path ? dbGet(`SELECT id, name FROM models WHERE path = ?`, [job.model_path]) : null;
    const parentModelId = parentModel?.id || null;
    const parentModelName = parentModel?.name || "";
    const sourceKind = isM5Job ? "pipeline" : "trained";
    const originalModelId = parentModelId;
    const sourceJobId = jobId;
    let sourceDir = "";
    let configData = buildSavedModelConfig(job, modelName);

    if (isM5Job) {
      sourceDir = resolveSavedM5VersionDir(jobId, job, meta, root);
      if (!sourceDir) {
        return res.status(404).json({ error: `M5 version output not found for job ${jobId}` });
      }
      configData = {
        name: modelName,
        model_type: "pkl_folder",
        train_script: "train_wrapper.py",
        run_script: "run_wrapper.py",
        dataset_param: "--dataset",
        model_param: "--model",
      };
    } else {
      sourceDir = jobOutputDir(jobId);
      if (!fs.existsSync(sourceDir)) {
        return res.status(400).json({ error: `Job output artifacts not found at ${sourceDir}. The job output may have been cleaned up.` });
      }
      const outFiles = fs.readdirSync(sourceDir);
      if (!outFiles.length) {
        return res.status(400).json({ error: `Job output directory is empty. No artifacts to save.` });
      }
    }

    copyDirectoryRecursive(sourceDir, savedModelDir);
    for (const wrapper of ["train_wrapper.py", "run_wrapper.py", "model_wrapper.py"]) {
      const src = path.join(__dirname, wrapper);
      if (fs.existsSync(src)) fs.copyFileSync(src, path.join(savedModelDir, wrapper));
    }
    fs.writeFileSync(path.join(savedModelDir, "config.json"), JSON.stringify(configData, null, 2), "utf8");

    let artifactPath = "";
    let artifactHash = "";
    try {
      const { spawnSync } = require("child_process");
      const allFiles = collectFiles(savedModelDir);
      const primary = allFiles.find(f => f.endsWith(".joblib") || f.endsWith(".pkl"));
      if (primary) {
        artifactPath = path.relative(savedModelDir, primary);
        const result = spawnSync("python3", ["-c",
          `import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1],'rb');\nwhile True:\n    c=f.read(65536)\n    if not c: break\n    h.update(c)\nf.close()\nprint(h.hexdigest())`,
          primary
        ], { encoding: "utf8", timeout: 30000 });
        if (result.status === 0 && result.stdout) artifactHash = result.stdout.trim();
      }
    } catch (_) {}

    const datasetName = job.dataset || "";
    const metadata = {
      name: modelName,
      source: "trained",
      source_kind: sourceKind,
      parent_model_id: parentModelId,
      parent_model_name: parentModelName,
      original_model_id: originalModelId,
      job_id: jobId,
      source_job_id: sourceJobId,
      dataset_name: datasetName,
      created_at: new Date().toISOString(),
      artifact_hash_sha256: artifactHash,
      artifact_path: artifactPath,
    };
    fs.writeFileSync(path.join(savedModelDir, "metadata.json"), JSON.stringify(metadata, null, 2), "utf8");

    dbRun(
      `INSERT INTO models
         (name, path, created_at, source, source_kind, parent_model_id, parent_model_name,
          original_model_id, job_id, source_job_id, dataset_name, artifact_hash_sha256, artifact_path)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [modelName, savedModelDir, Date.now(), "trained", sourceKind,
       parentModelId, parentModelName, originalModelId, jobId, sourceJobId, datasetName, artifactHash, artifactPath]
    );
    const savedRow = dbGet(`SELECT * FROM models WHERE name = ?`, [modelName]);

    console.log(`[save-model] job ${jobId} → registered '${modelName}' at ${savedModelDir} (${sourceKind})`);
    return res.status(201).json({ ok: true, model: savedRow });
  } catch (e) {
    console.error(`[save-model] failed for job ${jobId}:`, e.message);
    return res.status(500).json({ error: e.message });
  }
});

app.post("/api/models/upload", (req, res) => {
  uploadModelFiles.array("files")(req, res, async (err) => {
    if (err) return res.status(400).json({ error: err.message });

    const name = String(req.body?.name || "").trim();
    const files = req.files || [];
    if (!name) return res.status(400).json({ error: "name required" });
    if (!files.length) return res.status(400).json({ error: "no files uploaded" });

    const existing = dbGet(`SELECT id FROM models WHERE name = ?`, [name]);
    if (existing) return res.status(409).json({ error: "Model name already exists" });

    const modelDir = path.join(resolveWritableModelsRoot(), safeUploadName(name));
    try {
      const detected = detectModelConfig(modelDir);
      if (!detected) return res.status(400).json({ error: "No recognised config found in uploaded files." });

      clearDeletedModelMarker(name, modelDir);
      dbRun(`INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`, [name, modelDir, Date.now()]);
      const row = dbGet(`SELECT * FROM models WHERE name = ?`, [name]);

      const folderName = safeModelFolderName(name);
      const allFiles = collectFiles(modelDir);
      for (const fullPath of allFiles) {
        const relative = path.relative(modelDir, fullPath).replace(/\\/g, "/");
        try { await minioUpload(BUCKETS.models, `${folderName}/${relative}`, fullPath); }
        catch (e) { console.error(`[minio] model upload failed for ${relative}:`, e.message); }
      }

      return res.status(201).json(row);
    } catch (e) {
      return res.status(500).json({ error: e.message });
    }
  });
});
app.post("/api/models", async (req, res) => {
  const { name, path: mpath } = req.body;
  if (!name || !mpath) return res.status(400).json({ error: "name and path required" });
  if (!fs.existsSync(mpath)) return res.status(400).json({ error: `Path does not exist: ${mpath}` });
  try {
    const detected = detectModelConfig(mpath);
    if (!detected) return res.status(400).json({ error: "No recognised config found. Use a model folder with model.json/config.json/model.py, a folder containing a .pkl/.joblib file, or a direct .pkl/.joblib path." });
  } catch (e) { return res.status(400).json({ error: e.message }); }
  try {
    clearDeletedModelMarker(name, mpath);
    dbRun(`INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`, [name, mpath, Date.now()]);
    const row = dbGet(`SELECT * FROM models WHERE name = ?`, [name]);
    const folderName = safeModelFolderName(name);
    const isPklFile = mpath.endsWith(".pkl") || mpath.endsWith(".joblib");
    const filesToUpload = isPklFile
      ? [mpath]
      : fs.readdirSync(mpath).filter(f => fs.statSync(path.join(mpath, f)).isFile()).map(f => path.join(mpath, f));
    for (const fullPath of filesToUpload) {
      const file = path.basename(fullPath);
      try { await minioUpload(BUCKETS.models, `${folderName}/${file}`, fullPath); }
      catch (e) { console.error(`[minio] model upload failed for ${file}:`, e.message); }
    }
    res.status(201).json(row);
  } catch (e) { res.status(409).json({ error: "Model name already exists" }); }
});
app.delete("/api/models/:id", (req, res) => {
  const id = parseInt(req.params.id);
  const row = dbGet(`SELECT id, name, path FROM models WHERE id = ?`, [id]);
  if (row) upsertDeletedModelMarker(row.name, row.path);
  if (row && row.path) {
    try {
      const deletedManagedPath = deleteModelFilesIfManaged(row.path);
      const deletedManagedPklCopy = deleteManagedPklCopy(row.path);
      if (deletedManagedPath || deletedManagedPklCopy) {
        console.log(`[models] Deleted managed files for model ${id}: ${row.path}`);
      } else {
        console.log(`[models] Unregistered model ${id} without deleting source files: ${row.path}`);
      }
    } catch (e) {
      console.warn(`[models] Failed to delete files for model ${id} (${row.path}): ${e.message}`);
    }
  }
  dbRun(`DELETE FROM models WHERE id = ?`, [id]);
  res.json({ ok: true });
});

app.get("/api/model-files", (req, res) => {
  const { modelPath } = req.query;
  if (!modelPath || !fs.existsSync(modelPath)) return res.json({ files: [], error: modelPath ? "Path not found" : null });
  // Path traversal protection — allow model roots and registered model paths
  const modelsRoots = modelRootCandidates({ includeMissing: true });
  modelsRoots.push(__dirname); // allow explicitly registered project-root model paths
  const registeredPaths = dbAll(`SELECT path FROM models`).map(r => r.path);
  const resolvedPath = path.resolve(modelPath);
  const withinKnownRoot = modelsRoots.some(root => resolvedPath.startsWith(path.resolve(root)))
    || registeredPaths.some(rp => resolvedPath.startsWith(path.resolve(rp)));
  if (!withinKnownRoot) return res.status(403).json({ files: [], error: "Access denied: path outside model directories" });
  try {
    const stat = fs.statSync(modelPath);
    if (stat.isFile()) return res.json({ files: [path.basename(modelPath)] });
    const files = collectFiles(modelPath)
      .map(fp => path.relative(modelPath, fp).replace(/\\/g, "/"))
      .filter(rel => !rel.split("/").some(part => part.startsWith(".")))
      .sort();
    res.json({ files });
  } catch (e) {
    res.json({ files: [], error: e.message });
  }
});

app.get("/api/model-requirements", (req, res) => {
  try {
    let modelPath = req.query.modelPath || "";
    if (req.query.modelId) {
      const row = dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(req.query.modelId)]);
      if (!row) return res.status(404).json({ valid: false, error: "Model not found" });
      modelPath = row.path;
    }
    if (!modelPath) return res.status(400).json({ valid: false, error: "modelPath or modelId required" });
    let datasetPath = req.query.datasetPath || "";
    if (req.query.datasetId) {
      const ds = dbGet(`SELECT * FROM datasets WHERE id = ?`, [parseInt(req.query.datasetId)]);
      if (!ds) return res.status(404).json({ valid: false, error: "Dataset not found" });
      datasetPath = normalizeDatasetPathForJob(ds.test_path || ds.path || "");
    }
    res.json(buildModelRequirements({
      modelPath,
      datasetPath: datasetPath ? normalizeDatasetPathForJob(datasetPath) : "",
      extraArgs: req.query.extraArgs || "",
    }));
  } catch (e) {
    res.status(500).json({ valid: false, error: e.message });
  }
});

app.get("/api/datasets", (req, res) => {
  const datasets = dbAll(`SELECT * FROM datasets ORDER BY name ASC`).map((row) => ({
    ...row,
    m5: datasetLooksLikeM5Bundle(row.path || ""),
  }));
  res.json(datasets);
});
app.get("/api/dataset-info", (req, res) => {
  const ds = dbGet(`SELECT * FROM datasets WHERE id = ?`, [parseInt(req.query.datasetId)]);
  if (!ds) return res.status(404).json({ error: "Dataset not found" });
  const isGluon = !ds.path;
  res.json({ name: ds.name, path: ds.path || null, isGluon, type: isGluon ? "gluonts" : ds.path.endsWith(".csv") ? "csv" : ds.path.endsWith(".json") ? "json" : ds.path.endsWith(".parquet") ? "parquet" : "unknown" });
});
app.post("/api/datasets/upload", (req, res) => {
  uploadDatasetFiles.array("files")(req, res, async (err) => {
    if (err) return res.status(400).json({ error: err.message });

    const name = String(req.body?.name || "").trim();
    const mode = String(req.body?.mode || "auto").trim();
    const files = req.files || [];
    if (!name) return res.status(400).json({ error: "name required" });
    if (!files.length) return res.status(400).json({ error: "no files uploaded" });

    const existing = dbGet(`SELECT id FROM datasets WHERE name = ?`, [name]);
    if (existing) return res.status(409).json({ error: "Dataset name already exists" });

    const datasetDir = path.join(DATASETS_ROOT, safeUploadName(name));
    const relativeFiles = collectFiles(datasetDir)
      .map(fp => path.relative(datasetDir, fp).replace(/\\/g, "/"))
      .filter(Boolean)
      .sort();
    const topLevelFiles = relativeFiles.filter(rel => !rel.includes("/"));
    const isSingleFile = files.length === 1 && mode !== "folder";
    const registeredPath = isSingleFile
      ? path.join(datasetDir, path.basename(files[0].originalname))
      : datasetDir;

    try {
      if (!fs.existsSync(registeredPath)) {
        return res.status(500).json({ error: `Uploaded dataset path was not created: ${registeredPath}` });
      }
      dbRun(`INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`, [name, registeredPath, Date.now()]);
      const row = dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]);
      const folderName = safeModelFolderName(name);
      for (const fullPath of collectFiles(datasetDir)) {
        const relative = path.relative(datasetDir, fullPath).replace(/\\/g, "/");
        try { await minioUpload(BUCKETS.datasets, `${folderName}/${relative}`, fullPath); }
        catch (e) { console.error(`[minio] dataset upload failed for ${relative}:`, e.message); }
      }
      let m5 = null;
      if (!isSingleFile && topLevelFiles.length === M5_REQUIRED_FILES.size) {
        try { m5 = validateM5BundlePath(datasetDir); } catch (_) {}
      }
      return res.status(201).json({ ok: true, dataset: row, files: relativeFiles, m5 });
    } catch (e) {
      return res.status(500).json({ error: e.message });
    }
  });
});
app.post("/api/datasets", async (req, res) => {
  const { name, path: dpath = "" } = req.body;
  if (!name) return res.status(400).json({ error: "name required" });
  if (name === "m5_bundle") {
    try { validateM5BundlePath(dpath); }
    catch (e) { return res.status(400).json({ error: `m5_bundle is reserved for the M5 3-file folder. ${e.message}` }); }
  }
  try {
    dbRun(`INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`, [name, dpath, Date.now()]);
    const row = dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]);
    if (dpath && fs.existsSync(dpath)) {
      const folderName = name.toLowerCase().replace(/\s+/g, "-");
      const stat = fs.statSync(dpath);
      if (stat.isDirectory()) {
        const allFiles = collectFiles(dpath);
        for (const fullPath of allFiles) {
          const relative = path.relative(dpath, fullPath).replace(/\\/g, "/");
          try { await minioUpload(BUCKETS.datasets, `${folderName}/${relative}`, fullPath); }
          catch (e) { console.error(`[minio] dataset upload failed for ${relative}:`, e.message); }
        }
      } else {
        try { await minioUpload(BUCKETS.datasets, `${folderName}/${path.basename(dpath)}`, dpath); }
        catch (e) { console.error(`[minio] dataset upload failed:`, e.message); }
      }
    }
    res.status(201).json(row);
  } catch (e) { res.status(409).json({ error: "Dataset name already exists" }); }
});
app.post("/api/datasets/upsert", (req, res) => {
  const { name, path: dpath = "" } = req.body;
  if (!name) return res.status(400).json({ error: "name required" });
  if (name === "m5_bundle") {
    try { validateM5BundlePath(dpath); }
    catch (e) { return res.status(400).json({ error: `m5_bundle is reserved for the M5 3-file folder. ${e.message}` }); }
  }
  const existing = dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]);
  if (existing) {
    dbRun(`UPDATE datasets SET path = ? WHERE id = ?`, [dpath, existing.id]);
    return res.json(dbGet(`SELECT * FROM datasets WHERE id = ?`, [existing.id]));
  }
  try {
    dbRun(`INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`, [name, dpath, Date.now()]);
    res.status(201).json(dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]));
  } catch (e) { res.status(500).json({ error: e.message }); }
});
app.delete("/api/datasets/:id", (req, res) => {
  dbRun(`DELETE FROM datasets WHERE id = ?`, [parseInt(req.params.id)]);
  res.json({ ok: true });
});
app.patch("/api/datasets/:id", (req, res) => {
  const id = parseInt(req.params.id);
  const ds = dbGet(`SELECT * FROM datasets WHERE id = ?`, [id]);
  if (!ds) return res.status(404).json({ error: "Dataset not found" });
  if (ds.name === "m5_bundle" && req.body.path !== undefined) {
    try { validateM5BundlePath(req.body.path); }
    catch (e) { return res.status(400).json({ error: `m5_bundle is reserved for the M5 3-file folder. ${e.message}` }); }
  }
  if (req.body.path      !== undefined) dbRun(`UPDATE datasets SET path=?      WHERE id=?`, [req.body.path,      id]);
  if (req.body.url       !== undefined) dbRun(`UPDATE datasets SET url=?       WHERE id=?`, [req.body.url,       id]);
  if (req.body.test_path !== undefined) dbRun(`UPDATE datasets SET test_path=? WHERE id=?`, [req.body.test_path, id]);
  res.json(dbGet(`SELECT * FROM datasets WHERE id = ?`, [id]));
});
app.get("/api/dataset-files", (req, res) => {
  const { path: dpath } = req.query;
  if (!dpath) return res.json({ files: [] });
  try {
    if (!fs.existsSync(dpath)) return res.json({ files: [], error: "Path not found" });
    const stat = fs.statSync(dpath);
    if (stat.isDirectory()) return res.json({ files: fs.readdirSync(dpath, { withFileTypes: true }).filter(e => e.isFile()).map(e => e.name).sort() });
    return res.json({ files: [path.basename(dpath)] });
  } catch (e) { return res.json({ files: [], error: e.message }); }
});

app.post("/api/pipeline", async (req, res) => {
  const { modelId, datasetId, table = "energy_consumption", gluontsName = "electricity", mode = "train" } = req.body;
  if (!modelId) return res.status(400).json({ error: "modelId required" });
  const model   = dbGet(`SELECT * FROM models   WHERE id = ?`, [modelId]);
  const dataset = datasetId ? dbGet(`SELECT * FROM datasets WHERE id = ?`, [datasetId]) : null;
  if (!model) return res.status(400).json({ error: "Model not found" });
  try {
    assertModelPreflight({ modelPath: model.path, datasetPath: dataset ? normalizeDatasetPathForJob(dataset.path || "") : "" });
  } catch (e) {
    return res.status(400).json({ error: e.message });
  }
  const conf = { model_name: model.name, dataset_name: dataset ? dataset.name : "", table, gluonts_name: gluontsName, mode };
  if (mode === "inference") {
    const active = dbGet("SELECT * FROM active_models WHERE model_name = ? AND dataset_name = ?", [model.name, conf.dataset_name]);
    if (!active || !fs.existsSync(active.bundle_path)) {
      return res.status(400).json({ error: `No trained model bundle found for dataset "${conf.dataset_name}". Please run Training first.` });
    }
  }
  try {
    const data = await triggerAirflowDag("launcher_pipeline", conf);
    const jobId = createAirflowBackedJob({
      dagId: "launcher_pipeline",
      dagRunId: data.dag_run_id,
      datasetName: dataset ? dataset.name : "",
      description: `Airflow DAG launcher_pipeline run ${data.dag_run_id}`,
    });
    res.json({ ok: true, dagRunId: data.dag_run_id, conf, jobId });
  } catch (e) {
    res.status(502).json({ error: e.message });
  }
});

app.get("/api/jobs", async (req, res) => {
  const q = (req.query.search || "").trim(), like = `%${q}%`;
  const page  = Math.max(1, parseInt(req.query.page  || "1",   10) || 1);
  const limit = Math.min(200, Math.max(1, parseInt(req.query.limit || "200", 10) || 200));
  const offset = (page - 1) * limit;
  const where  = q
    ? "WHERE model_name LIKE ? OR dataset LIKE ? OR type LIKE ? OR status LIKE ? OR EXISTS (SELECT 1 FROM models m WHERE (m.source_job_id = jobs.id OR m.job_id = jobs.id OR m.path = jobs.model_path) AND m.name LIKE ?)"
    : "";
  const params = q ? [like, like, like, like, like] : [];
  const total  = (dbGet(`SELECT COUNT(*) AS cnt FROM jobs ${where}`, params) || {}).cnt || 0;
  const jobs   = dbAll(`SELECT * FROM jobs ${where} ORDER BY started_at DESC LIMIT ? OFFSET ?`, [...params, limit, offset]);
  const syncedJobs = await Promise.all(jobs.map(j => {
    if (isAirflowBackedJob(j)) return syncAirflowBackedJob(j);
    return Promise.resolve(enrichJob({ ...j, duration_ms: procs.has(j.id) ? Date.now() - j.started_at : j.duration_ms }));
  }));
  res.json({
    jobs: syncedJobs,
    total, page, pageSize: limit, totalPages: total ? Math.ceil(total / limit) : 1,
  });
});
app.get("/api/jobs/:id", async (req, res) => {
  const id  = parseInt(req.params.id);
  const job = dbGet(`SELECT * FROM jobs WHERE id = ?`, [id]);
  if (!job) return res.status(404).json({ error: "Not found" });
  try {
    const cfg = loadModelConfig(job.model_path);
    if (cfg) { job.train_script = cfg.train_script; job.run_script = cfg.run_script; job.dataset_param = cfg.dataset_param; job.model_type = cfg.model_type; }
  } catch (_) {}
  const resolvedJob = isAirflowBackedJob(job)
    ? await syncAirflowBackedJob(job)
    : enrichJob({ ...job, duration_ms: procs.has(id) ? Date.now() - job.started_at : job.duration_ms });
  res.json(resolvedJob);
});
app.get("/api/jobs/:id/log", async (req, res) => {
  const id = parseInt(req.params.id);
  if (procs.has(id)) {
    const job = dbGet(`SELECT log_file FROM jobs WHERE id = ?`, [id]);
    if (!job?.log_file || !fs.existsSync(job.log_file)) return res.json({ log: "", size: 0 });
    try {
      const stat = fs.statSync(job.log_file), offset = Math.max(0, parseInt(req.query.offset || "0"));
      if (offset >= stat.size) return res.json({ log: "", size: stat.size });
      const buf = Buffer.alloc(stat.size - offset), fd = fs.openSync(job.log_file, "r");
      fs.readSync(fd, buf, 0, buf.length, offset); fs.closeSync(fd);
      return res.json({ log: buf.toString("utf8"), size: stat.size });
    } catch { return res.json({ log: "", size: 0 }); }
  }
  try {
    const text = await minioGetString(BUCKETS.logs, `job_${id}.log`);
    return res.json({ log: text, size: Buffer.byteLength(text, "utf8") });
  } catch (_) {
    const job = dbGet(`SELECT log_file FROM jobs WHERE id = ?`, [id]);
    if (job?.log_file && fs.existsSync(job.log_file)) {
      try { const text = fs.readFileSync(job.log_file, "utf8"); return res.json({ log: text, size: Buffer.byteLength(text, "utf8") }); } catch {}
    }
    return res.json({ log: "", size: 0 });
  }
});
// ── Cancel job endpoint ──────────────────────────────────────────────────────
app.post("/api/jobs/:id/cancel", (req, res) => {
  const jobId = parseInt(req.params.id);
  const proc = procs.get(jobId);
  if (!proc) {
    const job = dbGet("SELECT status FROM jobs WHERE id = ?", [jobId]);
    if (!job) return res.status(404).json({ error: "Job not found" });
    if (job.status !== "running") return res.json({ ok: true, message: "Job already finished" });
    dbRun("UPDATE jobs SET status=?, fail_reason=?, ended_at=? WHERE id=?", ["cancelled", "Cancelled by user", Date.now(), jobId]);
    return res.json({ ok: true });
  }
  try {
    proc.kill("SIGTERM");
    setTimeout(() => { try { proc.kill("SIGKILL"); } catch (_) {} }, 5000);
    dbRun("UPDATE jobs SET status=?, fail_reason=?, ended_at=? WHERE id=?", ["cancelled", "Cancelled by user", Date.now(), jobId]);
    procs.delete(jobId);
    res.json({ ok: true });
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});
app.get("/api/jobs/:id/progress", (req, res) => {
  const id = parseInt(req.params.id), p = progress.get(id);
  res.json(p ? { percent: p.percent, detail: p.detail, running: procs.has(id) } : { percent: 0, detail: "", running: false });
});
app.get("/api/validate", (req, res) => {
  const { modelPath } = req.query;
  if (!modelPath) return res.json({ valid: false, error: "No path" });
  try {
    const requirements = buildModelRequirements({ modelPath });
    if (!requirements.valid) return res.json({ valid: false, error: requirements.error || "No recognised config found." });
    res.json({ valid: true, config: requirements.config, requirements: requirements.requirements, preflight: requirements.preflight });
  } catch (e) { res.json({ valid: false, error: e.message }); }
});

app.get("/api/schedules", (req, res) => res.json(dbAll(
  `SELECT s.*, m.name as model_name, d.name as dataset_name FROM schedules s
   LEFT JOIN models m ON m.id=s.model_id LEFT JOIN datasets d ON d.id=s.dataset_id
   ORDER BY s.created_at DESC`
)));
app.post("/api/schedules", (req, res) => {
  const { modelId, datasetId, cronTime, extraArgs = "", trainExtraArgs = "", runExtraArgs = "" } = req.body;
  if (!modelId || !datasetId || !cronTime) return res.status(400).json({ error: "modelId, datasetId and cronTime required" });
  if (!cron.validate(cronTime)) return res.status(400).json({ error: `Invalid cron: "${cronTime}"` });
  const m = dbGet(`SELECT * FROM models WHERE id=?`, [modelId]), d = dbGet(`SELECT * FROM datasets WHERE id=?`, [datasetId]);
  if (!m) return res.status(400).json({ error: "Model not found" });
  if (!d) return res.status(400).json({ error: "Dataset not found" });
  const id = dbInsert(
    `INSERT INTO schedules (model_id, dataset_id, cron_time, extra_args, train_extra_args, run_extra_args, enabled, created_at) VALUES (?,?,?,?,?,?,1,?)`,
    [modelId, datasetId, cronTime, extraArgs, trainExtraArgs, runExtraArgs, Date.now()]
  );
  const row = dbGet(
    `SELECT s.*, m.name as model_name, d.name as dataset_name FROM schedules s
     LEFT JOIN models m ON m.id=s.model_id LEFT JOIN datasets d ON d.id=s.dataset_id WHERE s.id=?`, [id]
  );
  registerSchedule(row);
  res.status(201).json(row);
});
app.patch("/api/schedules/:id", (req, res) => {
  const id = parseInt(req.params.id), row = dbGet(`SELECT * FROM schedules WHERE id=?`, [id]);
  if (!row) return res.status(404).json({ error: "Not found" });
  const enabled  = req.body.enabled !== undefined ? (req.body.enabled ? 1 : 0) : row.enabled;
  const cronTime = req.body.cronTime || row.cron_time;
  if (!cron.validate(cronTime)) return res.status(400).json({ error: `Invalid cron: "${cronTime}"` });
  dbRun(`UPDATE schedules SET enabled=?, cron_time=? WHERE id=?`, [enabled, cronTime, id]);
  const updated = dbGet(
    `SELECT s.*, m.name as model_name, d.name as dataset_name FROM schedules s
     LEFT JOIN models m ON m.id=s.model_id LEFT JOIN datasets d ON d.id=s.dataset_id WHERE s.id=?`, [id]
  );
  registerSchedule(updated);
  res.json(updated);
});
app.delete("/api/schedules/:id", (req, res) => {
  const id = parseInt(req.params.id);
  if (cronTasks.has(id)) { cronTasks.get(id).stop(); cronTasks.delete(id); }
  dbRun(`DELETE FROM schedules WHERE id=?`, [id]);
  res.json({ ok: true });
});
app.post("/api/schedules/:id/run", async (req, res) => {
  const id = parseInt(req.params.id), row = dbGet(`SELECT * FROM schedules WHERE id=?`, [id]);
  if (!row) return res.status(404).json({ error: "Not found" });
  res.json({ ok: true, message: "Pipeline triggered" });
  dbRun(`UPDATE schedules SET last_run=?, last_status='running' WHERE id=?`, [Date.now(), id]);
  runScheduledPipeline(row.model_id, row.dataset_id, row.extra_args || "", row.train_extra_args || "", row.run_extra_args || "")
    .then(() => dbRun(`UPDATE schedules SET last_status='done' WHERE id=?`, [id]))
    .catch(e => { console.error(`[scheduler] error:`, e.message); dbRun(`UPDATE schedules SET last_status='failed' WHERE id=?`, [id]); });
});
app.post("/api/schedule/run", async (req, res) => {
  const { modelId, datasetId } = req.body;
  if (!modelId || !datasetId) return res.status(400).json({ error: "modelId and datasetId required" });
  res.json({ ok: true, message: "Pipeline started" });
  runScheduledPipeline(parseInt(modelId), parseInt(datasetId)).catch(e => console.error(`[scheduler] error:`, e.message));
});

app.get("/api/accuracy", (req, res) => res.json(dbAll(
  `SELECT * FROM accuracy ORDER BY recorded_at DESC LIMIT 200`
).map(resolveAccuracyDisplayRow)));
app.get("/api/accuracy/model/:modelName", (req, res) => res.json(dbAll(
  `SELECT * FROM accuracy WHERE model_name = ? ORDER BY recorded_at DESC LIMIT 100`, [req.params.modelName]
).map(resolveAccuracyDisplayRow)));
app.get("/api/accuracy/all", (req, res) => res.json(dbAll(
  `SELECT * FROM accuracy ORDER BY recorded_at DESC LIMIT 200`
).map(resolveAccuracyDisplayRow)));
app.post("/api/accuracy", (req, res) => {
  const { model_name, dataset_name, smape, wape, rmse, job_id, train_job_id } = req.body;
  if (!model_name || !dataset_name) return res.status(400).json({ error: "model_name and dataset_name required" });
  const insertedId = dbInsert(
    `INSERT INTO accuracy (model_name, dataset_name, smape, wape, rmse, job_id, train_job_id, recorded_at) VALUES (?,?,?,?,?,?,?,?)`,
    [model_name, dataset_name, smape ?? null, wape ?? null, rmse ?? null, job_id, train_job_id ?? null, Date.now()]
  );
  res.json({ ok: true, id: insertedId });
});

app.delete('/api/accuracy/:id', (req, res) => {
  dbRun(`DELETE FROM accuracy WHERE id = ?`, [parseInt(req.params.id)]);
  res.json({ ok: true });
});

app.get("/api/pick-folder", (req, res) => {
  let cmd;
  if (process.platform === "win32") cmd = `powershell -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; if ($d.ShowDialog() -eq 'OK') { $d.SelectedPath }"`;
  else if (process.platform === "darwin") cmd = `osascript -e 'POSIX path of (choose folder)'`;
  else cmd = `zenity --file-selection --directory`;
  exec(cmd, (err, stdout) => res.json(err || !stdout.trim() ? { cancelled: true } : { path: stdout.trim() }));
});
app.get("/api/pick-file", (req, res) => {
  let cmd;
  if (process.platform === "win32") cmd = `powershell -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; if ($d.ShowDialog() -eq 'OK') { $d.FileName }"`;
  else if (process.platform === "darwin") cmd = `osascript -e 'POSIX path of (choose file)'`;
  else cmd = `zenity --file-selection`;
  exec(cmd, (err, stdout) => res.json(err || !stdout.trim() ? { cancelled: true } : { path: stdout.trim() }));
});

app.post("/api/train", async (req, res) => {
  try {
    let modelPath, modelName, datasetName = "", datasetPath = "";
    if (req.body.modelId) {
      const m = dbGet(`SELECT * FROM models WHERE id = ?`, [req.body.modelId]);
      if (!m) return res.status(400).json({ error: "Model not found" });
      modelPath = m.path; modelName = m.name;
    } else {
      modelPath = req.body.modelPath;
      if (!modelPath) return res.status(400).json({ error: "modelId or modelPath required" });
    }
    if (req.body.datasetId) {
      const d = dbGet(`SELECT * FROM datasets WHERE id = ?`, [req.body.datasetId]);
      if (!d) return res.status(400).json({ error: "Dataset not found" });
      datasetName = d.name;
      datasetPath = normalizeDatasetPathForJob(d.path || "");
    } else if (req.body.datasetPath) {
      const filename = path.basename(req.body.datasetPath.replace(/\\/g, "/"));
      datasetPath = normalizeDatasetPathForJob(req.body.datasetPath);
      datasetName = path.parse(filename).name;
    } else {
      return res.status(400).json({ error: "A dataset must be selected for training. Please select or upload a dataset." });
    }
    assertGenericDatasetFile(datasetPath, "training");
    const cfg = loadModelConfig(modelPath);
    if (!cfg) return res.status(400).json({ error: "No recognised model config found" });
    if (!modelName) modelName = cfg.name;
    const scriptDir = cfg._folder || modelPath;
    const jobCwd = cfg._cwd || scriptDir;
    const runtimeModelPath = cfg._cwd || modelPath;
    const scriptPath = path.join(scriptDir, cfg.train_script);
    if (!fs.existsSync(scriptPath)) return res.status(400).json({ error: "train_script not found" });
    const extraArgs = req.body.extraArgs || "";
    const args = ["--dataset", datasetName];
    if (datasetPath) args.push("--dataset_path", datasetPath);
    if (cfg.model_param) args.push(cfg.model_param, cfg._runtimeModelValue || cfg._pklFile || modelPath);
    args.push(...inferTrainArgsFromCsv(datasetPath, args));
    if (extraArgs.trim()) args.push(...extraArgs.trim().split(/\s+/));
    if (!cfg.model_param) {
      const sanitizedArgs = stripArgWithValue(args, ["--model", "--model_path"]);
      args.length = 0;
      args.push(...sanitizedArgs);
    }
    assertModelPreflight({ modelPath, datasetPath, extraArgs }, args);
    const jobId = await startJob("train", scriptPath, args, jobCwd, { modelName, modelPath: runtimeModelPath, dataset: datasetName, extraArgs });
    res.status(202).json({ ok: true, jobId });
  } catch (e) { res.status(400).json({ error: e.message }); }
});

app.post("/api/run", async (req, res) => {
  try {
    let modelPath, modelName, datasetName = "", datasetPath = "";
    if (req.body.modelId) {
      const m = dbGet(`SELECT * FROM models WHERE id = ?`, [req.body.modelId]);
      if (!m) return res.status(400).json({ error: "Model not found" });
      modelPath = m.path; modelName = m.name;
    } else {
      modelPath = req.body.modelPath;
      if (!modelPath) return res.status(400).json({ error: "modelId or modelPath required" });
    }
    if (req.body.datasetId) {
      const d = dbGet(`SELECT * FROM datasets WHERE id = ?`, [req.body.datasetId]);
      if (!d) return res.status(400).json({ error: "Dataset not found" });
      datasetName = d.name;
      datasetPath = normalizeDatasetPathForJob(d.test_path || d.path || "");
    } else if (req.body.datasetPath) {
      const filename = path.basename(req.body.datasetPath.replace(/\\/g, "/"));
      datasetPath = normalizeDatasetPathForJob(req.body.datasetPath);
      datasetName = path.parse(filename).name;
    }
    assertGenericDatasetFile(datasetPath, "run");
    const cfg = loadModelConfig(modelPath);
    if (!cfg) return res.status(400).json({ error: "No recognised model config found" });
    if (!modelName) modelName = cfg.name;
    const scriptDir = cfg._folder || modelPath;
    const jobCwd = cfg._cwd || scriptDir;
    const runtimeModelPath = cfg._cwd || modelPath;
    const scriptPath = path.join(scriptDir, cfg.run_script);
    if (!fs.existsSync(scriptPath)) return res.status(400).json({ error: "run_script not found" });
    const extraArgs = req.body.extraArgs || "";
    const args = ["--dataset", datasetName || "unknown"];
    if (datasetPath) args.push("--dataset_path", datasetPath);
    let modelToLoad = cfg._runtimeModelValue || cfg._pklFile || modelPath;
    if (cfg.model_type !== "pkl" && datasetName) {
      const sanitized = path.join(modelPath, "experiments", "finetuned", safeDatasetDirName(datasetName));
      const raw       = path.join(modelPath, "experiments", "finetuned", datasetName);
      let foundFinetuned = false;
      for (const candidate of [sanitized, raw]) {
        if (fs.existsSync(candidate)) {
          console.log(`[launcher] using local finetuned model for dataset="${datasetName}": ${candidate}`);
          modelToLoad = candidate; foundFinetuned = true; break;
        }
      }
      if (!foundFinetuned) {
        modelToLoad = modelPath;
        console.log(`[launcher] no local finetuned model yet for dataset="${datasetName}"; MinIO sync will attempt to populate ${sanitized}`);
      }
    }
    if (cfg.model_param) args.push(cfg.model_param, modelToLoad);
    else args.push("--model", modelToLoad);
    if (cfg.model_type === "lag_llama" && datasetName) {
      const ftDir = path.join(modelPath, "experiments", "finetuned", safeDatasetDirName(datasetName));
      if (fs.existsSync(ftDir) && fs.readdirSync(ftDir).length > 0) args.push("--finetuned");
    }
    if (extraArgs.trim()) args.push(...extraArgs.trim().split(/\s+/));
    // Inject explicit --model-bundle-path for decoupled inference resolution
    if (datasetName) {
      let bundlePath = null;
      // Check active_models DB first
      const activeRow = dbGet(
        "SELECT bundle_path FROM active_models WHERE model_name = ? AND dataset_name = ?",
        [modelName, datasetName]
      );
      if (activeRow?.bundle_path && fs.existsSync(activeRow.bundle_path)) {
        bundlePath = activeRow.bundle_path;
        console.log(`[launcher] injecting --model-bundle-path from active_models DB: ${bundlePath}`);
      } else {
        // Fallback: check for active_model.json on the filesystem
        const activeJson = path.join(
          jobCwd, "experiments", "finetuned",
          safeDatasetDirName(datasetName), "active_model.json"
        );
        if (fs.existsSync(activeJson)) {
          bundlePath = activeJson;
          console.log(`[launcher] injecting --model-bundle-path from active_model.json: ${bundlePath}`);
        }
      }
      if (bundlePath) {
        args.push("--model-bundle-path", bundlePath);
      }
    }
    assertModelPreflight({ modelPath, datasetPath, extraArgs }, args);
    const jobId = await startJob("run", scriptPath, args, jobCwd, { modelName, modelPath: runtimeModelPath, dataset: datasetName, extraArgs });
    res.status(202).json({ ok: true, jobId });
  } catch (e) { res.status(400).json({ error: e.message }); }
});

app.post("/api/jobs/:id/forecast.png", express.raw({ type: "image/png", limit: "10mb" }), async (req, res) => {
  const id = req.params.id;
  try {
    const objectName = `job_${id}/forecast.png`;
    await minioClient.putObject(BUCKETS.outputs, objectName, req.body, req.body.length, { "Content-Type": "image/png" });
    res.json({ ok: true });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get("/api/jobs/:id/forecast.png", async (req, res) => {
  const id = parseInt(req.params.id), job = dbGet(`SELECT model_path, started_at FROM jobs WHERE id = ?`, [id]);
  if (!job) return res.status(404).end();
  try {
    const stream = await minioClient.getObject(BUCKETS.outputs, `job_${id}/forecast.png`);
    res.setHeader("Content-Type", "image/png"); res.setHeader("Cache-Control", "no-store");
    return stream.pipe(res);
  } catch (_) {}
  const file = findForecastImage(id, job.model_path, job.started_at);
  if (!file) return res.status(404).end();
  res.setHeader("Content-Type", "image/png"); res.setHeader("Cache-Control", "no-store");
  fs.createReadStream(file).pipe(res);
});

const PY_PREVIEW = path.join(__dirname, "_dataset_preview.py");
app.get("/api/dataset-preview", (req, res) => {
  const id = parseInt(req.query.datasetId), limit = Math.min(200, Math.max(1, parseInt(req.query.limit || "20")));
  const ds = dbGet(`SELECT * FROM datasets WHERE id = ?`, [id]);
  if (!ds) return res.status(404).json({ error: "Dataset not found" });
  if (!fs.existsSync(PY_PREVIEW)) return res.status(500).json({ error: `_dataset_preview.py missing` });
  const python = process.platform === "win32" ? "python" : "python3";
  const child  = spawn(python, [PY_PREVIEW, ds.name, ds.path || "", String(limit)], { env: { ...process.env, PYTHONIOENCODING: "utf-8" } });
  let out = "", err = "";
  child.stdout.on("data", d => out += d.toString());
  child.stderr.on("data", d => err += d.toString());
  child.on("close", code => {
    if (code !== 0) return res.status(500).json({ error: (err || `exit ${code}`).trim() });
    try { res.json(JSON.parse(out)); } catch (e) { res.status(500).json({ error: "Bad preview output", raw: out.slice(0, 500) }); }
  });
  child.on("error", e => res.status(500).json({ error: e.message }));
});

app.get("/api/model-readme", (req, res) => {
  const { modelPath } = req.query;
  if (!modelPath) return res.json({ readme: null });
  const candidates = ["README.md", "readme.md", "README.txt"];
  for (const f of candidates) {
    const fp = path.join(modelPath, f);
    if (fs.existsSync(fp)) { try { return res.json({ readme: fs.readFileSync(fp, "utf8") }); } catch (_) {} }
  }
  res.json({ readme: null });
});

// ── M5 Airflow orchestration endpoints ─────────────────────────────────────────

app.post("/api/m5/trigger", async (req, res) => {
  try {
    const conf = { ...(req.body.conf || {}) };
    if (req.body.datasetId) {
      const ds = dbGet(`SELECT * FROM datasets WHERE id = ?`, [parseInt(req.body.datasetId)]);
      if (!ds) return res.status(404).json({ error: "Dataset not found" });
      validateM5BundlePath(ds.path);
      conf.bundle_dir = ds.path;
      conf.dataset_name = ds.name;
    } else if (req.body.bundlePath || req.body.bundle_dir) {
      const validated = validateM5BundlePath(req.body.bundlePath || req.body.bundle_dir);
      conf.bundle_dir = validated.path;
    } else if (!conf.bundle_dir) {
      return res.status(400).json({ error: "datasetId, bundlePath, or conf.bundle_dir required" });
    }
    if (req.body.conf?.mode) conf.mode = req.body.conf.mode;
    if (!conf.mode) conf.mode = "train";
    const dagId = conf.mode === "inference" ? M5_INFERENCE_DAG_ID : M5_TRAIN_DAG_ID;
    if (conf.mode === "inference") {
      const stateFile = m5StatePath();
      if (!fs.existsSync(stateFile)) {
        return res.status(400).json({ error: "No trained M5 model found. Please run Training first." });
      }
    }
    conf.run_id = String(req.body.runId || conf.run_id || `m5_${Date.now()}`);
    if (req.body.modelType && !conf.model_type) conf.model_type = req.body.modelType;
    if (req.body.version && !conf.version) conf.version = req.body.version;
    if (req.body.maxTrainRows && !conf.max_train_rows) conf.max_train_rows = String(req.body.maxTrainRows);
    
    const displayModelName = req.body.modelName || conf.model_name || conf.modelName || dagId;
    
    const data = await triggerAirflowDag(dagId, conf);
    const jobId = dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, fail_reason, started_at)
       VALUES (?,?,?,?,?,'running',?,?)`,
      [
        "pipeline",
        displayModelName,
        `airflow://${dagId}`,
        conf.dataset_name || "m5_bundle",
        JSON.stringify({ dag_id: dagId, dag_run_id: data.dag_run_id, conf }),
        `Airflow DAG ${dagId} run ${data.dag_run_id}`,
        Date.now(),
      ]
    );
    res.json({ ok: true, dag_id: dagId, dag_run_id: data.dag_run_id, conf, jobId });
  } catch (e) {
    res.status(502).json({ error: e.message });
  }
});

app.get("/api/m5/status", (req, res) => {
  try {
    const stateFile = m5StatePath(req.query.modelsDir || "");
    const state = fs.existsSync(stateFile) ? JSON.parse(fs.readFileSync(stateFile, "utf8")) : null;
    res.json({
      ok: true,
      train_dag_id: M5_TRAIN_DAG_ID,
      inference_dag_id: M5_INFERENCE_DAG_ID,
      rollback_dag_id: M5_ROLLBACK_DAG_ID,
      state_file: stateFile,
      promoted: !!state?.active_version,
      state,
    });
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

app.post("/api/m5/rollback", async (req, res) => {
  try {
    const conf = { ...(req.body.conf || {}) };
    if (req.body.version && !conf.version) conf.version = String(req.body.version);
    if (req.body.modelsDir && !conf.models_dir) conf.models_dir = String(req.body.modelsDir);
    conf.run_id = String(req.body.runId || conf.run_id || `m5_rollback_${Date.now()}`);
    const data = await triggerAirflowDag(M5_ROLLBACK_DAG_ID, conf);
    res.json({ ok: true, dag_id: M5_ROLLBACK_DAG_ID, dag_run_id: data.dag_run_id, conf });
  } catch (e) {
    res.status(502).json({ error: e.message });
  }
});

// ── Airflow endpoints ───────────────────────────────────────────────────────────

app.get("/api/airflow/dags", async (req, res) => {
  try {
    const [airflowRes, runsRes] = await Promise.all([
      airflowFetch("/dags?limit=100"),
      airflowFetch("/dags/~/dagRuns?limit=200&order_by=-start_date").catch(() => ({ dag_runs: [] })),
    ]);

    const localDags = dbAll(`SELECT * FROM dag_registry`);
    const localMap  = Object.fromEntries(localDags.map(d => [d.dag_id, d]));
    const dagCfg    = readDagConfig();
    const latestRun = {};
    for (const run of (runsRes.dag_runs || [])) {
      if (!latestRun[run.dag_id]) latestRun[run.dag_id] = run;
    }

    const enrichDag = (d, local, latest) => {
      const cfgEntry    = dagCfg[d.dag_id] || null;
      const isHardcoded = local ? !!local.is_hardcoded : isSystemDagId(d.dag_id);
      const hasFile     = dagFilePaths(d.dag_id).some(fp => fs.existsSync(fp));
      const cron = cfgEntry?.schedule || local?.cron
        || (typeof d.schedule_interval === "object" ? d.schedule_interval?.value : d.schedule_interval)
        || d.timetable_description || "";
      return {
        dag_id:          d.dag_id,
        is_paused:       d.is_paused ?? true,
        is_hardcoded:    isHardcoded,
        is_orphan:       !isHardcoded && !hasFile,
        description:     cfgEntry?.description || local?.description || d.description || "",
        model_name:      local?.model_name   || "",
        dataset_name:    local?.dataset_name || "",
        cron,
        created_at:      local?.created_at || 0,
        last_run_state:  latest?.state      || null,
        last_run_start:  latest?.start_date || null,
        last_run_end:    latest?.end_date   || null,
        last_dag_run_id: latest?.dag_run_id || null,
      };
    };

    const seen = new Set(), dags = [];
    for (const d of (airflowRes.dags || [])) {
      const local = localMap[d.dag_id] || null;
      const isHardcoded = local ? !!local.is_hardcoded : isSystemDagId(d.dag_id);
      if (isHardcoded) { seen.add(d.dag_id); dags.push(enrichDag(d, local, latestRun[d.dag_id] || null)); continue; }
      if (local || dagFilePaths(d.dag_id).some(fp => fs.existsSync(fp))) {
        seen.add(d.dag_id); dags.push(enrichDag(d, local, latestRun[d.dag_id] || null));
      }
    }
    for (const local of localDags) {
      if (local.is_hardcoded || seen.has(local.dag_id)) continue;
      seen.add(local.dag_id);
      dags.push(enrichDag(
        { dag_id: local.dag_id, is_paused: true, description: local.description || "" },
        local, latestRun[local.dag_id] || null,
      ));
    }
    res.json(dags);
  } catch (e) {
    console.error("[airflow] GET /dags failed:", e.message);
    res.status(502).json({ error: e.message });
  }
});

app.post("/api/airflow/dags", async (req, res) => {
  const { modelId, datasetId, cron, description = "", istHour, istMinute, istAmpm, istDays } = req.body;
  if (!modelId || !datasetId || !cron) return res.status(400).json({ error: "modelId, datasetId, and cron required" });
  if (cron.trim().split(/\s+/).length !== 5) return res.status(400).json({ error: "Invalid cron — must have 5 parts e.g. 0 8 * * *" });

  const model   = dbGet(`SELECT * FROM models   WHERE id = ?`, [modelId]);
  const dataset = dbGet(`SELECT * FROM datasets WHERE id = ?`, [datasetId]);
  if (!model)   return res.status(400).json({ error: "Model not found" });
  if (!dataset) return res.status(400).json({ error: "Dataset not found" });

  const modelSeg   = safeDagSegment(model.name);
  const datasetSeg = safeDagSegment(dataset.name);
  let dagId        = `launcher_${modelSeg}_${datasetSeg}`;
  const existing   = dbGet(`SELECT id FROM dag_registry WHERE dag_id = ?`, [dagId]);
  if (existing) dagId = `${dagId}_${Date.now().toString(36)}`;

  let firstRun;
  try {
    firstRun = (istHour != null && istAmpm != null && istDays != null)
      ? firstRunUtcFromIst(istHour, istMinute ?? 0, istAmpm, istDays)
      : nextCronUtcDate(cron);
    writeDagFile({
      dagId,
      modelName: model.name,
      datasetName: dataset.name,
      datasetPath: normalizeDatasetPathForJob(dataset.path || ""),
      cron,
      createdAt: new Date().toISOString(),
    });
  } catch (e) { return res.status(500).json({ error: e.message }); }

  dbInsert(
    `INSERT INTO dag_registry (dag_id, model_id, dataset_id, model_name, dataset_name, cron, is_hardcoded, description, created_at)
     VALUES (?,?,?,?,?,?,0,?,?)`,
    [dagId, modelId, datasetId, model.name, dataset.name, cron, description, Date.now()]
  );

  try { await triggerAirflowDagRescan(dagId); }
  catch (e) { console.warn(`[dag] reserialize after create ${dagId}: ${e.message}`); }

  const firstRunIst = firstRun.toLocaleString("en-IN", { timeZone: "Asia/Kolkata" });
  const minsUntil   = Math.round((firstRun.getTime() - Date.now()) / 60000);
  res.status(201).json({
    ok: true, dag_id: dagId, model_name: model.name, dataset_name: dataset.name, cron,
    first_run_at: firstRun.toISOString(),
    note: minsUntil <= 0
      ? `DAG created — next scheduled run ${firstRunIst} IST.`
      : `DAG created — next run ${firstRunIst} IST (in ~${minsUntil} min).`,
  });
});

app.patch("/api/airflow/dags/:dagId/schedule", async (req, res) => {
  const { dagId } = req.params;
  const { cron }  = req.body;
  if (!cron) return res.status(400).json({ error: "cron required" });
  if (cron.trim().split(/\s+/).length !== 5) return res.status(400).json({ error: "Invalid cron — must have 5 parts e.g. 0 8 * * *" });

  const local = dbGet(`SELECT * FROM dag_registry WHERE dag_id = ?`, [dagId]);
  if (!local || local.is_hardcoded) {
    const cfg = readDagConfig();
    if (!cfg[dagId]) cfg[dagId] = {};
    cfg[dagId].schedule = cron;
    try { writeDagConfig(cfg); } catch (e) { return res.status(500).json({ error: `dag_config.json write failed: ${e.message}` }); }
    const candidates = dagFilePaths(dagId);
    let patched = false;
    for (const fp of candidates) {
      if (fs.existsSync(fp)) {
        try {
          let src = fs.readFileSync(fp, "utf8");
          src = src.replace(/(schedule_interval\s*=\s*)[^\n,]*/, `$1"${cron}"`);
          writeFileAtomic(fp, src);
          patched = true;
        } catch (e) { console.warn(`[dag] could not patch file ${fp}: ${e.message}`); }
        break;
      }
    }
    if (local) dbRun(`UPDATE dag_registry SET cron = ? WHERE dag_id = ?`, [cron, dagId]);
    if (patched) triggerAirflowDagRescan(dagId);
    return res.json({ ok: true, dag_id: dagId, cron, patched_file: patched });
  }

  const datasetPath = dbGet(`SELECT path FROM datasets WHERE id = ?`, [local.dataset_id])?.path || "";
  try {
    writeDagFile({ dagId, modelName: local.model_name, datasetName: local.dataset_name, datasetPath, cron, createdAt: new Date(local.created_at).toISOString() });
    triggerAirflowDagRescan(dagId);
    dbRun(`UPDATE dag_registry SET cron = ? WHERE dag_id = ?`, [cron, dagId]);
    res.json({ ok: true, dag_id: dagId, cron, note: "DAG file rewritten — Airflow is syncing in the background." });
  } catch (e) { res.status(500).json({ error: e.message }); }
});

app.post("/api/airflow/dags/:dagId/trigger", async (req, res) => {
  const { dagId } = req.params;
  try {
    const dag = await airflowFetch(`/dags/${encodeURIComponent(dagId)}`);
    if (dag.is_paused) {
      await airflowFetch(`/dags/${encodeURIComponent(dagId)}`, { method: "PATCH", body: JSON.stringify({ is_paused: false }) });
    }
    const data = await airflowFetch(`/dags/${encodeURIComponent(dagId)}/dagRuns`, { method: "POST", body: JSON.stringify({ conf: req.body.conf || {} }) });
    res.json({ ok: true, dag_run_id: data.dag_run_id, dag_id: dagId });
  } catch (e) { res.status(502).json({ error: e.message }); }
});

app.patch("/api/airflow/dags/:dagId/pause", async (req, res) => {
  const { dagId } = req.params, { paused } = req.body;
  try {
    await airflowFetch(`/dags/${encodeURIComponent(dagId)}`, { method: "PATCH", body: JSON.stringify({ is_paused: !!paused }) });
    res.json({ ok: true, dag_id: dagId, paused: !!paused });
  } catch (e) { res.status(502).json({ error: e.message }); }
});

app.delete("/api/airflow/dags/:dagId", async (req, res) => {
  const { dagId } = req.params;
  const local = dbGet(`SELECT * FROM dag_registry WHERE dag_id = ?`, [dagId]);
  if (local?.is_hardcoded || (!local && isSystemDagId(dagId))) return res.status(403).json({ error: "Cannot delete a system DAG" });
  let hadFile = false;
  try { hadFile = deleteDagFiles(dagId); } catch (e) { return res.status(500).json({ error: `Could not delete DAG file: ${e.message}` }); }
  if (!local && !hadFile) {
    await deleteDagFromAirflow(dagId);
    triggerAirflowDagRescan(dagId);
    return res.status(404).json({ error: "DAG not found" });
  }
  removeDagConfigEntry(dagId);
  if (local) dbRun(`DELETE FROM dag_registry WHERE dag_id = ?`, [dagId]);
  try { await deleteDagFromAirflow(dagId); } catch (e) { console.warn(`[dag] Airflow cleanup ${dagId}: ${e.message}`); }
  triggerAirflowDagRescan(dagId);
  res.json({ ok: true, dag_id: dagId, file_deleted: hadFile });
});

app.get("/api/airflow/dags/:dagId/runs", async (req, res) => {
  const { dagId } = req.params;
  try {
    const data = await airflowFetch(`/dags/${encodeURIComponent(dagId)}/dagRuns?limit=20&order_by=-start_date`);
    res.json(data.dag_runs || []);
  } catch (e) { res.status(502).json({ error: e.message }); }
});

app.get('/api/airflow/registry', (req, res) => res.json(dbAll(`SELECT * FROM dag_registry ORDER BY created_at DESC`)));

// ── Model Publishing ────────────────────────────────────────────────────────────

function nextVersionTag(currentLatest) {
  if (!currentLatest) return "v1";
  const m = currentLatest.match(/^v(\d+)(?:\.(\d+))?$/);
  if (!m) return "v1";
  const major = parseInt(m[1]);
  const minor  = m[2] !== undefined ? parseInt(m[2]) : 0;
  return `v${major}.${minor + 1}`;
}

async function readModelMeta(folderName) {
  try {
    const raw = await minioGetString(BUCKETS.models, `${folderName}/meta.json`);
    return JSON.parse(raw);
  } catch (_) { return { latest: null, versions: [] }; }
}

function normalizePublishedVersionTag(input) {
  const tag = String(input || "").trim();
  if (!tag || tag.includes("/") || tag.includes("\\") || tag === "." || tag === "..") return null;
  return tag;
}

function decodeWildcardPath(input) {
  const raw = String(input || "");
  try { return decodeURIComponent(raw); } catch (_) { return null; }
}

function validatePublishedRelativePath(input) {
  const decoded = decodeWildcardPath(input);
  if (decoded == null) return { ok: false, status: 400, error: "Invalid file path" };
  const slashNormalized = decoded.replace(/\\/g, "/").replace(/^\/+/, "");
  if (!slashNormalized) return { ok: false, status: 400, error: "File path is required" };
  if (slashNormalized === "finetuned" || slashNormalized.startsWith("finetuned/")) {
    return { ok: false, status: 404, error: "File not found" };
  }
  const relative = safeRelativePath(slashNormalized);
  if (!relative) return { ok: false, status: 400, error: "Invalid file path" };
  const normalized = path.posix.normalize(relative);
  if (normalized !== relative || normalized.startsWith("../") || normalized === ".." || normalized.startsWith("/")) {
    return { ok: false, status: 400, error: "Invalid file path" };
  }
  return { ok: true, relativePath: normalized };
}

function buildPublishedVersionFilePath(modelId, tag, relativePath) {
  const encodedRelative = String(relativePath || "")
    .split("/")
    .map(part => encodeURIComponent(part))
    .join("/");
  return `/api/models/${encodeURIComponent(String(modelId))}/versions/${encodeURIComponent(tag)}/files/${encodedRelative}`;
}

function buildPublishedVersionFileUrl(req, modelId, tag, relativePath) {
  const relativeUrl = buildPublishedVersionFilePath(modelId, tag, relativePath);
  const forwardedProto = req.get && req.get("x-forwarded-proto");
  const protocol = (forwardedProto ? forwardedProto.split(",")[0].trim() : req.protocol) || "http";
  const host = req.get ? req.get("host") : "";
  return host ? `${protocol}://${host}${relativeUrl}` : relativeUrl;
}

function publishedFileContentType(filePath) {
  switch (path.extname(filePath).toLowerCase()) {
    case ".json": return "application/json; charset=utf-8";
    case ".txt":
    case ".md":
    case ".py":
    case ".sh":
    case ".yaml":
    case ".yml":
    case ".toml":
    case ".cfg":
    case ".ini":
      return "text/plain; charset=utf-8";
    case ".png": return "image/png";
    case ".jpg":
    case ".jpeg": return "image/jpeg";
    case ".csv": return "text/csv; charset=utf-8";
    case ".joblib":
    case ".pkl":
    case ".pt":
    case ".pth":
    case ".ckpt":
    case ".bin":
    case ".safetensors":
      return "application/octet-stream";
    default:
      return "application/octet-stream";
  }
}

function isMissingMinioObjectError(error) {
  return !!error && (
    error.code === "NoSuchKey" ||
    error.code === "NoSuchObject" ||
    error.code === "NotFound" ||
    error.statusCode === 404
  );
}

async function listPublishedVersionFiles(req, modelId, folderName, versionTag, listObjects = minioListObjects) {
  const prefix = `${folderName}/${versionTag}/`;
  try {
    let objects = await listObjects(BUCKETS.models, prefix);
    objects = objects.filter(o => !o.name.includes("/finetuned/"));
    return objects.map(obj => {
      const relativePath = obj.name.replace(prefix, "");
      return {
        name: relativePath,
        size: obj.size,
        url: buildPublishedVersionFileUrl(req, modelId, versionTag, relativePath),
      };
    });
  } catch (_) {
    return [];
  }
}

async function streamPublishedVersionFile(res, folderName, tag, relativePath, client = minioClient) {
  const objectKey = `${folderName}/${tag}/${relativePath}`;
  try {
    const stat = await client.statObject(BUCKETS.models, objectKey);
    const stream = await client.getObject(BUCKETS.models, objectKey);
    res.setHeader("Content-Type", publishedFileContentType(relativePath));
    res.setHeader("Content-Disposition", `attachment; filename="${path.basename(relativePath).replace(/"/g, "")}"`);
    if (stat && typeof stat.size === "number") res.setHeader("Content-Length", String(stat.size));
    stream.on("error", (e) => {
      console.error(`[download] stream error for ${objectKey}:`, e.message);
      if (!res.headersSent) res.status(500).json({ error: "Failed to read file" });
      else res.destroy(e);
    });
    stream.pipe(res);
    return true;
  } catch (e) {
    if (isMissingMinioObjectError(e)) {
      res.status(404).json({ error: "File not found" });
      return false;
    }
    console.error(`[download] object fetch error for ${objectKey}:`, e.message);
    res.status(500).json({ error: "Failed to download file" });
    return false;
  }
}

app.post("/api/models/:id/publish", async (req, res) => {
  const id    = parseInt(req.params.id);
  const model = dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
  if (!model) return res.status(404).json({ error: "Model not found" });

  const { tag: requestedTag, notes = "", jobId } = req.body || {};
  const folderName = safeModelFolderName(model.name);
  const meta = await readModelMeta(folderName);
  const tag  = requestedTag && requestedTag.trim() ? requestedTag.trim() : nextVersionTag(meta.latest);

  if ((meta.versions || []).some(v => v.tag === tag)) return res.status(409).json({ error: `Version "${tag}" already exists.` });
  if (!fs.existsSync(model.path)) return res.status(400).json({ error: "Model folder not found on disk" });

  const PUBLISH_ALLOW_EXTS = ['.py','.json','.yaml','.yml','.txt','.md','.safetensors','.pt','.pth','.ckpt','.bin','.sh','.toml','.cfg','.ini','.pkl','.joblib'];
  const allFiles = collectFiles(model.path).filter(f => {
    const relative = path.relative(model.path, f).replace(/\\/g, '/');
    const ext = path.extname(f).toLowerCase();
    if (relative.split('/').some(part => part.startsWith('.'))) return false;
    if (['experiments','pycache','node_modules','wandb','lightning_logs','outputs','data','logs'].some(d => relative.startsWith(d + '/'))) return false;
    return PUBLISH_ALLOW_EXTS.includes(ext);
  });

  let accuracy = null;
  if (jobId) {
    const acc = dbGet(`SELECT accuracypercentage FROM accuracy WHERE job_id = ? ORDER BY recorded_at DESC LIMIT 1`, [parseInt(jobId)]);
    if (acc) accuracy = acc.accuracypercentage;
  }

  let fileCount = 0;
  try { await minioClient.listBuckets(); }
  catch (e) { return res.status(503).json({ error: `MinIO is unreachable: ${e.message}` }); }

  for (const fullPath of allFiles) {
    const relative = path.relative(model.path, fullPath).replace(/\\/g, "/");
    try {
      await minioUpload(BUCKETS.models, `${folderName}/${tag}/${relative}`, fullPath);
      await minioUpload(BUCKETS.models, `${folderName}/vlatest/${relative}`, fullPath);
      fileCount++;
    } catch (e) {
      return res.status(503).json({ error: `Upload failed for "${relative}": ${e.message}.` });
    }
  }

  meta.latest = tag;
  if (!meta.versions) meta.versions = [];
  meta.versions.push({ tag, publishedAt: new Date().toISOString(), notes, jobId: jobId || null, accuracy });
  await minioPutBuffer(BUCKETS.models, `${folderName}/meta.json`, JSON.stringify(meta, null, 2));

  console.log(`[publish] model "${model.name}" published as ${tag} (${fileCount} files)`);
  res.json({ ok: true, tag, fileCount, accuracy });
});

app.get("/api/models/:id/versions", async (req, res) => {
  const id    = parseInt(req.params.id);
  const model = dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
  if (!model) return res.status(404).json({ error: "Model not found" });

  const folderName = safeModelFolderName(model.name);
  const meta       = await readModelMeta(folderName);
  const versionsWithFiles = await Promise.all((meta.versions || []).map(async v => ({
    ...v,
    files: await listPublishedVersionFiles(req, id, folderName, v.tag),
  })));
  const vlatestFiles = await listPublishedVersionFiles(req, id, folderName, "vlatest");
  res.json({ latest: meta.latest, versions: versionsWithFiles, vlatest: vlatestFiles });
});

app.post("/api/models/:id/versions/repair", async (req, res) => {
  const model = dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(req.params.id)]);
  if (!model) return res.status(404).json({ error: "Model not found" });

  const folderName = safeModelFolderName(model.name);
  const allObjects = await minioListObjects(BUCKETS.models, `${folderName}/`);

  const versionSet = new Set();
  for (const obj of allObjects) {
    const relative = obj.name.slice(`${folderName}/`.length);
    const parts = relative.split("/");
    if (parts.length >= 2 && parts[0] !== "finetuned" && parts[0] !== "vlatest" && parts[0] !== "meta.json") {
      versionSet.add(parts[0]);
    }
  }

  const sorted = [...versionSet].sort((a, b) => {
    const parse = s => { const m = s.match(/^v(\d+)(?:\.(\d+))?$/); return m ? parseInt(m[1]) * 1000 + (m[2] ? parseInt(m[2]) : 0) : 0; };
    return parse(a) - parse(b);
  });

  const existingMeta = await readModelMeta(folderName);
  const existingByTag = Object.fromEntries((existingMeta.versions || []).map(v => [v.tag, v]));

  const versions = sorted.map(tag => existingByTag[tag] || {
    tag,
    publishedAt: new Date().toISOString(),
    notes: "(recovered)",
    jobId: null,
    accuracy: null,
  });

  const latest = sorted.length ? sorted[sorted.length - 1] : null;
  const meta = { latest, versions };
  await minioPutBuffer(BUCKETS.models, `${folderName}/meta.json`, JSON.stringify(meta, null, 2));

  res.json({ ok: true, recovered: sorted.length, versions: sorted, latest });
});

app.get("/api/models/:id/versions/:tag/download", async (req, res) => {
  const id  = parseInt(req.params.id), tag = req.params.tag;
  const model = dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
  if (!model) return res.status(404).json({ error: "Model not found" });

  const folderName = safeModelFolderName(model.name);
  const prefix     = `${folderName}/${tag}/`;
  try {
    let objects = await minioListObjects(BUCKETS.models, prefix);
    objects = objects.filter(o => !o.name.includes("/finetuned/"));
    if (!objects.length) return res.status(404).json({ error: `Version "${tag}" not found` });
    const files = await listPublishedVersionFiles(req, id, folderName, tag);
    res.json({ tag, files });
  } catch (e) {
    console.error(`[download] error:`, e.message);
    res.status(500).json({ error: e.message });
  }
});

app.get("/api/models/:id/versions/:tag/files/*", async (req, res) => {
  const id = parseInt(req.params.id, 10);
  const model = dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
  if (!model) return res.status(404).json({ error: "Model not found" });

  const tag = normalizePublishedVersionTag(req.params.tag);
  if (!tag) return res.status(400).json({ error: "Invalid version tag" });

  const pathCheck = validatePublishedRelativePath(req.params[0]);
  if (!pathCheck.ok) return res.status(pathCheck.status).json({ error: pathCheck.error });

  const folderName = safeModelFolderName(model.name);
  await streamPublishedVersionFile(res, folderName, tag, pathCheck.relativePath);
});

app.delete("/api/models/:id/versions/:tag", async (req, res) => {
  const id  = parseInt(req.params.id), tag = req.params.tag;
  if (tag === "vlatest") return res.status(400).json({ error: "Cannot delete vlatest directly" });

  const model = dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
  if (!model) return res.status(404).json({ error: "Model not found" });

  const folderName = safeModelFolderName(model.name);
  const meta       = await readModelMeta(folderName);

  if (meta.latest === tag) {
    try {
      const vlatestObjects = await minioListObjects(BUCKETS.models, `${folderName}/vlatest/`);
      await Promise.all(vlatestObjects.map(obj => minioClient.removeObject(BUCKETS.models, obj.name)));
    } catch (e) { console.error(`[publish] vlatest cleanup failed:`, e.message); }
    const remaining = (meta.versions || []).filter(v => v.tag !== tag);
    meta.latest = remaining.length ? remaining[remaining.length - 1].tag : null;
  }

  const versionIndex = (meta.versions || []).findIndex(v => v.tag === tag);
  if (versionIndex === -1) return res.status(404).json({ error: `Version "${tag}" not found` });

  const prefix = `${folderName}/${tag}/`;
  try {
    const objects = await minioListObjects(BUCKETS.models, prefix);
    await Promise.all(objects.map(obj => minioClient.removeObject(BUCKETS.models, obj.name)));
  } catch (e) { console.error(`[publish] delete objects failed for ${tag}:`, e.message); }

  meta.versions.splice(versionIndex, 1);
  await minioPutBuffer(BUCKETS.models, `${folderName}/meta.json`, JSON.stringify(meta, null, 2));
  res.json({ ok: true, tag });
});

app.get("/api/models/:id/versions/:tag/zip", async (req, res) => {
  const id  = parseInt(req.params.id), tag = req.params.tag;
  const model = dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
  if (!model) return res.status(404).json({ error: "Model not found" });

  const folderName = safeModelFolderName(model.name);
  const prefix     = `${folderName}/${tag}/`;
  try {
    let objects = await minioListObjects(BUCKETS.models, prefix);
    objects = objects.filter(o => !o.name.includes("/finetuned/"));
    if (!objects.length) return res.status(404).json({ error: `Version "${tag}" not found` });

    const zipName = `${folderName}-${tag}.zip`;
    res.setHeader("Content-Type", "application/zip");
    res.setHeader("Content-Disposition", `attachment; filename="${zipName}"`);

    const archive = archiver("zip", { zlib: { level: 1 } });
    archive.on("error", e => console.error("[zip] archiver error:", e));
    archive.pipe(res);

    for (const obj of objects) {
      const stream = await minioClient.getObject(BUCKETS.models, obj.name);
      archive.append(stream, { name: obj.name.replace(prefix, "") });
    }
    await archive.finalize();
  } catch (e) {
    if (!res.headersSent) res.status(500).json({ error: e.message });
  }
});

// ── Seed hardcoded system DAGs ──────────────────────────────────────────────────
function seedHardcodedDags() {
  const cfg = readDagConfig();
  const hardcoded = [
    {
      dag_id: "eia_ingest", model_name: "", dataset_name: "energy_consumption (Postgres)",
      cron: cfg.eia_ingest?.schedule || "45 6 * * *",
      description: "Fetches hourly EIA electricity demand for 10 US grid regions into Postgres",
    },
    {
      dag_id: "launcher_pipeline", model_name: process.env.DEFAULT_MODEL_NAME || "", dataset_name: process.env.DEFAULT_DATASET_NAME || "",
      cron: cfg.launcher_pipeline?.schedule || "0 8 * * *",
      description: "Builds dataset, trains model, runs inference, records accuracy metrics",
    },
  ];
  for (const d of hardcoded) {
    const exists = dbGet(`SELECT id FROM dag_registry WHERE dag_id = ?`, [d.dag_id]);
    if (!exists) {
      dbInsert(
        `INSERT INTO dag_registry (dag_id, model_id, dataset_id, model_name, dataset_name, cron, is_hardcoded, description, created_at)
         VALUES (?,NULL,NULL,?,?,?,1,?,?)`,
        [d.dag_id, d.model_name, d.dataset_name, d.cron, d.description, Date.now()]
      );
      console.log(`[dag_registry] seeded: ${d.dag_id}`);
    } else {
      dbRun(`UPDATE dag_registry SET cron = ? WHERE dag_id = ?`, [d.cron, d.dag_id]);
    }
  }
}

// ── Boot ────────────────────────────────────────────────────────────────────────
async function boot() {
  await initDb();
  try { discoverLocalModels(); } catch (e) { console.warn(`[models] initial discovery failed: ${e.message}`); }
  const orphans = dbAll(`SELECT id FROM jobs WHERE status='running'`);
  if (orphans.length) {
    console.log(`[db] marking ${orphans.length} orphaned job(s) as failed`);
    dbRun(`UPDATE jobs SET status='failed', fail_reason='server restarted', ended_at=?, duration_ms=0 WHERE status='running'`, [Date.now()]);
  }
  seedHardcodedDags();
  initScheduler();
  return app.listen(PORT, "0.0.0.0", () => console.log(`AI Launcher → http://localhost:${PORT}`));
}

if (require.main === module) {
  boot();
}

module.exports = {
  app,
  boot,
  buildPublishedVersionFilePath,
  buildPublishedVersionFileUrl,
  isMissingMinioObjectError,
  listPublishedVersionFiles,
  normalizePublishedVersionTag,
  publishedFileContentType,
  streamPublishedVersionFile,
  validatePublishedRelativePath,
  __setMinioClientForTests(client) { minioClient = client; },
};
