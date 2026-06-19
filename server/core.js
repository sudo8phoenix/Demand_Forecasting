const express    = require("express");
const { spawn, exec, spawnSync } = require("child_process");
const path       = require("path");
const fs         = require("fs");
const crypto     = require("crypto");
const multer     = require("multer");
require("dotenv").config();
const archiver = require("archiver");
const config = require("./config");
const recordedJobs = new Set();
const ROOT_DIR = path.resolve(__dirname, "..");

const DAGS_PATH_RAW = process.env.HOST_DAGS_PATH
  ? process.env.HOST_DAGS_PATH.trim()
  : path.join(ROOT_DIR, "airflow-launcher", "dags");
const DAGS_PATH = path.resolve(ROOT_DIR, DAGS_PATH_RAW);
const DAG_TEMPLATE = path.join(DAGS_PATH, "dag_template.py.txt");
const DAG_CONFIG   = path.join(DAGS_PATH, "dag_config.json");

const fsHelpers = require("./utils/fs-helpers");
const modelArtifacts = require("./services/model-artifacts");
const { createJobDisplayService } = require("./services/job-display");
const { createModelRegistryService } = require("./services/model-registry");
const { createJobRunnerService } = require("./services/job-runner");

const {
  argValue,
  assertWithinRoot,
  collectFiles,
  copyDirectoryRecursive,
  csvHeaderColumns,
  hasArg,
  isPathInsideRoot,
  modelRootCandidates,
  normalizeDatasetPathForJob,
  normalizeModelName,
  normalizeResolvedPath,
  parseStoredJsonObject,
  pathWithinAllowedRoots,
  pathWithinAnyModelRoot,
  readJsonFileIfExists,
  readJsonObjectIfExists,
  resolveWritableModelsRoot,
  safeDatasetDirName,
  safeModelFolderName,
  safeRelativePath,
  safeUploadName,
  splitArgs,
  stripArgWithValue,
  writeFileAtomic,
} = fsHelpers;

const {
  assertGenericDatasetFile,
  assertModelPreflight,
  buildModelRequirements,
  buildSavedModelConfig,
  detectModelConfig,
  ensureManagedPklModel,
  finetunedBundleLooksUsable,
  finetunedBundlePathForDataset,
  folderModelRequirements,
  inspectPklRequirements,
  loadFeatureFileNames,
  loadModelConfig,
  modelPrimaryPath,
  normalizeUploadedModelArtifact,
  validateModelArtifactDir,
  validateM5BundlePath,
  M5_REQUIRED_FILES,
} = modelArtifacts;

const { createAirflowService } = require("./services/airflow");
const { createSchedulerService } = require("./services/scheduler");

let airflowService = null;
let schedulerService = null;
let modelRegistryService = null;
let jobRunnerService = null;
function readDagConfig() { return airflowService.readDagConfig(); }
function writeDagConfig(cfg) { return airflowService.writeDagConfig(cfg); }
function safeDagSegment(str) { return airflowService.safeDagSegment(str); }
function cronFieldMatches(value, field) { return airflowService.cronFieldMatches(value, field); }
function nextCronUtcDate(cronExpr) { return airflowService.nextCronUtcDate(cronExpr); }
function istToUtcCron(hour12, minute, ampm, days) { return airflowService.istToUtcCron(hour12, minute, ampm, days); }
function istWallTimeToUtcDate(year, month, day, istHour, istMinute) { return airflowService.istWallTimeToUtcDate(year, month, day, istHour, istMinute); }
function istCalendarParts(d = new Date()) { return airflowService.istCalendarParts(d); }
function dagStartDateUtc() { return airflowService.dagStartDateUtc(); }
function cronMatchesInstant(d, cronExpr) { return airflowService.cronMatchesInstant(d, cronExpr); }
function firstRunUtcFromIst(hour12, minute, ampm, days) { return airflowService.firstRunUtcFromIst(hour12, minute, ampm, days); }
function cronUtcToPendulum(d) { return airflowService.cronUtcToPendulum(d); }
function writeDagFile(args) { return airflowService.writeDagFile(args); }
function triggerAirflowDagRescan(dagId) { return airflowService.triggerAirflowDagRescan(dagId); }
function dagFilePaths(dagId) { return airflowService.dagFilePaths(dagId); }
function deleteDagFiles(dagId) { return airflowService.deleteDagFiles(dagId); }
function removeDagConfigEntry(dagId) { return airflowService.removeDagConfigEntry(dagId); }
function isSystemDagId(dagId) { return airflowService.isSystemDagId(dagId); }
function deleteDagFromAirflow(dagId) { return airflowService.deleteDagFromAirflow(dagId); }
function airflowFetch(urlPath, options = {}) { return airflowService.airflowFetch(urlPath, options); }
function triggerAirflowDag(dagId, conf = {}) { return airflowService.triggerAirflowDag(dagId, conf); }

function startJob(type, scriptPath, args, cwd, meta) { return jobRunnerService.startJob(type, scriptPath, args, cwd, meta); }
function findForecastImage(jobId, modelPath, startedAt, type = "") { return jobRunnerService.findForecastImage(jobId, modelPath, startedAt, type); }
function parseActiveModelPath(logText) { return jobRunnerService.parseActiveModelPath(logText); }
function promoteTrainedModel(jobId, datasetName, modelPath, cwd, logText, startedAt, launcherModelName) {
  return jobRunnerService.promoteTrainedModel(jobId, datasetName, modelPath, cwd, logText, startedAt, launcherModelName);
}
const M5_TRAIN_DAG_ID = "m5_pipeline_train";
const M5_INFERENCE_DAG_ID = "m5_inference";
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

// ── SQLite via sql.js ───────────────────────────────────────────────────────────
const initSqlJs = require("sql.js");
const DB_PATH = process.env.DB_PATH
  ? path.resolve(process.env.DB_PATH)
  : path.join(ROOT_DIR, 'jobs.db');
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

function appendJobIdSuffix(name, jobId = null) {
  const trimmed = String(name || "").trim();
  const normalizedJobId = Number(jobId);
  if (!trimmed || !Number.isInteger(normalizedJobId) || normalizedJobId <= 0) return trimmed;
  const suffix = `_${normalizedJobId}`;
  return trimmed.endsWith(suffix) ? trimmed : `${trimmed}${suffix}`;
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

function resolvedDisplayModelName(modelName, jobId = null, fallbackPath = "") {
  const repaired = repairMetricModelName(modelName, jobId, fallbackPath);
  if (looksLikeMetricValueName(repaired)) return repaired;
  return appendJobIdSuffix(repaired, jobId);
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

function createAirflowBackedJob({ dagId, dagRunId, modelName = "", datasetName = "", description = "", conf = null }) {
  return dbInsert(
    `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, fail_reason, started_at)
     VALUES (?,?,?,?,?,'running',?,?)`,
    [
      "pipeline",
      modelName || dagId,
      `airflow://${dagId}`,
      datasetName,
      JSON.stringify({ dag_id: dagId, dag_run_id: dagRunId, conf: conf || {} }),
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
    
    const isChronosZeroShot = String(meta?.conf?.model_type || meta?.model_type || "").trim() === "chronos_2";
    if (status === "done" && !isChronosZeroShot) {
      console.log(`[airflow] job ${job.id} (${meta.dag_id}) completed — use POST /api/jobs/${job.id}/save-model to register the artifact.`);
    }
    
    return enrichJob({ ...job, status, started_at: startedAt, ended_at: endedAt, duration_ms: durationMs, fail_reason: failReason });
  } catch (e) {
    return enrichJob({ ...job, fail_reason: job.fail_reason || `Airflow sync pending: ${e.message}` });
  }
}

function recordAccuracy(modelName, datasetName, smape, wape, rmse, jobId, trainJobId = null) {
  modelName = resolvedDisplayModelName(modelName, jobId);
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
const MODELS_ROOT_FALLBACK = path.join(ROOT_DIR, "models");
const MODELS_ROOT_ENV =
  process.env.MODELS_ROOT?.trim() ||
  process.env.MODELS_DIR?.trim() ||
  "";
const GENERIC_TABULAR_WRAPPER_DIR = ROOT_DIR;
const MODEL_REQUIREMENTS_SCRIPT = path.join(ROOT_DIR, "_model_requirements.py");
const ALLOWED_MODEL_EXTS = new Set([
  ".pkl", ".joblib", ".py", ".json", ".txt", ".md", ".yaml", ".yml", ".pt", ".pth", ".bin", ".csv"
]);

function upsertDeletedModelMarker(name, modelPath) { return modelRegistryService.upsertDeletedModelMarker(name, modelPath); }
function clearDeletedModelMarker(name, modelPath) { return modelRegistryService.clearDeletedModelMarker(name, modelPath); }
function deletedModelLookup() { return modelRegistryService.deletedModelLookup(); }
function isDeletedModelCandidate(candidate, deletedLookup = deletedModelLookup()) { return modelRegistryService.isDeletedModelCandidate(candidate, deletedLookup); }
function deleteModelFilesIfManaged(modelPath) { return modelRegistryService.deleteModelFilesIfManaged(modelPath); }
function deleteManagedPklCopy(modelPath) { return modelRegistryService.deleteManagedPklCopy(modelPath); }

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

const DATASETS_ROOT = config.DATASETS_ROOT;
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
async function minioGetObject(bucket, objectName) {
  return minioClient.getObject(bucket, objectName);
}
async function minioObjectSha256(bucket, objectName) {
  const stream = await minioGetObject(bucket, objectName);
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash("sha256");
    stream.on("data", chunk => hash.update(chunk));
    stream.on("end", () => resolve(hash.digest("hex")));
    stream.on("error", reject);
  });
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

async function reconcileForecastArtifacts() {
  const objects = await minioListObjects(BUCKETS.outputs, "job_");
  const artifactTypes = [
    { kind: "forecast", pattern: /^job_\d+\/forecast\.png$/i, mimeType: "image/png", sourceFilename: "forecast.png" },
    { kind: "predictions", pattern: /^job_\d+\/predictions\.csv$/i, mimeType: "text/csv", sourceFilename: "predictions.csv" },
  ];
  let repaired = 0;
  let removed = 0;

  for (const type of artifactTypes) {
    const matchingObjects = objects.filter((obj) => type.pattern.test(String(obj.name || "")));
    for (const obj of matchingObjects) {
      const match = String(obj.name || "").match(/^job_(\d+)\/[^/]+$/i);
      if (!match) continue;
      const jobId = parseInt(match[1], 10);
      if (!Number.isFinite(jobId)) continue;

      const existing = dbGet(`SELECT id FROM forecast_artifacts WHERE job_id = ? AND artifact_kind = ?`, [jobId, type.kind]);
      if (existing) continue;

      const job = dbGet(`SELECT id, type, model_name, model_path, dataset, status FROM jobs WHERE id = ?`, [jobId]);
      if (!job) {
        try {
          await minioClient.removeObject(BUCKETS.outputs, obj.name);
          removed += 1;
          console.warn(`[artifact] removed orphan ${type.kind} object without job row: ${obj.name}`);
        } catch (e) {
          console.warn(`[artifact] could not remove orphan ${type.kind} object ${obj.name}: ${e.message}`);
        }
        continue;
      }

      let sha256 = "";
      try {
        sha256 = await minioObjectSha256(BUCKETS.outputs, obj.name);
      } catch (e) {
        console.warn(`[artifact] could not hash ${obj.name} during reconciliation: ${e.message}`);
      }

      dbRun(
        `INSERT OR REPLACE INTO forecast_artifacts
          (job_id, job_type, model_name, model_path, dataset_name, artifact_kind,
           source_filename, storage_bucket, storage_key, mime_type, size_bytes, sha256, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          jobId,
          job.type || "",
          job.model_name || "",
          job.model_path || "",
          job.dataset || "",
          type.kind,
          type.sourceFilename,
          BUCKETS.outputs,
          obj.name,
          type.mimeType,
          Number.isFinite(obj.size) ? obj.size : null,
          sha256,
          Date.now(),
        ]
      );
      repaired += 1;
      console.warn(`[artifact] repaired missing ${type.kind} artifact row for job ${jobId} from ${obj.name} (job status=${job.status || "unknown"})`);
    }
  }

  if (repaired || removed) {
    console.log(`[artifact] reconciliation complete: repaired=${repaired} removed=${removed}`);
  }
  return { repaired, removed };
}

function markOrphanedRunningJobsFailed() {
  const orphans = dbAll(`SELECT id FROM jobs WHERE status='running'`);
  if (orphans.length) {
    console.log(`[db] marking ${orphans.length} orphaned job(s) as failed`);
    dbRun(`UPDATE jobs SET status='failed', fail_reason='server restarted', ended_at=?, duration_ms=0 WHERE status='running'`, [Date.now()]);
  }
  return orphans.length;
}

async function recoverStartupState() {
  markOrphanedRunningJobsFailed();
  try { await reconcileForecastArtifacts(); } catch (e) { console.warn(`[artifact] reconciliation skipped: ${e.message}`); }
}

// ── Scheduler wrappers ──────────────────────────────────────────────────────────
function fetchDatasetFromUrl(datasetName, url, maxRedirects = 5) { return schedulerService.fetchDatasetFromUrl(datasetName, url, maxRedirects); }
function runScheduledPipeline(modelId, datasetId, extraArgs = "", trainExtraArgs = "", runExtraArgs = "") { return schedulerService.runScheduledPipeline(modelId, datasetId, extraArgs, trainExtraArgs, runExtraArgs); }
function scriptSupportsModelBundlePath(scriptPath) { return schedulerService.scriptSupportsModelBundlePath(scriptPath); }
function activeBundlePathForRun(modelName, datasetName) { return schedulerService.activeBundlePathForRun(modelName, datasetName); }
function syncModelFromMinio(modelName, localModelPath) { return schedulerService.syncModelFromMinio(modelName, localModelPath); }
function syncFinetunedModelFromMinio(modelName, localModelPath, datasetName) { return schedulerService.syncFinetunedModelFromMinio(modelName, localModelPath, datasetName); }

// ── Cron scheduler ──────────────────────────────────────────────────────────────
function registerSchedule(s) { return schedulerService.registerSchedule(s); }
function initScheduler() { return schedulerService.initScheduler(); }

// ── DB init ─────────────────────────────────────────────────────────────────────
async function initDb() {
  const SQL = await initSqlJs();
  fs.mkdirSync(path.dirname(DB_PATH), { recursive: true });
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
  db.run(`CREATE TABLE IF NOT EXISTS forecast_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    job_type TEXT NOT NULL,
    model_name TEXT NOT NULL DEFAULT '',
    model_path TEXT NOT NULL DEFAULT '',
    dataset_name TEXT NOT NULL DEFAULT '',
    artifact_kind TEXT NOT NULL DEFAULT 'forecast',
    source_filename TEXT NOT NULL,
    storage_bucket TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    mime_type TEXT NOT NULL DEFAULT 'image/png',
    size_bytes INTEGER,
    sha256 TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    UNIQUE(job_id, artifact_kind)
  )`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_forecast_artifacts_job ON forecast_artifacts(job_id)`);
  db.run(`CREATE INDEX IF NOT EXISTS idx_forecast_artifacts_latest ON forecast_artifacts(model_name, dataset_name, job_type, created_at DESC)`);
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
function persist() {
  fs.mkdirSync(path.dirname(DB_PATH), { recursive: true });
  fs.writeFileSync(DB_PATH, Buffer.from(db.export()));
}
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
function insertForecastArtifact(row) {
  const createdAt = Number.isFinite(row?.createdAt) ? row.createdAt : Date.now();
  const artifactKind = row?.artifactKind || "forecast";
  dbRun(
    `INSERT OR REPLACE INTO forecast_artifacts
      (job_id, job_type, model_name, model_path, dataset_name, artifact_kind,
       source_filename, storage_bucket, storage_key, mime_type, size_bytes, sha256, created_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      row?.jobId,
      row?.jobType || "",
      row?.modelName || "",
      row?.modelPath || "",
      row?.datasetName || "",
      artifactKind,
      row?.sourceFilename || "",
      row?.storageBucket || "",
      row?.storageKey || "",
      row?.mimeType || "image/png",
      row?.sizeBytes ?? null,
      row?.sha256 || "",
      createdAt,
    ]
  );
  return dbGet(
    `SELECT * FROM forecast_artifacts WHERE job_id = ? AND artifact_kind = ?`,
    [row?.jobId, artifactKind]
  );
}
function listForecastArtifactsForJob(jobId) {
  return dbAll(
    `SELECT * FROM forecast_artifacts WHERE job_id = ? ORDER BY created_at DESC, id DESC`,
    [jobId]
  );
}
function findLatestForecastArtifact(modelName, datasetName, jobType = "") {
  if (!modelName || !datasetName) return null;
  const params = [modelName, datasetName];
  let sql = `SELECT * FROM forecast_artifacts WHERE model_name = ? AND dataset_name = ?`;
  if (jobType) {
    sql += ` AND job_type = ?`;
    params.push(jobType);
  }
  sql += ` ORDER BY created_at DESC, id DESC LIMIT 1`;
  return dbGet(sql, params);
}
function getForecastArtifactForJob(jobId, artifactKind = "forecast") {
  return dbGet(
    `SELECT * FROM forecast_artifacts WHERE job_id = ? AND artifact_kind = ?`,
    [jobId, artifactKind]
  );
}

function candidateModelPathsForRow(row) { return modelRegistryService.candidateModelPathsForRow(row); }
function repairStaleModelRows() { return modelRegistryService.repairStaleModelRows(); }
function discoverLocalModels() { return modelRegistryService.discoverLocalModels(); }

// ── Logs ────────────────────────────────────────────────────────────────────────
const LOGS_DIR = config.LOGS_DIR;
if (!fs.existsSync(LOGS_DIR)) fs.mkdirSync(LOGS_DIR, { recursive: true });
const logPath      = (id) => path.join(LOGS_DIR, `job_${id}.log`);
const jobOutputDir = (id) => path.join(LOGS_DIR, `job_${id}`);
const logBuffers   = new Map();

function writeLog(file, text) { if (!file) return; try { fs.appendFileSync(file, text); } catch (_) {} }
function writeLogMinio(jobId, text) { logBuffers.set(jobId, (logBuffers.get(jobId) || "") + text); }

const logFlushInterval = setInterval(async () => {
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
if (typeof logFlushInterval.unref === "function") logFlushInterval.unref();

// ── Runtime state ───────────────────────────────────────────────────────────────
const procs     = new Map();
const progress  = new Map();
const cronTasks = new Map();

// ── Express ─────────────────────────────────────────────────────────────────────
const app = express();
app.use(express.json());
app.use(express.static(path.join(ROOT_DIR, "public")));
const {
  fmtMs,
  normalizeLabelToken,
  capitalizedLabel,
  friendlyModelTypeName,
  normalizeJobTypeLabel,
  pipelineJobModeLabel,
  pipelineJobModelName,
  pipelineJobFallbackModelLabel,
  isPipelineAliasName,
  findRegisteredModelForJob,
  readSavedModelDisplayName,
  resolveJobDisplayModelName,
  resolveJobDisplayId,
  resolveJobDisplayType,
  accuracyRowWantsInference,
  accuracyRowWantsTrain,
  accuracyMatchesJob,
  findFallbackAccuracyJobs,
  resolveAccuracyDisplayRow,
  enrichJob,
  parseProgress,
} = createJobDisplayService({
  dbAll,
  dbGet,
  loadModelConfig,
  parseStoredJsonObject,
  procs,
  progress,
  readJsonObjectIfExists,
});

// ── REST endpoints ──────────────────────────────────────────────────────────────

function safeM5RunName(value) {
  const safe = String(value || "")
    .trim()
    .replace(/[^a-zA-Z0-9-_]/g, "")
    .replace(/^[-_]+|[-_]+$/g, "")
    .slice(0, 120);
  return safe || "m5";
}

// validate, schedules, system, dataset-preview, model-readme, and M5 routes moved to server/routes/*

// routes moved to server/routes/*
function seedHardcodedDags() { return schedulerService.seedHardcodedDags(); }

// ── Boot ────────────────────────────────────────────────────────────────────────
airflowService = createAirflowService();
modelRegistryService = createModelRegistryService({
  dbAll,
  dbRun,
  detectModelConfig,
  loadModelConfig,
  modelRootCandidates,
  normalizeModelName,
  normalizeResolvedPath,
  pathWithinAnyModelRoot,
  safeUploadName,
});
jobRunnerService = createJobRunnerService({
  BUCKETS,
  dbGet,
  dbInsert,
  dbRun,
  insertForecastArtifact,
  fmtMs,
  jobOutputDir,
  getMinioClient: () => minioClient,
  logBuffers,
  logPath,
  minioGetString,
  minioPutBuffer,
  minioUpload,
  parseMetrics,
  parseProgress,
  procs,
  progress,
  recordAccuracy,
  recordedJobs,
  repairMetricModelName,
  resolveActualModelName,
  resolveActualModelNameFromLog,
  resolvedDisplayModelName,
  safeDatasetDirName,
  writeLog,
  writeLogMinio,
  JOB_TRAIN_TIMEOUT,
  JOB_RUN_TIMEOUT,
});
schedulerService = createSchedulerService({
  BUCKETS,
  ROOT_DIR,
  assertModelPreflight,
  dbAll,
  dbGet,
  dbRun,
  inferTrainArgsFromCsv,
  loadModelConfig,
  logPath,
  minioDownload,
  minioGetString,
  minioListObjects,
  minioUpload,
  normalizeDatasetPathForJob,
  parseMetrics,
  procs,
  recordAccuracy,
  safeDatasetDirName,
  safeModelFolderName,
  startJob,
  createAirflowBackedJob,
  cronTasks,
  readDagConfig,
  triggerAirflowDag,
  validateM5BundlePath,
});
jobRunnerService.setSyncHandlers({
  syncModelFromMinio: schedulerService.syncModelFromMinio,
  syncFinetunedModelFromMinio: schedulerService.syncFinetunedModelFromMinio,
});

async function boot() {
  await initDb();
  try { discoverLocalModels(); } catch (e) { console.warn(`[models] initial discovery failed: ${e.message}`); }
  await recoverStartupState();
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
  BUCKETS,
  collectFiles,
  isPathInsideRoot,
  buildModelRequirements,
  clearDeletedModelMarker,
  csvHeaderColumns,
  datasetLooksLikeM5Bundle,
  dbAll,
  dbGet,
  dbInsert,
  dbRun,
  deleteManagedPklCopy,
  deleteModelFilesIfManaged,
  detectModelConfig,
  discoverLocalModels,
  procs,
  progress,
  cronTasks,
  recordedJobs,
  logBuffers,
  logPath,
  jobOutputDir,
  fmtMs,
  readDagConfig,
  writeDagConfig,
  safeDagSegment,
  nextCronUtcDate,
  firstRunUtcFromIst,
  writeDagFile,
  triggerAirflowDagRescan,
  deleteDagFiles,
  removeDagConfigEntry,
  isSystemDagId,
  parseStoredJsonObject,
  readJsonObjectIfExists,
  resolveActualModelName,
  resolveActualModelNameFromLog,
  repairMetricModelName,
  resolvedDisplayModelName,
  enrichJob,
  isAirflowBackedJob,
  parseAirflowJobMeta,
  airflowJobStatus,
  createAirflowBackedJob,
  syncAirflowBackedJob,
  triggerAirflowDag,
  airflowFetch,
  deleteDagFromAirflow,
  runScheduledPipeline,
  registerSchedule,
  safeDatasetDirName,
  finetunedBundlePathForDataset,
  finetunedBundleLooksUsable,
  scriptSupportsModelBundlePath,
  activeBundlePathForRun,
  inferTrainArgsFromCsv,
  stripArgWithValue,
  assertModelPreflight,
  assertGenericDatasetFile,
  startJob,
  findForecastImage,
  parseActiveModelPath,
  promoteTrainedModel,
  parseProgress,
  loadModelConfig,
  minioUpload,
  minioDownload,
  minioPutBuffer,
  minioGetString,
  minioGetObject,
  minioListObjects,
  minioObjectSha256,
  reconcileForecastArtifacts,
  markOrphanedRunningJobsFailed,
  recoverStartupState,
  insertForecastArtifact,
  listForecastArtifactsForJob,
  findLatestForecastArtifact,
  getForecastArtifactForJob,
  normalizeDatasetPathForJob,
  pathWithinAllowedRoots,
  normalizeUploadedModelArtifact,
  initDb,
  readJsonFileIfExists,
  recordAccuracy,
  resolveAccuracyDisplayRow,
  resolveWritableModelsRoot,
  modelRootCandidates,
  safeModelFolderName,
  safeRelativePath,
  safeUploadName,
  uploadDatasetFiles,
  uploadModelFiles,
  validateM5BundlePath,
  validateModelArtifactDir,
  copyDirectoryRecursive,
  writeFileAtomic,
  buildSavedModelConfig,
  M5_REQUIRED_FILES,
  upsertDeletedModelMarker,
  getMinioClient: () => minioClient,
  __setMinioClientForTests(client) { minioClient = client; },
};
