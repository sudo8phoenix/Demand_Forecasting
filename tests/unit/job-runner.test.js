const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { EventEmitter } = require("events");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function loadService(spawnImpl) {
  const childProcess = require("child_process");
  const originalSpawn = childProcess.spawn;
  childProcess.spawn = spawnImpl;
  delete require.cache[require.resolve("../../server/services/job-runner")];
  const { createJobRunnerService } = require("../../server/services/job-runner");
  return {
    createJobRunnerService,
    restore() {
      childProcess.spawn = originalSpawn;
      delete require.cache[require.resolve("../../server/services/job-runner")];
    },
  };
}

test("startJob covers success and failure branches", async () => {
  const root = tempDir("launcher_job_runner_");
  const jobs = new Map();
  const logs = new Map();
  const procs = new Map();
  const progress = new Map();
  const recordedJobs = new Set();
  const syncCalls = [];
  const recorded = [];
  const spawnCalls = [];
  const fakeSpawn = () => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    child.kill = () => {};
    spawnCalls.push(child);
    return child;
  };
  const { createJobRunnerService, restore } = loadService(fakeSpawn);
  const service = createJobRunnerService({
    BUCKETS: { outputs: "outputs", logs: "logs" },
    dbGet: (sql, params) => {
      if (sql.includes("SELECT status, fail_reason FROM jobs WHERE id = ?")) return jobs.get(params[0]) || null;
      if (sql.includes("SELECT model_path FROM jobs WHERE id = ?")) return jobs.get(params[0]) || null;
      if (sql.includes("SELECT name FROM models WHERE path = ?")) return { name: "model-from-db" };
      return null;
    },
    dbInsert: (sql, params) => {
      const id = jobs.size + 1;
      jobs.set(id, { id, status: "running", fail_reason: null, model_path: params[2], dataset: params[3] });
      return id;
    },
    dbRun: (sql, params) => {
      const id = params[params.length - 1];
      const row = jobs.get(id) || { id };
      if (sql.includes("status=\"done\"")) row.status = "done";
      if (sql.includes("status='failed'")) row.status = "failed";
      if (sql.includes("status='cancelled'")) row.status = "cancelled";
      if (sql.includes("ended_at")) row.ended_at = params[0];
      if (sql.includes("duration_ms")) row.duration_ms = params[1];
      if (sql.includes("fail_reason")) row.fail_reason = params[2] || row.fail_reason;
      jobs.set(id, row);
    },
    insertForecastArtifact: (row) => ({ ...row, id: 99 }),
    JOB_RUN_TIMEOUT: 60_000,
    JOB_TRAIN_TIMEOUT: 60_000,
    fmtMs: (ms) => `${ms}ms`,
    jobOutputDir: (id) => path.join(root, `job_${id}`),
    getMinioClient: () => ({ removeObject: async () => {} }),
    logBuffers: logs,
    logPath: (id) => path.join(root, `job_${id}.log`),
    logBuffers: logs,
    progress,
    recordedJobs,
    minioGetString: async () => "",
    minioPutBuffer: async () => {},
    minioUpload: async () => {},
    parseMetrics: (text) => {
      const match = text.match(/\[SMAPE\]\s+([0-9.]+)/);
      return { smape: match ? Number(match[1]) : null, wape: 0.2, rmse: 3 };
    },
    parseProgress: () => {},
    procs,
    recordAccuracy: (...args) => recorded.push(args),
    repairMetricModelName: (name) => name,
    resolveActualModelName: (_type, _args, meta) => meta.modelName,
    resolveActualModelNameFromLog: (_type, _logText, fallback) => fallback,
    resolvedDisplayModelName: (name, id) => `${name}_${id}`,
    safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    writeLog: (file, text) => {
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.appendFileSync(file, text);
    },
    writeLogMinio: (_jobId, text) => {
      logs.set(_jobId, (logs.get(_jobId) || "") + text);
    },
  });
  service.setSyncHandlers({
    syncModelFromMinio: async () => { syncCalls.push("model"); },
    syncFinetunedModelFromMinio: async () => { syncCalls.push("fine"); return true; },
  });

  try {
    const jobDir = path.join(root, "job_1");
    fs.mkdirSync(path.join(jobDir, "experiments", "finetuned", "demo"), { recursive: true });
    fs.writeFileSync(path.join(jobDir, "active_model.json"), JSON.stringify({
      active_bundle_path: path.join(jobDir, "experiments", "finetuned", "demo", "model.joblib"),
      artifact_hash_sha256: "hash",
    }));
    fs.writeFileSync(path.join(jobDir, "experiments", "finetuned", "demo", "model.joblib"), "bundle");
    fs.writeFileSync(path.join(jobDir, "forecast.png"), "forecast");

    const trainJobId = await service.startJob("train", path.join(root, "train.py"), ["--dataset", "demo"], root, {
      modelName: "launcher_pipeline",
      modelPath: jobDir,
      dataset: "demo",
      extraArgs: "",
    });
    const trainChild = spawnCalls[0];
    trainChild.stdout.emit("data", Buffer.from("[SMAPE] 10\n"));
    trainChild.emit("close", 0);
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(jobs.get(trainJobId).status, "done");
    assert.equal(recorded.length >= 1, true);
    assert.equal(syncCalls.includes("model"), true);
    assert.equal(syncCalls.includes("fine"), false);

    const jobDir2 = path.join(root, "job_2");
    fs.mkdirSync(jobDir2, { recursive: true });
    fs.writeFileSync(path.join(jobDir2, "forecast_inference.png"), "forecast");
    const runJobId = await service.startJob("run", path.join(root, "run.py"), ["--dataset", "demo"], root, {
      modelName: "launcher_pipeline",
      modelPath: jobDir2,
      dataset: "demo",
      extraArgs: "",
    });
    const runChild = spawnCalls[1];
    runChild.emit("close", 1);
    await new Promise((resolve) => setTimeout(resolve, 20));
    assert.equal(jobs.get(runJobId).status, "failed");
    assert.equal(syncCalls.includes("fine"), true);
  } finally {
    restore();
  }
});

test("forecast discovery and active model parsing work", () => {
  const root = tempDir("launcher_job_runner_find_");
  const { createJobRunnerService, restore } = loadService(() => {
    throw new Error("spawn should not be called");
  });
  try {
    const service = createJobRunnerService({
      BUCKETS: { outputs: "outputs", logs: "logs" },
      dbGet: () => null,
      dbInsert: () => 1,
      dbRun: () => {},
      insertForecastArtifact: () => null,
      JOB_RUN_TIMEOUT: 1,
      JOB_TRAIN_TIMEOUT: 1,
      fmtMs: (ms) => `${ms}ms`,
      jobOutputDir: (id) => path.join(root, `job_${id}`),
      getMinioClient: () => ({ removeObject: async () => {} }),
      logBuffers: new Map(),
      logPath: (id) => path.join(root, `job_${id}.log`),
      minioGetString: async () => "",
      minioPutBuffer: async () => {},
      minioUpload: async () => {},
      parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
      parseProgress: () => {},
      procs: new Map(),
      recordAccuracy: () => {},
      repairMetricModelName: (name) => name,
      resolveActualModelName: (_type, _args, meta) => meta.modelName,
      resolveActualModelNameFromLog: (_type, _logText, fallback) => fallback,
      resolvedDisplayModelName: (name) => name,
      safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      writeLog: () => {},
      writeLogMinio: () => {},
    });
    const file = path.join(root, "forecast.png");
    fs.writeFileSync(file, "png");
    assert.equal(service.findForecastImage(1, root, Date.now() - 1000, "train"), file);
    assert.equal(service.parseActiveModelPath("[ACTIVE_MODEL] /tmp/model.joblib"), "/tmp/model.joblib");
  } finally {
    restore();
  }
});

test("promoteTrainedModel handles guard rails and fallback forecast discovery", async () => {
  const root = tempDir("launcher_job_runner_promote_");
  const jobs = new Map();
  const inserts = [];
  const objects = new Map();
  const key = (bucket, objectName) => `${bucket}/${objectName}`;
  const { createJobRunnerService, restore } = loadService(() => {
    throw new Error("spawn should not be called");
  });
  try {
    const service = createJobRunnerService({
      BUCKETS: { outputs: "outputs", logs: "logs" },
      dbGet: (sql, params) => {
        if (sql.includes("SELECT status, fail_reason FROM jobs WHERE id = ?")) return jobs.get(params[0]) || null;
        return null;
      },
      dbInsert: (sql, params) => {
        const id = jobs.size + 1;
        jobs.set(id, { id, status: "running", model_path: params[2], dataset: params[3] });
        return id;
      },
      dbRun: (sql, params) => {
        inserts.push({ sql, params });
      },
      insertForecastArtifact: () => ({ id: 1 }),
      JOB_RUN_TIMEOUT: 1,
      JOB_TRAIN_TIMEOUT: 1,
      fmtMs: (ms) => `${ms}ms`,
      jobOutputDir: (id) => path.join(root, `job_${id}`),
      getMinioClient: () => ({
        removeObject: async (bucket, objectName) => {
          objects.delete(key(bucket, objectName));
        },
      }),
      logBuffers: new Map(),
      logPath: (id) => path.join(root, `job_${id}.log`),
      minioGetString: async () => "",
      minioPutBuffer: async () => {},
      minioUpload: async () => {},
      parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
      parseProgress: () => {},
      procs: new Map(),
      recordAccuracy: () => {},
      repairMetricModelName: (name) => name,
      resolveActualModelName: (_type, _args, meta) => meta.modelName,
      resolveActualModelNameFromLog: (_type, _logText, fallback) => fallback,
      resolvedDisplayModelName: (name, id) => `${name}_${id}`,
      safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      writeLog: () => {},
      writeLogMinio: () => {},
    });

    await service.promoteTrainedModel(1, "", root, root, "", Date.now(), "fallback");
    assert.equal(inserts.length, 0);

    const jobDir = path.join(root, "job_2");
    const modelDir = path.join(jobDir, "experiments", "finetuned", "demo");
    fs.mkdirSync(modelDir, { recursive: true });
    const activePath = path.join(jobDir, "active_model.json");
    fs.writeFileSync(activePath, "{ not valid json");
    await service.promoteTrainedModel(2, "demo", jobDir, root, "", Date.now(), "fallback");
    assert.equal(inserts.length, 0);

    fs.writeFileSync(activePath, JSON.stringify({ active_bundle_path: path.join(modelDir, "model.joblib") }, null, 2));
    await service.promoteTrainedModel(2, "demo", jobDir, root, "", Date.now(), "fallback");
    assert.equal(inserts.length, 0);

    const bundlePath = path.join(modelDir, "model.joblib");
    fs.writeFileSync(bundlePath, "bundle");
    const staleStartedAt = Date.now() + 10_000;
    await service.promoteTrainedModel(2, "demo", jobDir, root, "", staleStartedAt, "fallback");
    assert.equal(inserts.length, 0);

    const freshStartedAt = Date.now() - 1000;
    await service.promoteTrainedModel(2, "demo", jobDir, root, "[ACTIVE_MODEL] /tmp/other.joblib", freshStartedAt, "fallback");
    assert.equal(inserts.some((entry) => entry.sql.includes("INSERT OR REPLACE INTO active_models")), true);

    const forecastDir = path.join(root, "job_3", "artifact");
    fs.mkdirSync(forecastDir, { recursive: true });
    const forecastPath = path.join(forecastDir, "forecast.png");
    fs.writeFileSync(forecastPath, "forecast");
    assert.equal(service.findForecastImage(3, path.join(root, "job_3"), Date.now() - 1000, "train"), forecastPath);

    const staleForecastDir = path.join(root, "job_4", "artifact");
    fs.mkdirSync(staleForecastDir, { recursive: true });
    const staleForecast = path.join(staleForecastDir, "forecast.png");
    fs.writeFileSync(staleForecast, "forecast");
    assert.equal(service.findForecastImage(4, path.join(root, "job_4"), Date.now() + 10_000, "train"), null);
  } finally {
    restore();
  }
});
