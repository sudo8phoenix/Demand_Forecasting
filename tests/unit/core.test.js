const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function loadCore() {
  const root = tempDir("launcher_core_");
  const previous = {
    DB_PATH: process.env.DB_PATH,
    MODELS_ROOT: process.env.MODELS_ROOT,
    DATASETS_ROOT: process.env.DATASETS_ROOT,
    LOGS_DIR: process.env.LOGS_DIR,
    HOST_DAGS_PATH: process.env.HOST_DAGS_PATH,
    AIRFLOW_URL: process.env.AIRFLOW_URL,
    AIRFLOW_USERNAME: process.env.AIRFLOW_USERNAME,
    AIRFLOW_PASSWORD: process.env.AIRFLOW_PASSWORD,
  };
  const env = {
    DB_PATH: path.join(root, "jobs.db"),
    MODELS_ROOT: path.join(root, "models"),
    DATASETS_ROOT: path.join(root, "datasets"),
    LOGS_DIR: path.join(root, "logs"),
    HOST_DAGS_PATH: path.join(root, "dags"),
    AIRFLOW_URL: "http://127.0.0.1:9199",
    AIRFLOW_USERNAME: "admin",
    AIRFLOW_PASSWORD: "admin",
  };
  for (const [key, value] of Object.entries(env)) process.env[key] = value;
  fs.mkdirSync(env.MODELS_ROOT, { recursive: true });
  fs.mkdirSync(env.DATASETS_ROOT, { recursive: true });
  fs.mkdirSync(env.LOGS_DIR, { recursive: true });
  fs.mkdirSync(env.HOST_DAGS_PATH, { recursive: true });
  fs.writeFileSync(path.join(env.HOST_DAGS_PATH, "dag_template.py.txt"), "dag=<<<DAG_ID>>>\n");
  fs.writeFileSync(path.join(env.HOST_DAGS_PATH, "dag_config.json"), JSON.stringify({}));
  for (const mod of ["../../server/config", "../../server/core"]) {
    delete require.cache[require.resolve(mod)];
  }
  const core = require("../../server/core");
  core.__setMinioClientForTests({
    listBuckets: async () => [],
    fPutObject: async () => {},
    putObject: async () => {},
    getObject: async () => {
      const stream = require("stream").Readable.from(["artifact"]);
      return stream;
    },
    statObject: async () => ({ size: 8 }),
    listObjects: () => require("stream").Readable.from([], { objectMode: true }),
    removeObject: async () => {},
    fGetObject: async () => {},
  });
  return {
    core,
    root,
    restore() {
      for (const [key, value] of Object.entries(previous)) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
      for (const mod of ["../../server/config", "../../server/core"]) {
        delete require.cache[require.resolve(mod)];
      }
    },
  };
}

test("core database helpers, artifact helpers and job lifecycle utilities work", async () => {
  const { core, restore } = loadCore();
  try {
    await core.initDb();

    const modelId = core.dbInsert(`INSERT INTO models (name, path, created_at) VALUES (?,?,?)`, ["core-model", "/tmp/core-model", Date.now()]);
    const datasetId = core.dbInsert(`INSERT INTO datasets (name, path, created_at) VALUES (?,?,?)`, ["core-dataset", "/tmp/core-dataset.csv", Date.now()]);
    assert.equal(modelId > 0, true);
    assert.equal(datasetId > 0, true);

    const createdJobId = core.createAirflowBackedJob({ dagId: "launcher_pipeline", dagRunId: "run-1", datasetName: "core-dataset", description: "desc" });
    assert.equal(core.isAirflowBackedJob(core.dbGet(`SELECT * FROM jobs WHERE id = ?`, [createdJobId])), true);
    assert.deepEqual(core.parseAirflowJobMeta(core.dbGet(`SELECT * FROM jobs WHERE id = ?`, [createdJobId]))?.dag_id, "launcher_pipeline");
    assert.equal(core.airflowJobStatus("success"), "done");
    assert.equal(core.airflowJobStatus("running"), "running");

    const orphanCount = core.markOrphanedRunningJobsFailed();
    assert.equal(orphanCount >= 1, true);

    const artifact = core.insertForecastArtifact({
      jobId: createdJobId,
      jobType: "run",
      modelName: "core-model",
      modelPath: "/tmp/core-model",
      datasetName: "core-dataset",
      artifactKind: "forecast",
      sourceFilename: "forecast.png",
      storageBucket: "outputs",
      storageKey: `job_${createdJobId}/forecast.png`,
      mimeType: "image/png",
      sizeBytes: 8,
      sha256: "abcd",
    });
    assert.equal(artifact.job_id, createdJobId);
    assert.equal(core.listForecastArtifactsForJob(createdJobId).length, 1);
    assert.equal(core.findLatestForecastArtifact("core-model", "core-dataset", "run").job_id, createdJobId);
    assert.equal(core.getForecastArtifactForJob(createdJobId).job_id, createdJobId);

    assert.equal(core.resolvedDisplayModelName("11", createdJobId, "/tmp/core-model"), "launcher_pipeline_1");
    assert.equal(core.resolveActualModelNameFromLog("train", "[train_wrapper] Running: python --model lightgbm", "fallback"), "lightgbm");
    assert.equal(core.parseActiveModelPath("[ACTIVE_MODEL] /tmp/bundle/model.joblib"), "/tmp/bundle/model.joblib");
    assert.deepEqual(core.parseStoredJsonObject("{\"a\":1}"), { a: 1 });
  } finally {
    restore();
  }
});

test("core helper branches cover metric repair, parsing, inference and recovery", async () => {
  const { core, restore, root } = loadCore();
  const originalClient = core.getMinioClient();
  const objects = new Map();
  const makeKey = (bucket, name) => `${bucket}/${name}`;
  core.__setMinioClientForTests({
    listBuckets: async () => [],
    fPutObject: async () => {},
    putObject: async () => {},
    getObject: (bucket, objectName, cb) => {
      const buf = objects.get(makeKey(bucket, objectName));
      if (!buf) {
        const err = new Error("missing object");
        if (cb) return cb(err);
        throw err;
      }
      const stream = require("stream").Readable.from([buf]);
      if (cb) return cb(null, stream);
      return stream;
    },
    statObject: async (bucket, objectName) => {
      const buf = objects.get(makeKey(bucket, objectName));
      if (!buf) throw new Error("missing object");
      return { size: buf.length };
    },
    listObjects: (bucket, prefix) => {
      const rows = [];
      for (const [key, buf] of objects.entries()) {
        if (!key.startsWith(`${bucket}/`)) continue;
        const objectName = key.slice(bucket.length + 1);
        if (prefix && !objectName.startsWith(prefix)) continue;
        rows.push({ name: objectName, size: buf.length });
      }
      return require("stream").Readable.from(rows, { objectMode: true });
    },
    removeObject: async (bucket, objectName) => {
      objects.delete(makeKey(bucket, objectName));
    },
  });

  try {
    await core.initDb();

    const csv = path.join(root, "inference.csv");
    fs.writeFileSync(csv, "date,target,feature\n2024-01-01,1,2\n");
    assert.deepEqual(core.inferTrainArgsFromCsv(csv, []), ["--target_col", "target", "--date_col", "date"]);
    assert.deepEqual(core.inferTrainArgsFromCsv(csv, ["--target_col", "custom"]), ["--date_col", "date"]);
    assert.equal(core.airflowJobStatus("success"), "done");
    assert.equal(core.airflowJobStatus("failed"), "failed");
    assert.equal(core.airflowJobStatus("queued"), "running");
    assert.equal(core.airflowJobStatus("other"), "other");
    assert.equal(core.isAirflowBackedJob({ model_path: "airflow://launcher_pipeline" }), true);
    assert.equal(core.parseAirflowJobMeta({ extra_args: "not-json" }), null);

    const modelDir = path.join(root, "pretty-model");
    fs.mkdirSync(modelDir, { recursive: true });
    fs.writeFileSync(path.join(modelDir, "config.json"), JSON.stringify({ model_name: "pretty-name" }));
    const modelId = core.dbInsert(
      `INSERT INTO models (name, path, created_at) VALUES (?,?,?)`,
      ["pretty-name", modelDir, Date.now()]
    );
    const jobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at) VALUES (?,?,?,?,?,'done',?)`,
      ["train", "12", modelDir, "dataset", "{}", Date.now()]
    );
    assert.equal(core.repairMetricModelName("12", jobId, ""), "pretty-name");
    assert.equal(core.resolvedDisplayModelName("12", jobId, ""), `pretty-name_${jobId}`);
    assert.equal(core.resolveActualModelName("train", ["--model_path", modelDir], { modelName: "fallback" }, root), "pretty-name");
    assert.equal(core.resolveActualModelName("train", ["--model", "lightgbm"], { modelName: "fallback" }, root), "lightgbm");
    assert.equal(core.resolveActualModelNameFromLog("train", "Model bundle: ./bundle/model.joblib\n[train_wrapper] Running: python --model random_forest", "fallback", root), "random_forest");

    const runningId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at) VALUES (?,?,?,?,?,'running',?)`,
      ["run", "orphan", "airflow://launcher_pipeline", "dataset", JSON.stringify({ dag_id: "launcher_pipeline", dag_run_id: "run-1" }), Date.now()]
    );
    const doneId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at) VALUES (?,?,?,?,?,'done',?)`,
      ["run", "artifact-model", path.join(root, "artifact-model"), "dataset", "{}", Date.now()]
    );
    const orphanId = 9999;
    objects.set(`outputs/job_${doneId}/forecast.png`, Buffer.from("forecast"));
    objects.set(`outputs/job_${orphanId}/forecast.png`, Buffer.from("orphan"));
    objects.set(`outputs/job_${doneId}/predictions.csv`, Buffer.from("prediction"));

    await core.recoverStartupState();

    assert.equal(core.dbGet(`SELECT status FROM jobs WHERE id = ?`, [runningId]).status, "failed");
    assert.equal(core.listForecastArtifactsForJob(doneId).length, 2);
    assert.equal(objects.has(`outputs/job_${orphanId}/forecast.png`), false);
    assert.equal(core.getForecastArtifactForJob(doneId, "forecast").source_filename, "forecast.png");
  } finally {
    core.__setMinioClientForTests(originalClient);
    restore();
  }
});
