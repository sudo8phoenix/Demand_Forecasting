const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { Readable } = require("stream");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function loadCore() {
  const root = tempDir("launcher_core_wrappers_");
  const previous = {
    DB_PATH: process.env.DB_PATH,
    MODELS_ROOT: process.env.MODELS_ROOT,
    DATASETS_ROOT: process.env.DATASETS_ROOT,
    LOGS_DIR: process.env.LOGS_DIR,
    HOST_DAGS_PATH: process.env.HOST_DAGS_PATH,
    AIRFLOW_URL: process.env.AIRFLOW_URL,
    AIRFLOW_USERNAME: process.env.AIRFLOW_USERNAME,
    AIRFLOW_PASSWORD: process.env.AIRFLOW_PASSWORD,
    AIRFLOW_TRIGGER_RESCAN: process.env.AIRFLOW_TRIGGER_RESCAN,
  };
  process.env.DB_PATH = path.join(root, "jobs.db");
  process.env.MODELS_ROOT = path.join(root, "models");
  process.env.DATASETS_ROOT = path.join(root, "datasets");
  process.env.LOGS_DIR = path.join(root, "logs");
  process.env.HOST_DAGS_PATH = path.join(root, "dags");
  process.env.AIRFLOW_URL = "http://127.0.0.1:9199";
  process.env.AIRFLOW_USERNAME = "admin";
  process.env.AIRFLOW_PASSWORD = "admin";
  process.env.AIRFLOW_TRIGGER_RESCAN = "0";
  fs.mkdirSync(process.env.MODELS_ROOT, { recursive: true });
  fs.mkdirSync(process.env.DATASETS_ROOT, { recursive: true });
  fs.mkdirSync(process.env.LOGS_DIR, { recursive: true });
  fs.mkdirSync(process.env.HOST_DAGS_PATH, { recursive: true });
  fs.writeFileSync(path.join(process.env.HOST_DAGS_PATH, "dag_template.py.txt"), "dag=<<<DAG_ID>>>\n");
  fs.writeFileSync(path.join(process.env.HOST_DAGS_PATH, "dag_config.json"), JSON.stringify({}));
  for (const mod of ["../../server/config", "../../server/core"]) {
    delete require.cache[require.resolve(mod)];
  }
  const core = require("../../server/core");
  core.__setMinioClientForTests({
    listBuckets: async () => [],
    fPutObject: async () => {},
    putObject: async () => {},
    getObject: (bucket, objectName, cb) => {
      const stream = Readable.from([Buffer.from("x")]);
      if (cb) return cb(null, stream);
      return stream;
    },
    statObject: async () => ({ size: 1 }),
    listObjects: () => Readable.from([], { objectMode: true }),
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

test("core wrapper exports execute across the airflow, scheduler and registry surfaces", async () => {
  const { core, root, restore } = loadCore();
  const previousFetch = global.fetch;
  try {
    await core.initDb();

    global.fetch = async (url, options = {}) => {
      const parsed = new URL(String(url));
      const send = (status, body) => ({
        ok: status >= 200 && status < 300,
        status,
        json: async () => body,
        text: async () => JSON.stringify(body),
      });
      if (parsed.pathname.endsWith("/dagRuns") && String(options.method || "GET").toUpperCase() === "POST") {
        return send(200, { dag_run_id: "mock-run" });
      }
      if (parsed.pathname.includes("/dagRuns/")) {
        return send(200, { state: "success", start_date: new Date().toISOString(), end_date: new Date().toISOString() });
      }
      return send(200, { is_paused: false });
    };

    const modelDir = path.join(root, "model");
    fs.mkdirSync(path.join(modelDir, "experiments", "finetuned", "demo"), { recursive: true });
    fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
      name: "wrapper-model",
      model_type: "lightgbm",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    }, null, 2));
    fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
    fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");
    fs.writeFileSync(path.join(root, "dags", "dag_config.json"), JSON.stringify({ launcher_pipeline: { schedule: "0 8 * * *" } }));
    fs.writeFileSync(path.join(root, "dags", "dag_launcher_wrapper.py"), "schedule_interval = \"0 8 * * *\"\n");
    fs.writeFileSync(path.join(root, "model.joblib"), "bundle");
    fs.writeFileSync(path.join(root, "forecast.png"), "forecast");

    core.writeDagConfig({ launcher_pipeline: { schedule: "0 8 * * *" } });
    assert.equal(core.safeDagSegment("Demo Model!"), "demomodel");
    const cronDate = core.nextCronUtcDate("0 0 * * *");
    assert.equal(cronDate instanceof Date, true);
    const firstRun = core.firstRunUtcFromIst("8", "30", "am", "1-5");
    assert.equal(firstRun instanceof Date, true);
    assert.equal(core.isSystemDagId("launcher_pipeline"), true);
    const dagFile = core.writeDagFile({
      dagId: "launcher_wrapper",
      modelName: "wrapper-model",
      datasetName: "demo",
      datasetPath: path.join(root, "dataset.csv"),
      cron: "0 8 * * *",
      createdAt: new Date().toISOString(),
    });
    assert.equal(fs.existsSync(dagFile), true);
    assert.equal(core.deleteDagFiles("launcher_wrapper"), true);
    assert.equal(core.removeDagConfigEntry("launcher_pipeline"), true);
    await core.triggerAirflowDagRescan("launcher_wrapper");
    await core.triggerAirflowDag("launcher_wrapper", { demo: true });
    assert.equal(core.scriptSupportsModelBundlePath("run_wrapper.py"), true);
    assert.equal(core.activeBundlePathForRun("wrapper-model", "demo"), "");
    assert.equal(core.registerSchedule({ id: 1, enabled: 0, cron_time: "0 8 * * *" }), undefined);

    const modelId = core.dbInsert(`INSERT INTO models (name, path, created_at) VALUES (?,?,?)`, ["wrapper-model", modelDir, Date.now()]);
    const datasetId = core.dbInsert(`INSERT INTO datasets (name, path, created_at) VALUES (?,?,?)`, ["demo", path.join(root, "dataset.csv"), Date.now()]);
    core.dbRun(`INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at) VALUES (?,?,?,?,?,'running',?)`, ["train", "wrapper-model", modelDir, "demo", "{}", Date.now()]);
    const activeJob = core.dbGet(`SELECT * FROM jobs ORDER BY id DESC LIMIT 1`);
    core.resolveAccuracyDisplayRow({ model_name: "wrapper-model", dataset_name: "demo", job_id: activeJob.id, train_job_id: activeJob.id, recorded_at: Date.now() });
    core.recordAccuracy("11", "demo", 1, 2, 3, activeJob.id, activeJob.id);
    core.createAirflowBackedJob({ dagId: "launcher_pipeline", dagRunId: "run-1", datasetName: "demo", description: "desc" });
    core.isAirflowBackedJob(core.dbGet(`SELECT * FROM jobs WHERE id = ?`, [activeJob.id]));
    core.parseAirflowJobMeta(core.dbGet(`SELECT * FROM jobs WHERE id = ?`, [activeJob.id]));
    core.airflowJobStatus("queued");
    core.findForecastImage(activeJob.id, modelDir, Date.now() - 1000, "train");
    core.parseActiveModelPath("[ACTIVE_MODEL] /tmp/model.joblib");
    core.promoteTrainedModel(activeJob.id, "demo", modelDir, root, "[ACTIVE_MODEL] /tmp/model.joblib", Date.now() - 1000, "wrapper-model");
    core.discoverLocalModels();
    core.markOrphanedRunningJobsFailed();
    core.recoverStartupState();
    assert.equal(modelId > 0 && datasetId > 0, true);
  } finally {
    global.fetch = previousFetch;
    restore();
  }
});
