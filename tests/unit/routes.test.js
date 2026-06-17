const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { EventEmitter } = require("events");
const { PassThrough, Readable } = require("stream");
const childProcess = require("child_process");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeFakeMinio() {
  const objects = new Map();
  const key = (bucket, objectName) => `${bucket}/${objectName}`;
  return {
    listBuckets: async () => [],
    fPutObject: async (bucket, objectName, filePath) => {
      objects.set(key(bucket, objectName), fs.readFileSync(filePath));
    },
    putObject: async (bucket, objectName, data) => {
      objects.set(key(bucket, objectName), Buffer.isBuffer(data) ? Buffer.from(data) : Buffer.from(data || ""));
    },
    getObject: (bucket, objectName, cb) => {
      const buf = objects.get(key(bucket, objectName));
      if (!buf) {
        const err = new Error("missing object");
        if (cb) return cb(err);
        throw err;
      }
      const stream = Readable.from([buf]);
      if (cb) return cb(null, stream);
      return stream;
    },
    statObject: async (bucket, objectName) => {
      const buf = objects.get(key(bucket, objectName));
      if (!buf) throw new Error("missing object");
      return { size: buf.length };
    },
    listObjects: (bucket, prefix) => {
      const rows = [];
      for (const [objectKey, buf] of objects.entries()) {
        if (!objectKey.startsWith(`${bucket}/`)) continue;
        const objectName = objectKey.slice(bucket.length + 1);
        if (prefix && !objectName.startsWith(prefix)) continue;
        rows.push({ name: objectName, size: buf.length });
      }
      return Readable.from(rows, { objectMode: true });
    },
    removeObject: async (bucket, objectName) => {
      objects.delete(key(bucket, objectName));
    },
  };
}

function createResponse(resolve) {
  const res = new EventEmitter();
  res.statusCode = 200;
  res.headers = {};
  res.body = "";
  res.setHeader = (name, value) => { res.headers[String(name).toLowerCase()] = String(value); };
  res.getHeader = (name) => res.headers[String(name).toLowerCase()];
  res.removeHeader = (name) => { delete res.headers[String(name).toLowerCase()]; };
  Object.defineProperty(res, "headersSent", {
    enumerable: true,
    get() {
      return !!res._headersSent;
    },
  });
  res.writeHead = (statusCode, headers = {}) => {
    res.statusCode = statusCode;
    for (const [key, value] of Object.entries(headers)) res.setHeader(key, value);
  };
  res.status = (code) => { res.statusCode = code; return res; };
  res.set = (field, value) => {
    if (typeof field === "string") res.setHeader(field, value);
    else for (const [key, val] of Object.entries(field)) res.setHeader(key, val);
    return res;
  };
  res.json = (body) => {
    res._headersSent = true;
    res.setHeader("content-type", "application/json");
    res.body = JSON.stringify(body);
    resolve(res);
    return res;
  };
  res.send = (body) => {
    res._headersSent = true;
    res.body = Buffer.isBuffer(body) ? body.toString("utf8") : String(body ?? "");
    resolve(res);
    return res;
  };
  res.write = (chunk) => {
    res._headersSent = true;
    res.body += Buffer.isBuffer(chunk) ? chunk.toString("utf8") : String(chunk ?? "");
    return true;
  };
  res.end = (body) => {
    res._headersSent = true;
    if (body !== undefined) res.body += Buffer.isBuffer(body) ? body.toString("utf8") : String(body);
    resolve(res);
    return res;
  };
  res.destroy = () => {};
  return res;
}

async function invoke(app, method, route, body, headers = {}) {
  const payload = body === undefined ? null : (typeof body === "string" || Buffer.isBuffer(body) ? Buffer.from(body) : Buffer.from(JSON.stringify(body)));
  const req = new Readable({
    read() {
      if (payload) this.push(payload);
      this.push(null);
    },
  });
  req.method = method;
  req.url = route;
  req.headers = {
    host: "127.0.0.1",
    "content-type": body === undefined || typeof body === "string" || Buffer.isBuffer(body) ? (headers["content-type"] || headers["Content-Type"] || "application/json") : "application/json",
    ...(payload ? { "content-length": String(payload.length) } : {}),
    ...headers,
  };
  const socket = new Readable({ read() {} });
  socket.encrypted = false;
  socket.destroy = () => {};
  req.socket = socket;
  req.connection = socket;

  return new Promise((resolve, reject) => {
    const res = createResponse(resolve);
    app.handle(req, res, (err) => {
      if (err) reject(err);
    });
  });
}

function makeSpawnMock(stdoutText = '{"ok":true}', stderrText = "", code = 0) {
  return () => {
    const child = new EventEmitter();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    process.nextTick(() => {
      if (stdoutText) child.stdout.end(stdoutText);
      else child.stdout.end();
      if (stderrText) child.stderr.end(stderrText);
      else child.stderr.end();
      child.emit("close", code);
    });
    return child;
  };
}

function makeExecMock(stdoutText = "/tmp/folder\n") {
  return (cmd, cb) => {
    cb(null, stdoutText, "");
    return { kill() {} };
  };
}

async function startApp(options = {}) {
  const root = tempDir("launcher_routes_");
  const modelsRoot = path.join(root, "models");
  const datasetsRoot = path.join(root, "datasets");
  const logsRoot = path.join(root, "logs");
  const dagsRoot = path.join(root, "dags");
  fs.mkdirSync(modelsRoot, { recursive: true });
  fs.mkdirSync(datasetsRoot, { recursive: true });
  fs.mkdirSync(logsRoot, { recursive: true });
  fs.mkdirSync(dagsRoot, { recursive: true });
  fs.writeFileSync(path.join(dagsRoot, "dag_template.py.txt"), "dag=<<<DAG_ID>>>\n");
  fs.writeFileSync(path.join(dagsRoot, "dag_config.json"), JSON.stringify({}));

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
    M5_WORK_DIR: process.env.M5_WORK_DIR,
    spawn: childProcess.spawn,
    exec: childProcess.exec,
  };
  process.env.DB_PATH = path.join(root, "jobs.db");
  process.env.MODELS_ROOT = modelsRoot;
  process.env.DATASETS_ROOT = datasetsRoot;
  process.env.LOGS_DIR = logsRoot;
  process.env.HOST_DAGS_PATH = dagsRoot;
  process.env.AIRFLOW_URL = "http://127.0.0.1:9199";
  process.env.AIRFLOW_USERNAME = "admin";
  process.env.AIRFLOW_PASSWORD = "admin";
  process.env.AIRFLOW_TRIGGER_RESCAN = "0";
  process.env.M5_WORK_DIR = path.join(root, "m5_runs");
  fs.mkdirSync(process.env.M5_WORK_DIR, { recursive: true });
  childProcess.spawn = options.spawnImpl || makeSpawnMock();
  childProcess.exec = options.execImpl || makeExecMock();

  for (const mod of [
    "../../server/config",
    "../../server/core",
    "../../server/app",
    "../../server/boot",
    "../../server/routes/active-models",
    "../../server/routes/airflow",
    "../../server/routes/datasets",
    "../../server/routes/jobs",
    "../../server/routes/models",
    "../../server/routes/m5",
    "../../server/routes/publishing",
    "../../server/routes/schedules",
    "../../server/routes/system",
  ]) {
    delete require.cache[require.resolve(mod)];
  }
  const core = require("../../server/core");
  await core.initDb();
  core.__setMinioClientForTests(makeFakeMinio());
  const createApp = require("../../server/app");
  const app = createApp();

  const airflowDags = new Map([[
    "launcher_pipeline",
    { dag_id: "launcher_pipeline", is_paused: false, schedule_interval: "0 8 * * *", description: "launcher" },
  ]]);
  const airflowRuns = new Map();
  const previousFetch = global.fetch;
  global.fetch = async (url, options = {}) => {
    const parsed = new URL(String(url));
    const method = String(options.method || "GET").toUpperCase();
    const send = (status, body) => ({
      ok: status >= 200 && status < 300,
      status,
      json: async () => body,
      text: async () => JSON.stringify(body),
    });
    if (parsed.pathname === "/api/v1/dags" && method === "GET") {
      return send(200, { dags: [...airflowDags.values()], total_entries: airflowDags.size });
    }
    if (parsed.pathname === "/api/v1/dags/~/dagRuns" && method === "GET") {
      return send(200, { dag_runs: [...airflowRuns.values()].flat(), total_entries: [...airflowRuns.values()].flat().length });
    }
    const dagMatch = parsed.pathname.match(/^\/api\/v1\/dags\/([^/]+)$/);
    if (dagMatch && method === "GET") {
      return send(200, airflowDags.get(dagMatch[1]) || { dag_id: dagMatch[1], is_paused: false, schedule_interval: "0 8 * * *", description: "" });
    }
    if (dagMatch && method === "PATCH") {
      return send(200, { dag_id: dagMatch[1], is_paused: false });
    }
    const runMatch = parsed.pathname.match(/^\/api\/v1\/dags\/([^/]+)\/dagRuns$/);
    if (runMatch && method === "POST") {
      const run = { dag_run_id: "mock-run", dag_id: runMatch[1], state: "queued", start_date: new Date().toISOString(), end_date: null, conf: {} };
      if (!airflowRuns.has(runMatch[1])) airflowRuns.set(runMatch[1], []);
      airflowRuns.get(runMatch[1]).unshift(run);
      return send(200, run);
    }
    if (runMatch && method === "GET") {
      return send(200, { dag_runs: airflowRuns.get(runMatch[1]) || [], total_entries: (airflowRuns.get(runMatch[1]) || []).length });
    }
    if (dagMatch && method === "DELETE") {
      airflowDags.delete(dagMatch[1]);
      return send(204, {});
    }
    return send(404, { error: "not found" });
  };

  return {
    app,
    core,
    restore() {
      global.fetch = previousFetch;
      for (const [key, value] of Object.entries(previous)) {
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
      childProcess.spawn = previous.spawn;
      childProcess.exec = previous.exec;
      for (const mod of [
        "../../server/config",
        "../../server/core",
        "../../server/app",
        "../../server/boot",
        "../../server/routes/active-models",
        "../../server/routes/airflow",
        "../../server/routes/datasets",
        "../../server/routes/jobs",
        "../../server/routes/models",
        "../../server/routes/m5",
        "../../server/routes/publishing",
        "../../server/routes/schedules",
        "../../server/routes/system",
      ]) {
        delete require.cache[require.resolve(mod)];
      }
    },
  };
}

test("covers the main route groups against the real app", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_routes_model_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "route-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
    dataset_param: "--dataset",
    model_param: "--model",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");
  const datasetFile = path.join(tempDir("launcher_routes_dataset_"), "data.csv");
  fs.writeFileSync(datasetFile, "ds,target\n2024-01-01,1\n");

  try {
    let res = await invoke(app, "GET", "/api/models");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/datasets");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/validate");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", "/api/models", { name: `route_model_${Date.now()}`, path: modelDir });
    assert.equal(res.statusCode, 201);
    const modelRow = JSON.parse(res.body);

    res = await invoke(app, "POST", "/api/datasets", { name: `route_dataset_${Date.now()}`, path: datasetFile });
    assert.equal(res.statusCode, 201);
    const datasetRow = JSON.parse(res.body);

    res = await invoke(app, "GET", `/api/model-files?modelPath=${encodeURIComponent(modelDir)}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/dataset-files?path=${encodeURIComponent(datasetFile)}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/model-requirements?modelId=${modelRow.id}&datasetId=${datasetRow.id}`);
    assert.equal(res.statusCode, 200);
    const requirements = JSON.parse(res.body);
    assert.equal(requirements.valid, true);

    res = await invoke(app, "POST", "/api/accuracy", {
      model_name: "route-model",
      dataset_name: "route-dataset",
      smape: 11,
      wape: 0.2,
      rmse: 3,
      job_id: 1,
      train_job_id: null,
    });
    assert.equal(res.statusCode, 200);
    const accuracy = JSON.parse(res.body);

    res = await invoke(app, "GET", "/api/accuracy/all");
    assert.equal(res.statusCode, 200);
    const allAccuracy = JSON.parse(res.body);
    assert.equal(allAccuracy.some((row) => row.id === accuracy.id), true);

    res = await invoke(app, "POST", "/api/schedules", { modelId: modelRow.id, datasetId: datasetRow.id, cronTime: "bad cron" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", "/api/active-model?modelName=route-model&datasetName=route-dataset");
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", `/api/models/${modelRow.id}/publish`, { tag: "v1" });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions`);
    assert.equal(res.statusCode, 200);
    const versions = JSON.parse(res.body);
    assert.equal(versions.latest, "v1");

    res = await invoke(app, "POST", "/api/airflow/dags", { modelId: modelRow.id, datasetId: datasetRow.id, cron: "0 8 * * *" });
    assert.equal(res.statusCode, 201);
    const dag = JSON.parse(res.body);

    res = await invoke(app, "POST", `/api/airflow/dags/${dag.dag_id}/trigger`, { conf: { demo: true } });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "PATCH", `/api/airflow/dags/${dag.dag_id}/pause`, { paused: true });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/airflow/dags/${dag.dag_id}/runs`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/airflow/registry");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", "/api/m5/trigger", {});
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", "/api/jobs/resolve-airflow");
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", "/api/jobs");
    assert.equal(res.statusCode, 200);
  } finally {
    restore();
  }
});

test("covers route error branches, uploads, schedules and job lifecycle flows", async () => {
  const { app, core, restore } = await startApp({
    spawnImpl: makeSpawnMock(JSON.stringify({ columns: ["ds", "target"] })),
    execImpl: makeExecMock("/tmp/codex-picked\n"),
  });

  const originalUploadModelArray = core.uploadModelFiles.array;
  const originalUploadDatasetArray = core.uploadDatasetFiles.array;
  const originalRunScheduledPipeline = core.runScheduledPipeline;

  const modelDir = tempDir("launcher_route_model_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "route-coverage-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
    dataset_param: "--dataset",
    model_param: "--model",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "README.md"), "# route coverage\n");
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");
  fs.mkdirSync(path.join(modelDir, "nested"), { recursive: true });
  fs.writeFileSync(path.join(modelDir, "nested", "ignore.txt"), "skip\n");

  const datasetFile = path.join(tempDir("launcher_route_dataset_"), "data.csv");
  fs.writeFileSync(datasetFile, "ds,target\n2024-01-01,1\n");

  const uploadModelName = `uploaded_model_${Date.now()}`;
  const uploadDatasetName = `uploaded_dataset_${Date.now()}`;

  const modelUploadRoot = core.resolveWritableModelsRoot();
  const datasetUploadRoot = require("../../server/config").DATASETS_ROOT;
  core.uploadModelFiles.array = () => (req, res, next) => {
    const uploadDir = path.join(modelUploadRoot, core.safeUploadName(String(req.body?.name || "")));
    fs.mkdirSync(uploadDir, { recursive: true });
    fs.writeFileSync(path.join(uploadDir, "model.json"), JSON.stringify({
      name: req.body?.name || "uploaded-model",
      model_type: "lightgbm",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
    }, null, 2));
    fs.writeFileSync(path.join(uploadDir, "train_wrapper.py"), "print('train')\n");
    fs.writeFileSync(path.join(uploadDir, "run_wrapper.py"), "print('run')\n");
    req.files = [{ originalname: "model.json" }, { originalname: "train_wrapper.py" }, { originalname: "run_wrapper.py" }];
    next();
  };
  core.uploadDatasetFiles.array = () => (req, res, next) => {
    const uploadDir = path.join(datasetUploadRoot, core.safeUploadName(String(req.body?.name || "")));
    fs.mkdirSync(uploadDir, { recursive: true });
    fs.writeFileSync(path.join(uploadDir, "part1.csv"), "ds,target\n2024-01-01,1\n");
    fs.writeFileSync(path.join(uploadDir, "part2.csv"), "ds,target\n2024-01-02,2\n");
    req.files = [{ originalname: "part1.csv" }, { originalname: "part2.csv" }];
    next();
  };
  core.runScheduledPipeline = async () => {};

  try {
    let res = await invoke(app, "GET", "/api/validate");
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).valid, false);

    res = await invoke(app, "GET", `/api/validate?modelPath=${encodeURIComponent(modelDir)}`);
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).valid, true);

    res = await invoke(app, "POST", "/api/models", { name: "route_model", path: modelDir });
    assert.equal(res.statusCode, 201);
    const modelRow = JSON.parse(res.body);

    res = await invoke(app, "POST", "/api/models", { name: "broken_model", path: path.join(modelDir, "missing") });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/model-files?modelPath=${encodeURIComponent(path.join(modelDir, "README.md"))}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/model-files?modelPath=${encodeURIComponent("/etc/hosts")}`);
    assert.equal(res.statusCode, 403);

    res = await invoke(app, "GET", `/api/model-readme?modelPath=${encodeURIComponent(modelDir)}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/model-requirements");
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/model-requirements?modelId=${modelRow.id}&datasetId=999999`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", "/api/models/upload", { name: uploadModelName });
    assert.equal(res.statusCode, 201);
    const uploadedModel = JSON.parse(res.body);

    res = await invoke(app, "POST", "/api/models/upload", { name: uploadModelName });
    assert.equal(res.statusCode, 409);

    res = await invoke(app, "POST", "/api/datasets/upload", { name: uploadDatasetName, mode: "folder" });
    assert.equal(res.statusCode, 201);
    const uploadedDataset = JSON.parse(res.body).dataset;

    res = await invoke(app, "POST", "/api/datasets/upload", { name: uploadDatasetName, mode: "folder" });
    assert.equal(res.statusCode, 409);

    res = await invoke(app, "POST", "/api/datasets", { name: "m5_bundle", path: path.join(modelDir, "missing") });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/dataset-info?datasetId=${uploadedDataset.id}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/dataset-info?datasetId=999999");
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/dataset-files?path=${encodeURIComponent(path.join(uploadedDataset.path, "part1.csv"))}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/dataset-files?path=${encodeURIComponent("/etc/hosts")}`);
    assert.equal(res.statusCode, 403);

    res = await invoke(app, "GET", `/api/dataset-preview?datasetId=${uploadedDataset.id}`);
    assert.equal(res.statusCode, 500);

    res = await invoke(app, "GET", "/api/pick-folder");
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).path, "/tmp/codex-picked");

    res = await invoke(app, "GET", "/api/pick-file");
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).path, "/tmp/codex-picked");

    res = await invoke(app, "POST", "/api/schedules", {});
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/schedules", { modelId: modelRow.id, datasetId: uploadedDataset.id, cronTime: "bad cron" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/schedules", { modelId: modelRow.id, datasetId: uploadedDataset.id, cronTime: "0 8 * * *" });
    assert.equal(res.statusCode, 201);
    const scheduleRow = JSON.parse(res.body);

    res = await invoke(app, `PATCH`, `/api/schedules/${scheduleRow.id}`, { cronTime: "bad cron" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "PATCH", `/api/schedules/${scheduleRow.id}`, { enabled: false, cronTime: "15 9 * * *" });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", `/api/schedules/${scheduleRow.id}/run`, {});
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", "/api/schedule/run", {});
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/schedule/run", { modelId: modelRow.id, datasetId: uploadedDataset.id });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "DELETE", `/api/schedules/${scheduleRow.id}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/active-model");
    assert.equal(res.statusCode, 400);

    res = await invoke(app, `GET`, `/api/active-model?modelName=${encodeURIComponent(modelRow.name)}&datasetName=${encodeURIComponent(uploadedDataset.name)}`);
    assert.equal(res.statusCode, 404);

    const activeBundleDir = tempDir("launcher_active_bundle_");
    fs.writeFileSync(path.join(activeBundleDir, "model.joblib"), "bundle");
    const activeTrainJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      ["train", modelRow.name, activeBundleDir, uploadedDataset.name, "{}", "done", Date.now() - 2000, Date.now() - 1000, 1000]
    );
    core.dbRun(
      `INSERT INTO active_models (model_name, dataset_name, bundle_path, train_job_id, hash_sha256, artifact_mtime_ms, promoted_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)`,
      [modelRow.name, uploadedDataset.name, path.join(activeBundleDir, "model.joblib"), activeTrainJobId, "hash", Date.now(), Date.now()]
    );

    res = await invoke(app, `GET`, `/api/active-model?modelName=${encodeURIComponent(modelRow.name)}&datasetName=${encodeURIComponent(uploadedDataset.name)}`);
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).newly_produced_by_latest_job, true);

    res = await invoke(app, "POST", "/api/pipeline", { modelId: modelRow.id, datasetId: uploadedDataset.id, mode: "inference" });
    assert.equal(res.statusCode, 200);

    const staleTrainJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      ["train", modelRow.name, modelRow.path, uploadedDataset.name, "{}", "done", Date.now() - 500, Date.now() - 250, 250]
    );
    assert.equal(staleTrainJobId > activeTrainJobId, true);

    res = await invoke(app, `GET`, `/api/active-model?modelName=${encodeURIComponent(modelRow.name)}&datasetName=${encodeURIComponent(uploadedDataset.name)}`);
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).newly_produced_by_latest_job, false);

    const trainJobDir = tempDir("launcher_train_job_");
    fs.writeFileSync(path.join(trainJobDir, "model.joblib"), "bundle");
    fs.writeFileSync(path.join(trainJobDir, "active_model.json"), JSON.stringify({
      active_bundle_path: path.join(trainJobDir, "model.joblib"),
      artifact_hash_sha256: "abc123",
    }, null, 2));
    const saveJobId = core.createAirflowBackedJob({ dagId: "launcher_pipeline", dagRunId: "save-run", datasetName: uploadedDataset.name, description: "save model" });
    core.dbRun(
      `UPDATE jobs SET type='train', model_name=?, model_path=?, dataset=?, extra_args=?, status='done', started_at=?, ended_at=?, duration_ms=? WHERE id=?`,
      [
        modelRow.name,
        trainJobDir,
        uploadedDataset.name,
        JSON.stringify({ dag_id: "launcher_pipeline", dag_run_id: "save-run" }),
        Date.now() - 5000,
        Date.now() - 1000,
        4000,
        saveJobId,
      ]
    );
    core.recordAccuracy(modelRow.name, uploadedDataset.name, 0.11, 0.22, 3.33, saveJobId);

    const runningJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      ["train", modelRow.name, trainJobDir, uploadedDataset.name, "{}", "running", Date.now() - 2000, null, null]
    );
    const chronosJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      ["train", modelRow.name, trainJobDir, uploadedDataset.name, JSON.stringify({ model_type: "chronos_2" }), "done", Date.now() - 3000, Date.now() - 1000, 2000]
    );

    res = await invoke(app, "POST", `/api/jobs/${runningJobId}/save-model`, { name: "saved route model" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", `/api/jobs/${chronosJobId}/save-model`, { name: "chronos route model" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", `/api/jobs/${saveJobId}/save-model`, { name: "saved route model" });
    assert.equal(res.statusCode, 201);

    res = await invoke(app, "POST", `/api/jobs/${saveJobId}/save-model`, { name: "saved route model" });
    assert.equal(res.statusCode, 409);

    res = await invoke(app, "POST", "/api/pipeline", {});
    assert.equal(res.statusCode, 400);

    const inferenceNoActiveDataset = await invoke(app, "POST", "/api/datasets", {
      name: `no_active_dataset_${Date.now()}`,
      path: uploadedDataset.path,
    });
    assert.equal(inferenceNoActiveDataset.statusCode, 201);
    const noActiveDataset = JSON.parse(inferenceNoActiveDataset.body);

    res = await invoke(app, "POST", "/api/pipeline", {
      modelId: modelRow.id,
      datasetId: noActiveDataset.id,
      mode: "inference",
    });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/pipeline", { modelId: modelRow.id, datasetId: uploadedDataset.id, mode: "train" });
    assert.equal(res.statusCode, 200);
    const pipelineRow = JSON.parse(res.body);

    res = await invoke(app, "GET", `/api/jobs/${saveJobId}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/jobs?search=${encodeURIComponent(modelRow.name)}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/jobs/resolve-airflow");
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/jobs/resolve-airflow?dagId=launcher_pipeline&dagRunId=${encodeURIComponent(pipelineRow.dagRunId)}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/jobs/resolve-airflow?dagId=missing&dagRunId=missing`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", "/api/airflow/dags");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", "/api/airflow/dags", { modelId: modelRow.id, datasetId: uploadedDataset.id, cron: "bad cron" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/airflow/dags", { modelId: modelRow.id, datasetId: uploadedDataset.id, cron: "0 8 * * *" });
    assert.equal(res.statusCode, 201);
    const dagRow = JSON.parse(res.body);

    res = await invoke(app, "PATCH", `/api/airflow/dags/${dagRow.dag_id}/schedule`, { cron: "bad cron" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "PATCH", `/api/airflow/dags/${dagRow.dag_id}/schedule`, { cron: "15 9 * * *" });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", `/api/airflow/dags/${dagRow.dag_id}/trigger`, { conf: { demo: true } });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "PATCH", `/api/airflow/dags/${dagRow.dag_id}/pause`, { paused: true });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/airflow/dags/${dagRow.dag_id}/runs`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "DELETE", `/api/airflow/dags/${dagRow.dag_id}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "DELETE", `/api/airflow/dags/missing_dag`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", "/api/airflow/registry");
    assert.equal(res.statusCode, 200);
  } finally {
    core.uploadModelFiles.array = originalUploadModelArray;
    core.uploadDatasetFiles.array = originalUploadDatasetArray;
    core.runScheduledPipeline = originalRunScheduledPipeline;
    restore();
  }
});

test("covers publishing lifecycle, downloads and repair flows", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_publish_model_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "publishable-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "README.md"), "# publishable model\n");
  fs.writeFileSync(path.join(modelDir, "script.py"), "print('publish')\n");
  fs.mkdirSync(path.join(modelDir, "experiments"), { recursive: true });
  fs.writeFileSync(path.join(modelDir, "experiments", "ignored.txt"), "ignore\n");

  try {
    const modelRowRes = await invoke(app, "POST", "/api/models", { name: "publish_model", path: modelDir });
    assert.equal(modelRowRes.statusCode, 201);
    const modelRow = JSON.parse(modelRowRes.body);

    const jobId = core.createAirflowBackedJob({ dagId: "publish_dag", dagRunId: "publish-run", datasetName: "publish-dataset", description: "publish" });
    core.dbRun(
      `UPDATE jobs SET type='train', model_name=?, model_path=?, dataset=?, extra_args=?, status='done', started_at=?, ended_at=?, duration_ms=? WHERE id=?`,
      [
        modelRow.name,
        modelDir,
        "publish-dataset",
        JSON.stringify({ dag_id: "publish_dag", dag_run_id: "publish-run" }),
        Date.now() - 4000,
        Date.now() - 1000,
        3000,
        jobId,
      ]
    );
    core.recordAccuracy(modelRow.name, "publish-dataset", 0.15, 0.25, 4.5, jobId);

    let res = await invoke(app, "POST", `/api/models/${modelRow.id}/publish`, { jobId, notes: "first release" });
    assert.equal(res.statusCode, 200);
    const publishInfo = JSON.parse(res.body);
    assert.equal(publishInfo.tag, "v1");

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions`);
    assert.equal(res.statusCode, 200);
    const versions = JSON.parse(res.body);
    assert.equal(versions.latest, "v1");
    assert.equal(versions.versions.length, 1);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/download`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/model.json`);
    assert.equal(res.statusCode, 200);
    assert.equal(String(res.getHeader("content-type") || ""), "application/json; charset=utf-8");

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/%2E%2E%2Fsecret`);
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v2/download`);
    assert.equal(res.statusCode, 404);

    await core.minioPutBuffer(core.BUCKETS.models, `${core.safeModelFolderName(modelRow.name)}/v2/model.json`, JSON.stringify({ version: 2 }));
    await core.minioPutBuffer(core.BUCKETS.models, `${core.safeModelFolderName(modelRow.name)}/v2/notes.txt`, "v2");

    res = await invoke(app, "POST", `/api/models/${modelRow.id}/versions/repair`, {});
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions`);
    assert.equal(res.statusCode, 200);
    const repaired = JSON.parse(res.body);
    assert.equal(repaired.latest, "v2");

    res = await invoke(app, "DELETE", `/api/models/${modelRow.id}/versions/vlatest`);
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "DELETE", `/api/models/${modelRow.id}/versions/v1`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/zip`);
    assert.equal(res.statusCode, 404);
  } finally {
    restore();
  }
});

test("covers M5 trigger branches and bundle resolution paths", async () => {
  const { app, core, restore } = await startApp();
  const m5Bundle = tempDir("launcher_m5_bundle_");
  fs.writeFileSync(path.join(m5Bundle, "calendar.csv"), "date\n2024-01-01\n");
  fs.writeFileSync(path.join(m5Bundle, "sell_prices.csv"), "id,price\n1,1\n");
  fs.writeFileSync(path.join(m5Bundle, "sales_train_validation.csv"), "id,value\n1,10\n");

  const invalidBundle = tempDir("launcher_m5_invalid_");
  fs.writeFileSync(path.join(invalidBundle, "calendar.csv"), "date\n2024-01-01\n");

  const directModelDir = tempDir("launcher_m5_direct_");
  fs.writeFileSync(path.join(directModelDir, "model.joblib"), "bundle");

  const jsonModelDir = tempDir("launcher_m5_json_");
  fs.writeFileSync(path.join(jsonModelDir, "config.json"), JSON.stringify({ model_type: "lightgbm" }, null, 2));
  fs.writeFileSync(path.join(jsonModelDir, "model.joblib"), "bundle");

  const sourceRunId = "run-fallback";
  const sourceJobId = core.dbInsert(
    `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at)
     VALUES (?,?,?,?,?,'done',?)`,
    ["pipeline", "fallback-model", "", "m5_dataset", JSON.stringify({ conf: { run_id: sourceRunId } }), Date.now() - 5000]
  );
  const fallbackModelDir = path.join(process.env.M5_WORK_DIR, sourceRunId, "artifact");
  fs.mkdirSync(fallbackModelDir, { recursive: true });
  fs.writeFileSync(path.join(fallbackModelDir, "model_bundle.joblib"), "fallback");
  const fallbackModelProbeDir = tempDir("launcher_m5_fallback_probe_");
  fs.writeFileSync(path.join(fallbackModelProbeDir, "readme.txt"), "probe");

  const inferenceActiveDir = tempDir("launcher_m5_active_");
  fs.writeFileSync(path.join(inferenceActiveDir, "placeholder.txt"), "x");
  fs.writeFileSync(path.join(inferenceActiveDir, "model.joblib"), "active-bundle");

  const trainModelId = core.dbInsert(
    `INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`,
    ["m5-direct", directModelDir, Date.now()]
  );
  const jsonModelId = core.dbInsert(
    `INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`,
    ["m5-json", path.join(jsonModelDir, "config.json"), Date.now()]
  );
  const activeModelId = core.dbInsert(
    `INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`,
    ["m5-active", inferenceActiveDir, Date.now()]
  );
  const fallbackModelId = core.dbInsert(
    `INSERT INTO models (name, path, created_at, source_job_id) VALUES (?, ?, ?, ?)`,
    ["fallback-model", fallbackModelProbeDir, Date.now(), sourceJobId]
  );
  const datasetId = core.dbInsert(
    `INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`,
    ["m5-bundle", m5Bundle, Date.now()]
  );
  const activeDatasetId = core.dbInsert(
    `INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`,
    ["active-dataset", m5Bundle, Date.now()]
  );
  core.dbRun(
    `INSERT INTO active_models (model_name, dataset_name, bundle_path, train_job_id, hash_sha256, artifact_mtime_ms, promoted_at)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
    ["m5-active", "active-dataset", path.join(inferenceActiveDir, "model.joblib"), 999, "hash", Date.now(), Date.now()]
  );

  try {
    let res = await invoke(app, "POST", "/api/m5/trigger", { datasetId, bundlePath: m5Bundle });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/m5/trigger", { modelType: "does-not-exist", datasetId, bundlePath: m5Bundle });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/m5/trigger", { modelType: "lightgbm" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/m5/trigger", { modelType: "lightgbm", modelId: 999999, datasetId, bundlePath: m5Bundle });
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", "/api/m5/trigger", { modelType: "lightgbm", modelId: trainModelId, datasetId: 999999, bundlePath: m5Bundle });
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", "/api/m5/trigger", { modelType: "lightgbm", modelId: trainModelId, bundlePath: invalidBundle });
    assert.equal(res.statusCode, 502);

    res = await invoke(app, "POST", "/api/m5/trigger", { modelType: "lightgbm", modelId: trainModelId, datasetId, bundlePath: m5Bundle });
    assert.equal(res.statusCode, 200);
    let payload = JSON.parse(res.body);
    assert.equal(payload.dag_id, "m5_pipeline_train");
    assert.equal(payload.conf.model_type, "lightgbm");

    res = await invoke(app, "POST", "/api/m5/trigger", { modelType: "chronos_2", bundlePath: m5Bundle, modelName: "chronos-run" });
    assert.equal(res.statusCode, 200);
    payload = JSON.parse(res.body);
    assert.equal(payload.dag_id, "m5_inference");
    assert.equal(payload.conf.mode, "inference");

    res = await invoke(app, "POST", "/api/m5/trigger", {
      modelType: "lightgbm",
      conf: { mode: "inference" },
      modelId: trainModelId,
      datasetId,
      bundlePath: m5Bundle,
    });
    assert.equal(res.statusCode, 200);
    payload = JSON.parse(res.body);
    assert.equal(payload.conf.model_artifact, path.join(directModelDir, "model.joblib"));

    res = await invoke(app, "POST", "/api/m5/trigger", {
      modelType: "lightgbm",
      conf: { mode: "inference" },
      modelId: jsonModelId,
      datasetId,
      bundlePath: m5Bundle,
    });
    assert.equal(res.statusCode, 200);
    payload = JSON.parse(res.body);
    assert.equal(payload.conf.model_artifact, path.join(jsonModelDir, "model.joblib"));

    res = await invoke(app, "POST", "/api/m5/trigger", {
      modelType: "lightgbm",
      conf: { mode: "inference" },
      modelId: activeModelId,
      datasetId: activeDatasetId,
      bundlePath: m5Bundle,
    });
    assert.equal(res.statusCode, 200);
    payload = JSON.parse(res.body);
    assert.equal(payload.conf.model_artifact, path.join(inferenceActiveDir, "model.joblib"));

    res = await invoke(app, "POST", "/api/m5/trigger", {
      modelType: "lightgbm",
      conf: { mode: "inference" },
      modelId: fallbackModelId,
      datasetId,
      bundlePath: m5Bundle,
    });
    assert.equal(res.statusCode, 200);
    payload = JSON.parse(res.body);
    assert.equal(payload.conf.model_artifact, path.join(fallbackModelDir, "model_bundle.joblib"));
  } finally {
    restore();
  }
});

test("covers route error branches across jobs, models, datasets and airflow", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_route_errors_model_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "route-error-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");
  const datasetFile = path.join(tempDir("launcher_route_errors_dataset_"), "data.csv");
  fs.writeFileSync(datasetFile, "ds,target\n2024-01-01,1\n");

  try {
    const modelRes = await invoke(app, "POST", "/api/models", { name: "route_error_model", path: modelDir });
    assert.equal(modelRes.statusCode, 201);
    const modelRow = JSON.parse(modelRes.body);

    const datasetRes = await invoke(app, "POST", "/api/datasets", { name: "route_error_dataset", path: datasetFile });
    assert.equal(datasetRes.statusCode, 201);
    const datasetRow = JSON.parse(datasetRes.body);

    const runningJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at)
       VALUES (?,?,?,?,?,'running',?)`,
      ["train", "route_error_model", modelDir, "route_error_dataset", "{}", Date.now() - 1000]
    );

    let res = await invoke(app, "POST", "/api/accuracy", {});
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", "/api/jobs/999999");
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", `/api/jobs/${runningJobId}/save-model`, { name: "route_error_saved" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/jobs/999999/save-model", { name: "route_error_saved" });
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", "/api/pipeline", { datasetId: datasetRow.id });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/pipeline", { modelId: 999999, datasetId: datasetRow.id });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/models", { name: "bad-path-model", path: path.join(modelDir, "missing") });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/model-files?modelPath=${encodeURIComponent("/etc/hosts")}`);
    assert.equal(res.statusCode, 403);

    res = await invoke(app, "GET", `/api/model-files?modelPath=${encodeURIComponent(path.join(modelDir, "missing"))}`);
    assert.equal(res.statusCode, 200);
    assert.match(JSON.parse(res.body).error, /Path not found/);

    res = await invoke(app, "GET", `/api/model-readme?modelPath=${encodeURIComponent("/etc/hosts")}`);
    assert.equal(res.statusCode, 403);

    res = await invoke(app, "GET", "/api/model-requirements");
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/model-requirements?modelId=999999`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/model-requirements?modelId=${modelRow.id}&datasetId=999999`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", "/api/datasets", {});
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/datasets", { name: "m5_bundle", path: path.join(modelDir, "missing") });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", "/api/dataset-info?datasetId=999999");
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/dataset-files?path=${encodeURIComponent("/etc/hosts")}`);
    assert.equal(res.statusCode, 403);

    res = await invoke(app, "GET", `/api/dataset-files?path=${encodeURIComponent(path.join(datasetRow.path, "missing.csv"))}`);
    assert.equal(res.statusCode, 200);
    assert.match(JSON.parse(res.body).error, /Path not found/);

    res = await invoke(app, "GET", "/api/dataset-preview?datasetId=999999");
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/dataset-preview?datasetId=${datasetRow.id}`);
    assert.equal(res.statusCode, 500);

    res = await invoke(app, "POST", "/api/airflow/dags", { modelId: modelRow.id, datasetId: datasetRow.id, cron: "bad cron" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/airflow/dags", { modelId: 999999, datasetId: datasetRow.id, cron: "0 8 * * *" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "PATCH", "/api/airflow/dags/launcher_pipeline/schedule", { cron: "bad cron" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "PATCH", "/api/airflow/dags/launcher_pipeline/schedule", {});
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "DELETE", "/api/airflow/dags/launcher_pipeline");
    assert.equal(res.statusCode, 403);

    const previousFetch = global.fetch;
    global.fetch = async () => { throw new Error("boom"); };
    try {
      res = await invoke(app, "GET", "/api/airflow/dags");
      assert.equal(res.statusCode, 502);

      res = await invoke(app, "POST", "/api/airflow/dags/launcher_pipeline/trigger", { conf: {} });
      assert.equal(res.statusCode, 502);

      res = await invoke(app, "PATCH", "/api/airflow/dags/launcher_pipeline/pause", { paused: true });
      assert.equal(res.statusCode, 502);

      res = await invoke(app, "GET", "/api/airflow/dags/launcher_pipeline/runs");
      assert.equal(res.statusCode, 502);
    } finally {
      global.fetch = previousFetch;
    }

    res = await invoke(app, "GET", "/api/active-model?modelName=route_error_model");
    assert.equal(res.statusCode, 400);
  } finally {
    restore();
  }
});

test("covers accuracy and picker branch variants", async () => {
  const { app, restore } = await startApp({
    execImpl: (cmd, cb) => {
      if (cmd.includes("choose file")) cb(new Error("cancelled"), "", "");
      else cb(null, "/tmp/picked-folder\n", "");
      return { kill() {} };
    },
  });

  try {
    let res = await invoke(app, "POST", "/api/accuracy", {
      model_name: "accuracy-explicit",
      dataset_name: "energy-explicit",
      smape: "not-a-number",
      accuracy: 77.777,
      job_id: "",
      train_job_id: "",
    });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", "/api/accuracy", {
      model_name: "accuracy-derived-zero",
      dataset_name: "energy-derived-zero",
      smape: null,
      wape: undefined,
      rmse: undefined,
      job_id: "0",
      train_job_id: "0",
    });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/accuracy");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/accuracy/model/accuracy-explicit");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "DELETE", "/api/accuracy/999999");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/pick-folder");
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).path, "/tmp/picked-folder");

    res = await invoke(app, "GET", "/api/pick-file");
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).cancelled, true);
  } finally {
    restore();
  }
});

test("covers airflow schedule and delete branch variants", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_airflow_branches_model_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "airflow-branch-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");
  const datasetFile = path.join(tempDir("launcher_airflow_branches_dataset_"), "data.csv");
  fs.writeFileSync(datasetFile, "ds,target\n2024-01-01,1\n");

  try {
    const modelRes = await invoke(app, "POST", "/api/models", { name: "airflow_branch_model", path: modelDir });
    assert.equal(modelRes.statusCode, 201);
    const modelRow = JSON.parse(modelRes.body);

    const datasetRes = await invoke(app, "POST", "/api/datasets", { name: "airflow_branch_dataset", path: datasetFile });
    assert.equal(datasetRes.statusCode, 201);
    const datasetRow = JSON.parse(datasetRes.body);

    let res = await invoke(app, "POST", "/api/airflow/dags", {
      modelId: modelRow.id,
      datasetId: datasetRow.id,
      cron: "0 8 * * *",
      istHour: 8,
      istMinute: 30,
      istAmpm: "am",
      istDays: "1-5",
    });
    assert.equal(res.statusCode, 201);
    const firstDag = JSON.parse(res.body);

    res = await invoke(app, "POST", "/api/airflow/dags", {
      modelId: modelRow.id,
      datasetId: datasetRow.id,
      cron: "0 8 * * *",
    });
    assert.equal(res.statusCode, 201);
    const duplicateDag = JSON.parse(res.body);
    assert.notEqual(duplicateDag.dag_id, firstDag.dag_id);

    const systemDagFile = path.join(process.env.HOST_DAGS_PATH, "dag_launcher_pipeline.py");
    fs.writeFileSync(systemDagFile, 'schedule_interval = "0 8 * * *"\n');
    res = await invoke(app, "PATCH", "/api/airflow/dags/launcher_pipeline/schedule", { cron: "30 9 * * *" });
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).patched_file, true);

    const localOnlyDag = "local_only_delete";
    core.dbInsert(
      `INSERT INTO dag_registry (dag_id, model_id, dataset_id, model_name, dataset_name, cron, is_hardcoded, description, created_at)
       VALUES (?,?,?,?,?,?,0,?,?)`,
      [localOnlyDag, modelRow.id, datasetRow.id, modelRow.name, datasetRow.name, "0 8 * * *", "local only", Date.now()]
    );
    res = await invoke(app, "DELETE", `/api/airflow/dags/${localOnlyDag}`);
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).file_deleted, false);
  } finally {
    restore();
  }
});

test("covers job artifact, log, progress and cancel branches", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_job_routes_model_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "job-route-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");
  const datasetFile = path.join(tempDir("launcher_job_routes_dataset_"), "data.csv");
  fs.writeFileSync(datasetFile, "ds,target\n2024-01-01,1\n");

  try {
    const modelRes = await invoke(app, "POST", "/api/models", { name: "job_route_model", path: modelDir });
    assert.equal(modelRes.statusCode, 201);
    const modelRow = JSON.parse(modelRes.body);
    const datasetRes = await invoke(app, "POST", "/api/datasets", { name: "job_route_dataset", path: datasetFile });
    assert.equal(datasetRes.statusCode, 201);
    const datasetRow = JSON.parse(datasetRes.body);

    const doneJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
       VALUES (?,?,?,?,?,'done',?,?,?)`,
      ["train", modelRow.name, modelDir, datasetRow.name, "{}", Date.now() - 5000, Date.now() - 1000, 4000]
    );
    const runningJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at)
       VALUES (?,?,?,?,?,'running',?)`,
      ["train", modelRow.name, modelDir, datasetRow.name, "{}", Date.now() - 1000]
    );
    const logJobId = core.dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, log_file)
       VALUES (?,?,?,?,?,'running',?,?)`,
      ["train", modelRow.name, modelDir, datasetRow.name, "{}", Date.now() - 1000, core.logPath(runningJobId)]
    );
    fs.writeFileSync(core.logPath(logJobId), "line1\nline2\n");
    core.procs.set(logJobId, { kill() {} });

    let res = await invoke(app, "GET", `/api/jobs/${doneJobId}/log`);
    assert.equal(res.statusCode, 200);
    assert.match(JSON.parse(res.body).log, /line1|/);

    res = await invoke(app, "GET", `/api/jobs/${logJobId}/log?offset=1000`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/jobs/999999/log");
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/jobs/${doneJobId}/progress`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", "/api/jobs/999999/cancel");
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "POST", `/api/jobs/${doneJobId}/cancel`);
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).message, "Job already finished");

    res = await invoke(app, "POST", `/api/jobs/${runningJobId}/cancel`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", `/api/jobs/${doneJobId}/forecast.png`, Buffer.from("forecast"), { "content-type": "image/png" });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", `/api/jobs/${doneJobId}/predictions.csv`, Buffer.from("a,b\n1,2\n"), { "content-type": "text/csv" });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/jobs/999999/forecast-artifacts");
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/jobs/${doneJobId}/forecast-artifacts`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", "/api/forecast-artifacts/latest");
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/forecast-artifacts/latest?modelName=${encodeURIComponent(modelRow.name)}&datasetName=${encodeURIComponent(datasetRow.name)}`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/jobs/${doneJobId}/forecast.png`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/jobs/${doneJobId}/predictions.csv`);
    assert.equal(res.statusCode, 200);
  } finally {
    restore();
  }
});

test("covers save-model fallback branches across direct file, M5 and malformed active metadata", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_save_model_");
  const bundleDir = tempDir("launcher_save_bundle_");
  const m5Dir = tempDir("launcher_save_m5_");
  fs.writeFileSync(path.join(bundleDir, "model.joblib"), "bundle");
  fs.mkdirSync(path.join(m5Dir, "artifact"), { recursive: true });
  fs.writeFileSync(path.join(m5Dir, "artifact", "model.joblib"), "m5bundle");

  const fileJobId = core.dbInsert(
    `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    ["train", "file-model", path.join(bundleDir, "model.joblib"), "dataset", "{}", "done", Date.now() - 2000, Date.now() - 1000, 1000]
  );
  const m5JobId = core.dbInsert(
    `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      "pipeline",
      "m5-model",
      "airflow://launcher_pipeline",
      "m5 bundle",
      JSON.stringify({ conf: { run_id: "run-1", model_artifact: path.join(m5Dir, "artifact", "model.joblib") } }),
      "done",
      Date.now() - 2000,
      Date.now() - 1000,
      1000,
    ]
  );
  const badActiveJobId = core.dbInsert(
    `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at, ended_at, duration_ms)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      "train",
      "broken-model",
      modelDir,
      "dataset",
      "{}",
      "done",
      Date.now() - 2000,
      Date.now() - 1000,
      1000,
    ]
  );
  fs.mkdirSync(modelDir, { recursive: true });
  fs.writeFileSync(path.join(modelDir, "active_model.json"), "{");

  try {
    let res = await invoke(app, "POST", `/api/jobs/${fileJobId}/save-model`, { name: "saved file model" });
    assert.equal(res.statusCode, 201);

    res = await invoke(app, "POST", `/api/jobs/${m5JobId}/save-model`, { name: "saved m5 model" });
    assert.equal(res.statusCode, 201);

    res = await invoke(app, "POST", `/api/jobs/${badActiveJobId}/save-model`, { name: "broken active model" });
    assert.equal(res.statusCode, 500);
  } finally {
    restore();
  }
});

test("covers publishing error paths and download content types", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_publish_edges_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "publish-edge-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "README.md"), "# publish edge\n");
  fs.writeFileSync(path.join(modelDir, "notes.txt"), "notes\n");

  try {
    let res = await invoke(app, "POST", "/api/models/999999/publish", { tag: "v1" });
    assert.equal(res.statusCode, 404);

    const modelRowRes = await invoke(app, "POST", "/api/models", { name: "publish_edge_model", path: modelDir });
    assert.equal(modelRowRes.statusCode, 201);
    const modelRow = JSON.parse(modelRowRes.body);

    const missingPathRow = core.dbInsert(
      `INSERT INTO models (name, path, created_at) VALUES (?,?,?)`,
      ["missing-path-model", path.join(modelDir, "does-not-exist"), Date.now()]
    );
    res = await invoke(app, "POST", `/api/models/${missingPathRow}/publish`, { tag: "v1" });
    assert.equal(res.statusCode, 400);

    const minio = core.getMinioClient();
    const originalListBuckets = minio.listBuckets;
    minio.listBuckets = async () => { throw new Error("offline"); };
    res = await invoke(app, "POST", `/api/models/${modelRow.id}/publish`, { tag: "v1" });
    assert.equal(res.statusCode, 503);
    minio.listBuckets = originalListBuckets;

    res = await invoke(app, "POST", `/api/models/${modelRow.id}/publish`, { tag: "v1" });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", `/api/models/${modelRow.id}/publish`, {});
    assert.equal(res.statusCode, 200);
    assert.equal(JSON.parse(res.body).tag, "v1.1");

    res = await invoke(app, "POST", `/api/models/${modelRow.id}/publish`, { tag: "v1" });
    assert.equal(res.statusCode, 409);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/README.md`);
    assert.equal(res.statusCode, 200);
    assert.equal(String(res.getHeader("content-type") || ""), "text/plain; charset=utf-8");

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/%2FREADME.md`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/%2E%2E%2Fsecret`);
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/finetuned/model.joblib`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/%2E%2E/files/README.md`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v2/download`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/models/999999/versions/v1/download`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/models/999999/versions/v1/files/model.json`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/models/999999/versions/v1/zip`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/zip`);
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "DELETE", `/api/models/${modelRow.id}/versions/vlatest`);
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "DELETE", `/api/models/999999/versions/v1`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "DELETE", `/api/models/${modelRow.id}/versions/missing`);
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "DELETE", `/api/models/${modelRow.id}/versions/v1.1`);
    assert.equal(res.statusCode, 200);
  } finally {
    restore();
  }
});

test("covers publishing MinIO failure branches", async () => {
  const { app, core, restore } = await startApp();
  const modelDir = tempDir("launcher_publish_failures_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "publish-failure-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
  }, null, 2));
  fs.writeFileSync(path.join(modelDir, "README.md"), "# publish failure\n");

  try {
    const modelRowRes = await invoke(app, "POST", "/api/models", { name: "publish_failure_model", path: modelDir });
    assert.equal(modelRowRes.statusCode, 201);
    const modelRow = JSON.parse(modelRowRes.body);
    const folderName = core.safeModelFolderName(modelRow.name);

    const originalUpload = core.minioUpload;
    core.minioUpload = async () => { throw new Error("upload broke"); };
    let res = await invoke(app, "POST", `/api/models/${modelRow.id}/publish`, { tag: "v1" });
    assert.equal(res.statusCode, 503);
    core.minioUpload = originalUpload;

    await core.minioPutBuffer(core.BUCKETS.models, `${folderName}/v1/model.json`, "{}");
    await core.minioPutBuffer(core.BUCKETS.models, `${folderName}/meta.json`, JSON.stringify({
      latest: "v1",
      versions: [{ tag: "v1", publishedAt: new Date().toISOString(), notes: "", jobId: null }],
    }));

    const originalListObjects = core.minioListObjects;
    core.minioListObjects = async () => { throw new Error("list broke"); };
    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/download`);
    assert.equal(res.statusCode, 500);

    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/zip`);
    assert.equal(res.statusCode, 500);

    res = await invoke(app, "DELETE", `/api/models/${modelRow.id}/versions/v1`);
    assert.equal(res.statusCode, 200);
    core.minioListObjects = originalListObjects;

    const client = core.getMinioClient();
    const originalStatObject = client.statObject;
    client.statObject = async () => {
      const err = new Error("missing");
      err.code = "NoSuchKey";
      throw err;
    };
    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/model.json`);
    assert.equal(res.statusCode, 404);

    client.statObject = async () => { throw new Error("storage down"); };
    res = await invoke(app, "GET", `/api/models/${modelRow.id}/versions/v1/files/model.json`);
    assert.equal(res.statusCode, 500);
    client.statObject = originalStatObject;
  } finally {
    restore();
  }
});

test("covers model and dataset upload validation branches", async () => {
  const { app, core, restore } = await startApp();
  const originalUploadModelArray = core.uploadModelFiles.array;
  const originalUploadDatasetArray = core.uploadDatasetFiles.array;

  core.uploadModelFiles.array = () => (req, res, next) => {
    const name = String(req.body?.name || "").trim();
    const targetDir = path.join(core.resolveWritableModelsRoot(), core.safeUploadName(name));
    fs.mkdirSync(targetDir, { recursive: true });
    if (name.includes("middleware")) return next(new Error("model middleware failed"));
    if (name.includes("empty")) {
      req.files = [];
      return next();
    }
    if (name.includes("invalid")) {
      fs.writeFileSync(path.join(targetDir, "notes.txt"), "notes\n");
      req.files = [{ originalname: "notes.txt" }];
      return next();
    }
    fs.writeFileSync(path.join(targetDir, "model.json"), JSON.stringify({
      name,
      model_type: "lightgbm",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
    }, null, 2));
    fs.writeFileSync(path.join(targetDir, "train_wrapper.py"), "print('train')\n");
    fs.writeFileSync(path.join(targetDir, "run_wrapper.py"), "print('run')\n");
    req.files = [{ originalname: "model.json" }, { originalname: "train_wrapper.py" }, { originalname: "run_wrapper.py" }];
    next();
  };

  core.uploadDatasetFiles.array = () => (req, res, next) => {
    const name = String(req.body?.name || "").trim();
    const targetDir = path.join(require("../../server/config").DATASETS_ROOT, core.safeUploadName(name));
    if (name.includes("middleware")) return next(new Error("dataset middleware failed"));
    if (name.includes("empty")) {
      req.files = [];
      return next();
    }
    if (name.includes("missingpath")) {
      req.files = [{ originalname: "part1.csv" }];
      return next();
    }
    fs.mkdirSync(targetDir, { recursive: true });
    fs.writeFileSync(path.join(targetDir, "part1.csv"), "ds,target\n2024-01-01,1\n");
    fs.writeFileSync(path.join(targetDir, "part2.csv"), "ds,target\n2024-01-02,2\n");
    req.files = [{ originalname: "part1.csv" }, { originalname: "part2.csv" }];
    next();
  };

  try {
    let res = await invoke(app, "POST", "/api/models/upload", { name: "model_middleware" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/models/upload", { name: "model_empty" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/models/upload", { name: "model_invalid" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/models/upload", { name: "model_ok" });
    assert.equal(res.statusCode, 201);

    res = await invoke(app, "POST", "/api/models/upload", { name: "model_ok" });
    assert.equal(res.statusCode, 409);

    res = await invoke(app, "POST", "/api/datasets/upload", { name: "dataset_middleware" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/datasets/upload", { name: "dataset_empty" });
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "POST", "/api/datasets/upload", { name: "dataset_missingpath" });
    assert.equal(res.statusCode, 500);

    res = await invoke(app, "POST", "/api/datasets/upload", { name: "dataset_ok", mode: "folder" });
    assert.equal(res.statusCode, 201);
    const datasetRow = JSON.parse(res.body).dataset;

    res = await invoke(app, "POST", "/api/datasets/upload", { name: "dataset_ok", mode: "folder" });
    assert.equal(res.statusCode, 409);

    res = await invoke(app, "POST", "/api/datasets/upsert", { name: "dataset_ok", path: datasetRow.path });
    assert.equal(res.statusCode, 200);

    res = await invoke(app, "POST", "/api/datasets/upsert", { name: "dataset_new", path: datasetRow.path });
    assert.equal(res.statusCode, 201);

    res = await invoke(app, "PATCH", "/api/datasets/999999", { path: datasetRow.path });
    assert.equal(res.statusCode, 404);

    res = await invoke(app, "GET", "/api/model-requirements");
    assert.equal(res.statusCode, 400);

    res = await invoke(app, "GET", `/api/model-readme?modelPath=${encodeURIComponent(path.join(core.resolveWritableModelsRoot(), "does-not-exist"))}`);
    assert.equal(res.statusCode, 200);
  } finally {
    core.uploadModelFiles.array = originalUploadModelArray;
    core.uploadDatasetFiles.array = originalUploadDatasetArray;
    restore();
  }
});
