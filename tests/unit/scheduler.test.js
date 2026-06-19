const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");
const { PassThrough, Readable, Writable } = require("stream");

const { createSchedulerService } = require("../../server/services/scheduler");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test("fetches datasets and syncs model bundles", async () => {
  const root = tempDir("launcher_scheduler_");
  const bucketObjects = new Map([
    [["models", "rf02", "model.joblib"].join("/"), Buffer.from("bundle")],
    [["models", "rf02", "finetuned", "m5-bundle", "model.joblib"].join("/"), Buffer.from("fine")],
  ]);
  const procs = new Map();
  const service = createSchedulerService({
    BUCKETS: { datasets: "datasets", models: "models" },
    ROOT_DIR: root,
    assertModelPreflight: () => ({}),
    dbGet: () => null,
    dbRun: () => {},
    loadModelConfig: () => ({ train_script: "train.py", run_script: "run.py", model_param: "--model", _runtimeModelValue: "value" }),
    minioDownload: async (bucket, objectName, destPath) => {
      fs.mkdirSync(path.dirname(destPath), { recursive: true });
      fs.writeFileSync(destPath, bucketObjects.get(`${bucket}/${objectName}`));
    },
    minioGetString: async () => "",
    minioListObjects: async (bucket, prefix) => [...bucketObjects.keys()]
      .filter((key) => key.startsWith(`${bucket}/${prefix}`))
      .map((key) => ({ name: key.slice(bucket.length + 1), size: bucketObjects.get(key).length })),
    minioUpload: async () => {},
    normalizeDatasetPathForJob: (value) => value,
    procs,
    recordAccuracy: () => {},
    safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    startJob: async () => 1,
    inferTrainArgsFromCsv: () => ["--target_col", "target"],
    parseMetrics: () => ({ smape: 1, wape: 2, rmse: 3 }),
    logPath: (id) => path.join(root, `job_${id}.log`),
    cronTasks: new Map(),
  });

  const originalGet = http.get;
  const originalCreateWriteStream = fs.createWriteStream;
  fs.createWriteStream = (filePath) => {
    const chunks = [];
    const writable = new Writable({
      write(chunk, encoding, callback) {
        chunks.push(Buffer.from(chunk));
        callback();
      },
    });
    writable.close = (callback) => {
      fs.mkdirSync(path.dirname(filePath), { recursive: true });
      fs.writeFileSync(filePath, Buffer.concat(chunks));
      if (typeof callback === "function") callback();
    };
    return writable;
  };
  http.get = (url, cb) => {
    const res = Readable.from([Buffer.from("a,b\n1,2\n")]);
    res.statusCode = 200;
    res.headers = {};
    process.nextTick(() => {
      cb(res);
    });
    return { on() {} };
  };

  try {
    const downloaded = await service.fetchDatasetFromUrl("demo dataset", "http://example.com/data.csv");
    assert.equal(fs.existsSync(downloaded), true);

    const modelDir = tempDir("launcher_model_dir_");
    fs.writeFileSync(path.join(modelDir, "model.joblib"), "bundle");
    fs.writeFileSync(path.join(modelDir, "model.joblib"), "bundle");
    await service.syncModelFromMinio("rf02", modelDir);
    assert.equal(fs.existsSync(path.join(modelDir, "model.joblib")), true);

    const finetuned = await service.syncFinetunedModelFromMinio("rf02", modelDir, "m5 bundle");
    assert.equal(finetuned, true);
  } finally {
    http.get = originalGet;
  }
});

test("rejects scheduled non-m5 datasets because generic train/run is disabled", async () => {
  const root = tempDir("launcher_pipeline_");
  const csv = path.join(root, "dataset.csv");
  fs.writeFileSync(csv, "target,feature\n1,2\n");
  const service = createSchedulerService({
    BUCKETS: { datasets: "datasets", models: "models" },
    ROOT_DIR: root,
    dbGet: (sql, params) => {
      if (sql.includes("FROM models")) return { id: params[0], name: "rf02", path: path.join(root, "model") };
      if (sql.includes("FROM datasets")) return { id: params[0], name: "bundle", path: csv, test_path: csv, url: "" };
      return null;
    },
    dbRun: () => {},
    loadModelConfig: () => ({ train_script: "train.py", run_script: "run.py", model_param: "--model", _runtimeModelValue: "value", _cwd: root, _folder: root }),
    minioDownload: async () => {},
    minioGetString: async () => "",
    minioListObjects: async () => [],
    minioUpload: async () => {},
    normalizeDatasetPathForJob: (value) => value,
    recordAccuracy: (modelName, datasetName, smape, wape, rmse, jobId, trainJobId) => {
      throw new Error("generic accuracy recording should not run");
    },
    safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    startJob: async (type, scriptPath, args, cwd, meta) => {
      throw new Error("generic startJob should not run");
    },
    inferTrainArgsFromCsv: () => ["--target_col", "target"],
    parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
    logPath: (id) => path.join(root, `job_${id}.log`),
    cronTasks: new Map(),
    validateM5BundlePath: () => {
      throw new Error("not an M5 bundle");
    },
  });

  await assert.rejects(
    () => service.runScheduledPipeline(1, 2, "--batch_size 2", "", "--num_samples 1"),
    /Generic train\/run wrappers have been disabled/
  );
});

test("routes scheduled m5 bundle training configs through the m5 train pipeline", async () => {
  const root = tempDir("launcher_m5_scheduled_");
  const bundleDir = path.join(root, "m5bundle");
  fs.mkdirSync(bundleDir, { recursive: true });
  fs.writeFileSync(path.join(bundleDir, "calendar_subset.csv"), "date\n");
  fs.writeFileSync(path.join(bundleDir, "sell_prices_subset.csv"), "id,price\n");
  fs.writeFileSync(path.join(bundleDir, "sales_train_validation_subset.csv"), "id,value\n");

  const seen = [];
  const service = createSchedulerService({
    BUCKETS: { datasets: "datasets", models: "models" },
    ROOT_DIR: root,
    assertModelPreflight: () => {
      throw new Error("generic preflight should not run for M5 schedules");
    },
    dbGet: (sql, params) => {
      if (sql.includes("FROM models")) return { id: params[0], name: "rf02", path: path.join(root, "model") };
      if (sql.includes("FROM datasets")) return { id: params[0], name: "m5bundle", path: bundleDir, test_path: "", url: "" };
      return null;
    },
    dbRun: () => {},
    loadModelConfig: () => ({ model_type: "pkl" }),
    minioDownload: async () => {},
    minioGetString: async () => "",
    minioListObjects: async () => [],
    minioUpload: async () => {},
    normalizeDatasetPathForJob: (value) => value,
    procs: new Map(),
    recordAccuracy: () => {},
    safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    startJob: async () => {
      throw new Error("generic startJob should not run for M5 schedules");
    },
    inferTrainArgsFromCsv: () => {
      throw new Error("csv arg inference should not run for M5 schedules");
    },
    parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
    logPath: (id) => path.join(root, `job_${id}.log`),
    cronTasks: new Map(),
    validateM5BundlePath: (candidate) => {
      assert.equal(candidate, bundleDir);
      return { path: candidate };
    },
    triggerAirflowDag: async (dagId, conf) => {
      seen.push({ dagId, conf });
      return { dag_run_id: "manual__m5_test" };
    },
    createAirflowBackedJob: (payload) => {
      seen.push({ payload });
      return 42;
    },
  });

  const jobId = await service.runScheduledPipeline(1, 2, "", "--model-type lightgbm", "");
  assert.equal(jobId, 42);
  assert.deepEqual(seen[0], {
    dagId: "m5_pipeline_train",
    conf: {
      mode: "train",
      bundle_dir: bundleDir,
      dataset_name: "m5bundle",
      model_name: "rf02",
      model_type: "lightgbm",
      run_id: seen[0].conf.run_id,
    },
  });
  assert.match(seen[0].conf.run_id, /^m5_\d+$/);
  assert.equal(seen[1].payload.dagId, "m5_pipeline_train");
  assert.equal(seen[1].payload.datasetName, "m5bundle");

  seen.length = 0;
  const fallbackJobId = await service.runScheduledPipeline(1, 2, "", "", "");
  assert.equal(fallbackJobId, 42);
  assert.equal(seen[0].conf.model_type, "hist_gradient_boosting");
});

test("routes scheduled m5 bundle joblib artifacts through the m5 inference pipeline", async () => {
  const root = tempDir("launcher_m5_artifact_scheduled_");
  const bundleDir = path.join(root, "m5bundle");
  const modelDir = path.join(root, "model");
  const modelArtifact = path.join(modelDir, "model.joblib");
  fs.mkdirSync(bundleDir, { recursive: true });
  fs.mkdirSync(modelDir, { recursive: true });
  fs.writeFileSync(path.join(bundleDir, "calendar_subset.csv"), "date\n");
  fs.writeFileSync(path.join(bundleDir, "sell_prices_subset.csv"), "id,price\n");
  fs.writeFileSync(path.join(bundleDir, "sales_train_validation_subset.csv"), "id,value\n");
  fs.writeFileSync(modelArtifact, "bundle");

  const seen = [];
  const service = createSchedulerService({
    BUCKETS: { datasets: "datasets", models: "models" },
    ROOT_DIR: root,
    dbGet: (sql, params) => {
      if (sql.includes("FROM models")) return { id: params[0], name: "rf02", path: modelDir };
      if (sql.includes("FROM datasets")) return { id: params[0], name: "m5bundle", path: bundleDir, test_path: "", url: "" };
      return null;
    },
    dbRun: () => {},
    loadModelConfig: () => ({ model_type: "pkl" }),
    minioDownload: async () => {},
    minioGetString: async () => "",
    minioListObjects: async () => [],
    minioUpload: async () => {},
    normalizeDatasetPathForJob: (value) => value,
    procs: new Map(),
    recordAccuracy: () => {},
    safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    startJob: async () => {
      throw new Error("generic startJob should not run for M5 schedules");
    },
    inferTrainArgsFromCsv: () => {
      throw new Error("csv arg inference should not run for M5 schedules");
    },
    parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
    logPath: (id) => path.join(root, `job_${id}.log`),
    cronTasks: new Map(),
    validateM5BundlePath: (candidate) => {
      assert.equal(candidate, bundleDir);
      return { path: candidate };
    },
    triggerAirflowDag: async (dagId, conf) => {
      seen.push({ dagId, conf });
      return { dag_run_id: "manual__m5_inference_test" };
    },
    createAirflowBackedJob: (payload) => {
      seen.push({ payload });
      return 43;
    },
  });

  const jobId = await service.runScheduledPipeline(1, 2);
  assert.equal(jobId, 43);
  assert.equal(seen[0].dagId, "m5_inference");
  assert.equal(seen[0].conf.mode, "inference");
  assert.equal(seen[0].conf.model_artifact, modelArtifact);
  assert.equal(seen[0].conf.model_type, "hist_gradient_boosting");
  assert.equal(seen[1].payload.dagId, "m5_inference");
});

test("covers scheduler error branches, redirects and registration fallbacks", async () => {
  const root = tempDir("launcher_scheduler_branches_");
  const csv = path.join(root, "dataset.csv");
  fs.writeFileSync(csv, "target,feature\n1,2\n");
  const modelDir = path.join(root, "model");
  fs.mkdirSync(modelDir, { recursive: true });
  fs.writeFileSync(path.join(modelDir, "model.joblib"), "bundle");
  const localModelDir = path.join(root, "local-model");
  fs.mkdirSync(localModelDir, { recursive: true });
  fs.writeFileSync(path.join(localModelDir, "model.joblib"), "keep");
  const activeBundle = path.join(root, "active-bundle.joblib");
  fs.writeFileSync(activeBundle, "active");

  const bucketObjects = new Map([
    [["models", "rf02", "model.joblib"].join("/"), Buffer.from("bundle")],
    [["models", "rf02", "finetuned", "m5-bundle", "model.joblib"].join("/"), Buffer.from("fine")],
  ]);
  const procs = new Map();
  const cronTasks = new Map();
  const state = {
    model: null,
    dataset: null,
    config: null,
    hardcodedSeen: false,
  };
  const service = createSchedulerService({
    BUCKETS: { datasets: "datasets", models: "models" },
    ROOT_DIR: root,
    assertModelPreflight: () => ({}),
    dbAll: () => [],
    dbGet: (sql, params) => {
      if (sql.includes("FROM active_models")) return params[0] === "rf02" && params[1] === "bundle" ? { bundle_path: activeBundle } : null;
      if (sql.includes("FROM models")) return state.model;
      if (sql.includes("FROM datasets")) return state.dataset;
      if (sql.includes("SELECT status FROM jobs WHERE id = ?")) return { status: "done" };
      if (sql.includes("SELECT model_name FROM jobs WHERE id = ?")) return { model_name: "rf02" };
      return null;
    },
    dbRun: () => {},
    loadModelConfig: () => state.config,
    minioDownload: async (bucket, objectName, destPath) => {
      fs.mkdirSync(path.dirname(destPath), { recursive: true });
      fs.writeFileSync(destPath, bucketObjects.get(`${bucket}/${objectName}`));
    },
    minioGetString: async () => "",
    minioListObjects: async () => [],
    minioUpload: async () => {},
    normalizeDatasetPathForJob: (value) => value,
    procs,
    recordAccuracy: () => {},
    safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
    startJob: async () => 1,
    inferTrainArgsFromCsv: () => [],
    parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
    logPath: (id) => path.join(root, `job_${id}.log`),
    cronTasks,
    validateM5BundlePath: () => {
      throw new Error("not an M5 bundle");
    },
  });

  const originalGet = http.get;
  const originalCreateWriteStream = fs.createWriteStream;
  fs.createWriteStream = (filePath) => {
    const chunks = [];
    const writable = new Writable({
      write(chunk, encoding, callback) {
        chunks.push(Buffer.from(chunk));
        callback();
      },
    });
    writable.close = (callback) => {
      fs.mkdirSync(path.dirname(filePath), { recursive: true });
      fs.writeFileSync(filePath, Buffer.concat(chunks));
      if (typeof callback === "function") callback();
    };
    return writable;
  };
  http.get = (url, cb) => {
    const response = new PassThrough();
    response.headers = {};
    if (String(url).includes("redirect")) {
      response.statusCode = 302;
      response.headers.location = "http://example.com/final.csv";
      process.nextTick(() => { cb(response); response.end(); });
      return { on() {} };
    }
    if (String(url).includes("error")) {
      response.statusCode = 500;
      process.nextTick(() => { cb(response); response.end(); });
      return { on() {} };
    }
    response.statusCode = 200;
    process.nextTick(() => {
      cb(response);
      response.end(Buffer.from("a,b\n1,2\n"));
    });
    return { on() {} };
  };

  try {
    await assert.rejects(() => service.fetchDatasetFromUrl("redirect dataset", "http://example.com/redirect.csv", 0), /Too many redirects/);
    await assert.rejects(() => service.fetchDatasetFromUrl("error dataset", "http://example.com/error.csv"), /HTTP 500/);

    await service.syncModelFromMinio("rf02", localModelDir);
    assert.equal(fs.readFileSync(path.join(localModelDir, "model.joblib"), "utf8"), "keep");
    assert.equal(await service.syncFinetunedModelFromMinio("rf02", localModelDir, "missing"), false);

    const fallbackService = createSchedulerService({
      BUCKETS: { datasets: "datasets", models: "models" },
      ROOT_DIR: root,
      assertModelPreflight: () => ({}),
      dbGet: () => null,
      dbRun: () => {},
      loadModelConfig: () => null,
      minioDownload: async () => {},
      minioGetString: async () => "",
      minioListObjects: async () => [],
      minioUpload: async () => {},
      normalizeDatasetPathForJob: (value) => value,
      procs: new Map(),
      recordAccuracy: () => {},
      safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      startJob: async () => 1,
      inferTrainArgsFromCsv: () => [],
      parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
      logPath: (id) => path.join(root, `job_${id}.log`),
      cronTasks: new Map(),
    });

    assert.equal(fallbackService.scriptSupportsModelBundlePath("run_wrapper.py"), true);
    assert.equal(fallbackService.scriptSupportsModelBundlePath("train_wrapper.py"), false);
    assert.equal(fallbackService.activeBundlePathForRun("missing", "missing"), "");

    const registerService = createSchedulerService({
      BUCKETS: { datasets: "datasets", models: "models" },
      ROOT_DIR: root,
      assertModelPreflight: () => ({}),
      dbGet: () => null,
      dbRun: () => {},
      loadModelConfig: () => null,
      minioDownload: async () => {},
      minioGetString: async () => "",
      minioListObjects: async () => [],
      minioUpload: async () => {},
      normalizeDatasetPathForJob: (value) => value,
      procs: new Map(),
      recordAccuracy: () => {},
      safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      startJob: async () => 1,
      inferTrainArgsFromCsv: () => [],
      parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
      logPath: (id) => path.join(root, `job_${id}.log`),
      cronTasks: new Map(),
    });
    registerService.registerSchedule({ id: 1, enabled: 0, cron_time: "bad" });
    registerService.registerSchedule({ id: 2, enabled: 1, cron_time: "bad" });
    assert.equal(registerService.cronTasks?.size || 0, 0);

    let seedCalls = 0;
    const seedService = createSchedulerService({
      BUCKETS: { datasets: "datasets", models: "models" },
      ROOT_DIR: root,
      assertModelPreflight: () => ({}),
      dbGet: (sql) => {
        if (sql.includes("FROM dag_registry")) return seedCalls++ > 0 ? { id: 1 } : null;
        return null;
      },
      dbRun: () => {},
      loadModelConfig: () => null,
      minioDownload: async () => {},
      minioGetString: async () => "",
      minioListObjects: async () => [],
      minioUpload: async () => {},
      normalizeDatasetPathForJob: (value) => value,
      procs: new Map(),
      recordAccuracy: () => {},
      safeDatasetDirName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      safeModelFolderName: (value) => String(value || "").replace(/\s+/g, "-").toLowerCase(),
      startJob: async () => 1,
      inferTrainArgsFromCsv: () => [],
      parseMetrics: () => ({ smape: null, wape: null, rmse: null }),
      logPath: (id) => path.join(root, `job_${id}.log`),
      cronTasks: new Map(),
      readDagConfig: () => ({ launcher_pipeline: { schedule: "0 8 * * *" } }),
    });
    seedService.seedHardcodedDags();
    seedService.seedHardcodedDags();

    state.model = null;
    state.dataset = null;
    await assert.rejects(() => service.runScheduledPipeline(1, 2), /model not found/);
    state.model = { id: 1, name: "rf02", path: modelDir };
    await assert.rejects(() => service.runScheduledPipeline(1, 2), /dataset not found/);
    state.dataset = { id: 2, name: "bundle", path: csv, test_path: csv, url: "" };
    await assert.rejects(() => service.runScheduledPipeline(1, 2), /Generic train\/run wrappers have been disabled/);
  } finally {
    http.get = originalGet;
    fs.createWriteStream = originalCreateWriteStream;
  }
});
