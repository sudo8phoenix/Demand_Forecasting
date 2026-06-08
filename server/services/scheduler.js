const fs = require("fs");
const path = require("path");
const https = require("https");
const http = require("http");
const cron = require("node-cron");

function createSchedulerService(deps) {
  const {
    BUCKETS,
    assertModelPreflight,
    dbGet,
    dbRun,
    loadModelConfig,
    minioDownload,
    minioGetString,
    minioListObjects,
    normalizeDatasetPathForJob,
    procs,
    recordAccuracy,
    safeDatasetDirName,
    safeModelFolderName,
    startJob,
    inferTrainArgsFromCsv,
    parseMetrics,
    logPath,
  } = deps;

  const cronTasks = deps.cronTasks || new Map();

  function scriptSupportsModelBundlePath(scriptPath) {
    return path.basename(scriptPath || "") === "run_wrapper.py";
  }

  function activeBundlePathForRun(modelName, datasetName) {
    if (!modelName || !datasetName) return "";
    const active = dbGet(
      "SELECT bundle_path FROM active_models WHERE model_name = ? AND dataset_name = ?",
      [modelName, datasetName]
    );
    return active?.bundle_path && fs.existsSync(active.bundle_path) ? active.bundle_path : "";
  }

  async function fetchDatasetFromUrl(datasetName, url, maxRedirects = 5) {
    if (maxRedirects <= 0) throw new Error(`Too many redirects for ${url}`);
    console.log(`[scheduler] fetching dataset "${datasetName}" from ${url}`);
    const folderName = datasetName.toLowerCase().replace(/\s+/g, "-");
    const ext = url.includes(".csv") ? ".csv" : url.includes(".json") ? ".json" : ".csv";
    const tmpFile = path.join(require("os").tmpdir(), `${folderName}_fresh${ext}`);
    await new Promise((resolve, reject) => {
      const proto = url.startsWith("https") ? https : http;
      const file = fs.createWriteStream(tmpFile);
      proto.get(url, (res) => {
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
    await deps.minioUpload(BUCKETS.datasets, objectName, tmpFile);
    const localDir = path.join(deps.ROOT_DIR, "datasets", folderName);
    fs.mkdirSync(localDir, { recursive: true });
    const localFile = path.join(localDir, `latest${ext}`);
    fs.copyFileSync(tmpFile, localFile);
    fs.unlinkSync(tmpFile);
    return localFile;
  }

  async function syncModelFromMinio(modelName, localModelPath) {
    const folderName = safeModelFolderName(modelName);
    const objects = await minioListObjects(BUCKETS.models, `${folderName}/`);
    const baseObjects = objects.filter((obj) => {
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
      `[minio] synced ${syncedCount} base file(s) into ${localModelPath}` +
      (skippedExisting ? ` (${skippedExisting} existing file(s) preserved)` : "")
    );
  }

  async function syncFinetunedModelFromMinio(modelName, localModelPath, datasetName) {
    const folderName = safeModelFolderName(modelName);
    const safeDataset = safeDatasetDirName(datasetName);
    const prefix = `${folderName}/finetuned/${safeDataset}/`;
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

  async function runScheduledPipeline(modelId, datasetId, extraArgs = "", trainExtraArgs = "", runExtraArgs = "") {
    console.log(`[scheduler] pipeline starting — model=${modelId} dataset=${datasetId}`);
    const model = dbGet(`SELECT * FROM models   WHERE id = ?`, [modelId]);
    const dataset = dbGet(`SELECT * FROM datasets WHERE id = ?`, [datasetId]);
    if (!model) throw new Error("model not found");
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
      modelName: model.name,
      modelPath: runtimeModelPath,
      dataset: dataset.name,
      extraArgs,
    });
    await new Promise((resolve) => {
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
    const activeBundlePath = scriptSupportsModelBundlePath(runScript)
      ? activeBundlePathForRun(model.name, dataset.name)
      : "";
    if (activeBundlePath) runArgs.push("--model-bundle-path", activeBundlePath);
    if (effectiveRunArgs) runArgs.push(...effectiveRunArgs.split(/\s+/));
    assertModelPreflight({ modelPath: model.path, datasetPath: testPath, extraArgs: effectiveRunArgs }, runArgs);

    const runJobId = await startJob("run", runScript, runArgs, jobCwd, {
      modelName: model.name,
      modelPath: runtimeModelPath,
      dataset: dataset.name,
      extraArgs,
      fromPipeline: true,
    });
    await new Promise((resolve) => {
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

  function registerSchedule(s) {
    if (cronTasks.has(s.id)) { cronTasks.get(s.id).stop(); cronTasks.delete(s.id); }
    if (!s.enabled) return;
    if (!cron.validate(s.cron_time)) { console.error(`[scheduler] invalid cron "${s.cron_time}"`); return; }
    const task = cron.schedule(s.cron_time, () => {
      dbRun(`UPDATE schedules SET last_run=?, last_status='running' WHERE id=?`, [Date.now(), s.id]);
      runScheduledPipeline(s.model_id, s.dataset_id, s.extra_args || "", s.train_extra_args || "", s.run_extra_args || "")
        .then(() => dbRun(`UPDATE schedules SET last_status='done' WHERE id=?`, [s.id]))
        .catch((e) => { console.error(`[scheduler] error:`, e.message); dbRun(`UPDATE schedules SET last_status='failed' WHERE id=?`, [s.id]); });
    });
    cronTasks.set(s.id, task);
    console.log(`[scheduler] registered schedule ${s.id} @ "${s.cron_time}"`);
  }

  function initScheduler() {
    const rows = typeof deps.dbAll === "function" ? deps.dbAll(`SELECT * FROM schedules`) : [];
    for (const row of rows) registerSchedule(row);
  }

  function seedHardcodedDags() {
    const cfg = deps.readDagConfig ? deps.readDagConfig() : {};
    const hardcoded = [
      {
        dag_id: "launcher_pipeline",
        model_name: process.env.DEFAULT_MODEL_NAME || "",
        dataset_name: process.env.DEFAULT_DATASET_NAME || "",
        cron: cfg.launcher_pipeline?.schedule || "0 8 * * *",
        description: "Builds dataset, trains model, runs inference, records accuracy metrics",
      },
    ];
    for (const d of hardcoded) {
      const exists = dbGet(`SELECT id FROM dag_registry WHERE dag_id = ?`, [d.dag_id]);
      if (!exists) {
        dbRun(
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

  return {
    activeBundlePathForRun,
    fetchDatasetFromUrl,
    initScheduler,
    registerSchedule,
    runScheduledPipeline,
    scriptSupportsModelBundlePath,
    seedHardcodedDags,
    syncFinetunedModelFromMinio,
    syncModelFromMinio,
  };
}

module.exports = { createSchedulerService };
