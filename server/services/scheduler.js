const fs = require("fs");
const path = require("path");
const https = require("https");
const http = require("http");
const cron = require("node-cron");

const M5_MODEL_TYPES = new Set(["hist_gradient_boosting", "random_forest", "lightgbm", "xgboost", "chronos_2"]);
const DEFAULT_M5_MODEL_TYPE = "hist_gradient_boosting";

function createSchedulerService(deps) {
  const {
    BUCKETS,
    dbGet,
    dbRun,
    loadModelConfig,
    minioDownload,
    minioListObjects,
    normalizeDatasetPathForJob,
    safeDatasetDirName,
    safeModelFolderName,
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

    let isM5Bundle = false;
    if (freshDataPath && typeof deps.validateM5BundlePath === "function") {
      try {
        deps.validateM5BundlePath(freshDataPath);
        isM5Bundle = true;
      } catch (_) {}
    }
    if (!isM5Bundle) {
      throw new Error(
        "Scheduled pipelines only support M5 bundle datasets. " +
        "Generic train/run wrappers have been disabled for schedules."
      );
    }

    if (typeof deps.triggerAirflowDag !== "function" || typeof deps.createAirflowBackedJob !== "function") {
      throw new Error("M5 scheduled datasets require Airflow-backed M5 pipeline support.");
    }
    const cfg = loadModelConfig(model.path) || {};
    const requestedModelType = resolveM5ModelType(cfg, extraArgs, trainExtraArgs);
    const modelArtifact = resolveM5ModelArtifact(model.path);
    if (modelArtifact) {
      const conf = {
        mode: "inference",
        bundle_dir: freshDataPath,
        dataset_name: dataset.name,
        model_name: model.name,
        model_type: requestedModelType,
        model_artifact: modelArtifact,
        run_id: `m5_${Date.now()}`,
      };
      const data = await deps.triggerAirflowDag("m5_inference", conf);
      const jobId = deps.createAirflowBackedJob({
        dagId: "m5_inference",
        dagRunId: data.dag_run_id,
        modelName: model.name || "m5_inference",
        datasetName: dataset.name || "m5_bundle",
        description: `Airflow DAG m5_inference run ${data.dag_run_id}`,
        conf,
      });
      console.log(`[scheduler] routed M5 scheduled artifact through m5_inference job=${jobId}`);
      return jobId;
    }

    const conf = {
      mode: "train",
      bundle_dir: freshDataPath,
      dataset_name: dataset.name,
      model_name: model.name,
      model_type: requestedModelType,
      run_id: `m5_${Date.now()}`,
    };
    const data = await deps.triggerAirflowDag("m5_pipeline_train", conf);
    const jobId = deps.createAirflowBackedJob({
      dagId: "m5_pipeline_train",
      dagRunId: data.dag_run_id,
      modelName: model.name || "m5_pipeline_train",
      datasetName: dataset.name || "m5_bundle",
      description: `Airflow DAG m5_pipeline_train run ${data.dag_run_id}`,
      conf,
    });
    console.log(`[scheduler] routed M5 scheduled dataset through m5_pipeline_train job=${jobId}`);
    return jobId;
  }

  function argValueFromExtraArgs(extraArgs = "", names = []) {
    const parts = String(extraArgs || "").trim().split(/\s+/).filter(Boolean);
    for (let i = 0; i < parts.length; i++) {
      if (names.includes(parts[i])) return parts[i + 1] || "";
    }
    return "";
  }

  function resolveM5ModelType(cfg = {}, extraArgs = "", trainExtraArgs = "") {
    const explicit = String(
      argValueFromExtraArgs(trainExtraArgs, ["--model-type", "--model_type"])
      || argValueFromExtraArgs(extraArgs, ["--model-type", "--model_type"])
      || ""
    ).trim();
    if (explicit) {
      if (!M5_MODEL_TYPES.has(explicit)) {
        throw new Error(`Invalid M5 model type "${explicit}". Expected one of: ${[...M5_MODEL_TYPES].join(", ")}`);
      }
      return explicit;
    }

    const configured = String(cfg.model_type || "").trim();
    return M5_MODEL_TYPES.has(configured) ? configured : DEFAULT_M5_MODEL_TYPE;
  }

  function resolveM5ModelArtifact(modelPath) {
    const raw = String(modelPath || "").trim();
    if (!raw || !fs.existsSync(raw)) return "";
    const stat = fs.statSync(raw);
    if (stat.isFile()) {
      return [".joblib", ".pkl", ".pickle"].includes(path.extname(raw).toLowerCase()) ? raw : "";
    }
    if (!stat.isDirectory()) return "";

    for (const name of ["model.joblib", "model_bundle.joblib", "model.pkl", "model.pickle"]) {
      const candidate = path.join(raw, name);
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
    }
    const jobArtifactsDir = path.join(raw, "job_artifacts");
    if (fs.existsSync(jobArtifactsDir) && fs.statSync(jobArtifactsDir).isDirectory()) {
      for (const name of ["model.joblib", "model_bundle.joblib", "model.pkl", "model.pickle"]) {
        const candidate = path.join(jobArtifactsDir, name);
        if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
      }
    }
    return "";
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
