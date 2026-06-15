const express = require("express");
const fs = require("fs");
const path = require("path");

module.exports = function createM5Router(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();
  const ALLOWED_MODEL_TYPES = new Set(["hist_gradient_boosting", "xgboost", "random_forest", "lightgbm", "chronos_2"]);
  const M5_WORK_DIR = process.env.M5_WORK_DIR || "/app/m5_runs";

  function parseJobRunId(jobId) {
    if (!jobId) return "";
    const job = core.dbGet(`SELECT extra_args FROM jobs WHERE id = ?`, [parseInt(jobId, 10)]);
    const meta = core.parseStoredJsonObject?.(job?.extra_args);
    const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
    return String(conf.run_id || meta?.run_id || "").trim();
  }

  function findLatestMatchingTrainRunId(modelName, datasetName) {
    const jobs = core.dbAll(
      `SELECT id, extra_args, started_at FROM jobs WHERE type = 'pipeline' ORDER BY started_at DESC, id DESC LIMIT 200`
    );
    for (const job of jobs) {
      const meta = core.parseStoredJsonObject?.(job?.extra_args);
      const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
      const mode = String(conf.mode || meta?.mode || "").toLowerCase();
      if (mode && mode !== "train") continue;
      if (String(conf.model_name || meta?.model_name || "").trim() !== String(modelName || "").trim()) continue;
      if (datasetName && String(conf.dataset_name || meta?.dataset_name || "").trim() !== String(datasetName || "").trim()) continue;
      const runId = String(conf.run_id || meta?.run_id || "").trim();
      if (runId) return runId;
    }
    return "";
  }

  function resolveCandidateBundle(candidateDir) {
    if (!candidateDir || !fs.existsSync(candidateDir) || !fs.statSync(candidateDir).isDirectory()) return "";
    const preferred = ["model.joblib", "model_bundle.joblib", "model.pkl", "model.pickle"];
    for (const name of preferred) {
      const fp = path.join(candidateDir, name);
      if (fs.existsSync(fp) && fs.statSync(fp).isFile()) return fp;
    }
    const generic = fs.readdirSync(candidateDir).find((name) => /\.(joblib|pkl)$/i.test(name));
    return generic ? path.join(candidateDir, generic) : "";
  }

  function resolveM5InferenceArtifact(selectedModel, datasetName) {
    const modelPath = String(selectedModel?.path || "").trim();
    if (modelPath && fs.existsSync(modelPath)) {
      const stat = fs.statSync(modelPath);
      if (stat.isFile()) {
        const ext = path.extname(modelPath).toLowerCase();
        if (ext === ".joblib" || ext === ".pkl") return modelPath;
        if (ext === ".json") {
          const sibling = resolveCandidateBundle(path.dirname(modelPath));
          if (sibling) return sibling;
        }
      } else if (stat.isDirectory()) {
        const direct = resolveCandidateBundle(modelPath);
        if (direct) return direct;
      }
    }

    const active = core.dbGet(
      `SELECT * FROM active_models WHERE model_name = ? AND dataset_name = ?`,
      [selectedModel?.name || "", datasetName || ""]
    );
    if (active?.bundle_path && fs.existsSync(active.bundle_path)) return active.bundle_path;

    const sourceJobId = selectedModel?.source_job_id || selectedModel?.job_id || null;
    const runId = parseJobRunId(sourceJobId);
    const latestRunId = findLatestMatchingTrainRunId(selectedModel?.name || "", datasetName || "");
    const finalRunId = latestRunId || runId;
    if (finalRunId) {
      const candidateRoots = [
        path.join(M5_WORK_DIR, finalRunId, "artifact"),
        path.join(M5_WORK_DIR, finalRunId),
      ];
      for (const root of candidateRoots) {
        const candidate = resolveCandidateBundle(root);
        if (candidate) return candidate;
      }
    }
    return "";
  }

  router.post("/api/m5/trigger", async (req, res) => {
    try {
      const conf = { ...(req.body.conf || {}) };
      let selectedModel = null;
      const requestedModelType = String(req.body.modelType || conf.model_type || "").trim();
      const isChronosZeroShot = requestedModelType === "chronos_2";
      let mode = String(req.body.conf?.mode || conf.mode || "train").trim() || "train";
      if (isChronosZeroShot && mode === "train") mode = "inference";
      conf.mode = mode;
      if (mode === "inference") {
        const rawModelId = String(req.body.modelId || "").trim();
        if (rawModelId) {
          selectedModel = core.dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(rawModelId, 10)]);
          if (!selectedModel) return res.status(404).json({ error: `Model not found: ${rawModelId}` });
          if (!selectedModel.path) return res.status(404).json({ error: `Selected model artifact folder does not exist: ${selectedModel.path}` });
          conf.model_name = selectedModel.name;
        } else if (!isChronosZeroShot) {
          return res.status(400).json({ error: "modelId is required for M5 inference" });
        }
      } else if (req.body.modelId) {
        selectedModel = core.dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(req.body.modelId, 10)]);
        if (!selectedModel) return res.status(404).json({ error: `Model not found: ${req.body.modelId}` });
        if (!conf.model_name) conf.model_name = selectedModel.name;
      }
      if (req.body.modelName && !conf.model_name) conf.model_name = String(req.body.modelName).trim();
      if (isChronosZeroShot && !conf.model_name) {
        conf.model_name = "Chronos-2 Zero-Shot";
      }
      if (mode !== "inference" && !req.body.modelId) {
        if (!requestedModelType) {
          return res.status(400).json({ error: "modelType is required for fresh M5 runs" });
        }
      }
      if (requestedModelType) {
        if (!ALLOWED_MODEL_TYPES.has(requestedModelType)) {
          return res.status(400).json({ error: `Unsupported modelType: ${requestedModelType}` });
        }
        conf.model_type = requestedModelType;
      }
      if (req.body.datasetId) {
        const ds = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [parseInt(req.body.datasetId, 10)]);
        if (!ds) return res.status(404).json({ error: "Dataset not found" });
        core.validateM5BundlePath(ds.path);
        conf.bundle_dir = ds.path;
        conf.dataset_name = ds.name;
      } else if (req.body.bundlePath || req.body.bundle_dir) {
        const validated = core.validateM5BundlePath(req.body.bundlePath || req.body.bundle_dir);
        conf.bundle_dir = validated.path;
      } else if (!conf.bundle_dir) {
        return res.status(400).json({ error: "datasetId, bundlePath, or conf.bundle_dir required" });
      }
      if (mode === "inference" && selectedModel && !isChronosZeroShot) {
        const resolvedArtifact = resolveM5InferenceArtifact(selectedModel, conf.dataset_name || "");
        if (!resolvedArtifact) {
          return res.status(400).json({
            error: `Selected model "${selectedModel.name}" could not be resolved to a runnable bundle. For JSON-backed M5 models, the train job must have produced /app/m5_runs/<run_id>/artifact/model.joblib or an active bundle entry.`,
          });
        }
        conf.model_artifact = resolvedArtifact;
      }
      const dagId = mode === "inference" ? "m5_inference" : "m5_pipeline_train";
      conf.run_id = String(req.body.runId || conf.run_id || `m5_${Date.now()}`);
      if (req.body.modelType && !conf.model_type) conf.model_type = req.body.modelType;
      for (const key of ["chronos_model_path", "chronos_context_days", "chronos_series_batch_size", "chronos_device", "prediction_length"]) {
        if (req.body[key] != null && conf[key] == null) conf[key] = req.body[key];
      }
      if (req.body.maxTrainRows && !conf.max_train_rows) conf.max_train_rows = String(req.body.maxTrainRows);
      console.log(`[m5] trigger dag=${dagId} mode=${mode} model_type=${conf.model_type || "(default)"}`);

      const displayModelName = req.body.modelName || conf.model_name || conf.modelName || dagId;
      const data = await core.triggerAirflowDag(dagId, conf);
      const jobId = core.dbInsert(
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

  return router;
};
