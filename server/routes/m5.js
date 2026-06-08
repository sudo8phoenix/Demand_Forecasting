const express = require("express");

module.exports = function createM5Router(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();
  const ALLOWED_MODEL_TYPES = new Set(["hist_gradient_boosting", "xgboost", "random_forest", "lightgbm"]);

  router.post("/api/m5/trigger", async (req, res) => {
    try {
      const conf = { ...(req.body.conf || {}) };
      let selectedModel = null;
      const mode = String(req.body.conf?.mode || conf.mode || "train").trim() || "train";
      conf.mode = mode;
      if (mode === "inference") {
        const rawModelId = String(req.body.modelId || "").trim();
        if (!rawModelId) return res.status(400).json({ error: "modelId is required for M5 inference" });
        selectedModel = core.dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(rawModelId, 10)]);
        if (!selectedModel) return res.status(404).json({ error: `Model not found: ${rawModelId}` });
        if (!selectedModel.path) return res.status(404).json({ error: `Selected model artifact folder does not exist: ${selectedModel.path}` });
        const artifactInfo = core.validateModelArtifactDir(selectedModel.path);
        conf.model_artifact = artifactInfo.artifactDir;
        conf.model_name = selectedModel.name;
      } else if (req.body.modelId) {
        selectedModel = core.dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(req.body.modelId, 10)]);
        if (!selectedModel) return res.status(404).json({ error: `Model not found: ${req.body.modelId}` });
        if (!conf.model_name) conf.model_name = selectedModel.name;
      } else if (req.body.modelName && !conf.model_name) {
        conf.model_name = String(req.body.modelName).trim();
      }
      const requestedModelType = String(req.body.modelType || conf.model_type || "").trim();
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
      const dagId = mode === "inference" ? "m5_inference" : "m5_pipeline_train";
      conf.run_id = String(req.body.runId || conf.run_id || `m5_${Date.now()}`);
      if (req.body.modelType && !conf.model_type) conf.model_type = req.body.modelType;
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
