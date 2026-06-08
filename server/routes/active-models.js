const express = require("express");

module.exports = function createActiveModelsRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  router.get("/api/active-model", (req, res) => {
    const { modelName, datasetName } = req.query;
    if (!modelName || !datasetName) return res.status(400).json({ error: "modelName and datasetName required" });

    const row = core.dbGet(
      `SELECT * FROM active_models WHERE model_name = ? AND dataset_name = ?`,
      [modelName, datasetName]
    );
    if (!row) return res.status(404).json({ error: "No active model found for this model/dataset pair" });

    const modelRow = core.dbGet(`SELECT path FROM models WHERE name = ?`, [modelName]);
    const isLatest = (() => {
      if (!modelRow) return false;
      const latestTrain = core.dbGet(
        `SELECT id FROM jobs WHERE model_path = ? AND dataset = ? AND type = 'train' AND status = 'done' ORDER BY id DESC LIMIT 1`,
        [modelRow.path, datasetName]
      );
      return latestTrain ? latestTrain.id === row.train_job_id : true;
    })();

    res.json({
      active_bundle_path: row.bundle_path,
      source_train_job_id: row.train_job_id,
      dataset_name: row.dataset_name,
      artifact_hash_sha256: row.hash_sha256,
      artifact_mtime_ms: row.artifact_mtime_ms,
      promoted_at: row.promoted_at,
      newly_produced_by_latest_job: isLatest,
    });
  });

  return router;
};
