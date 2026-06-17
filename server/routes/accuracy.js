const express = require("express");

module.exports = function createAccuracyRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  router.get("/api/accuracy", (req, res) => res.json(core.dbAll(
    `SELECT * FROM accuracy ORDER BY recorded_at DESC LIMIT 200`
  ).map(core.resolveAccuracyDisplayRow)));
  router.get("/api/accuracy/model/:modelName", (req, res) => res.json(core.dbAll(
    `SELECT * FROM accuracy WHERE model_name = ? ORDER BY recorded_at DESC LIMIT 100`, [req.params.modelName]
  ).map(core.resolveAccuracyDisplayRow)));
  router.get("/api/accuracy/all", (req, res) => res.json(core.dbAll(
    `SELECT * FROM accuracy ORDER BY recorded_at DESC LIMIT 200`
  ).map(core.resolveAccuracyDisplayRow)));
  router.post("/api/accuracy", (req, res) => {
    const { model_name, dataset_name, smape, wape, rmse, job_id, train_job_id, accuracy } = req.body;
    if (!model_name || !dataset_name) return res.status(400).json({ error: "model_name and dataset_name required" });
    const numericSmape = smape != null && Number.isFinite(Number(smape)) ? Number(smape) : null;
    const derivedAccuracy = accuracy != null && Number.isFinite(Number(accuracy))
      ? Number(accuracy)
      : numericSmape == null
        ? 0
        : Math.max(0, Math.min(100, 100 - numericSmape));
    const linked = core.resolveAccuracyDisplayRow({
      model_name,
      dataset_name,
      job_id: Number(job_id) || 0,
      train_job_id: Number(train_job_id) || null,
      recorded_at: Date.now(),
    });
    const resolvedJobId = Number(job_id) || linked.resolved_job_id || 0;
    const resolvedTrainJobId = Number(train_job_id) || linked.resolved_train_job_id || null;
    const insertedId = core.dbInsert(
      `INSERT INTO accuracy (model_name, dataset_name, accuracypercentage, smape, wape, rmse, job_id, train_job_id, recorded_at) VALUES (?,?,?,?,?,?,?,?,?)`,
      [model_name, dataset_name, Number(derivedAccuracy.toFixed(2)), numericSmape, wape ?? null, rmse ?? null, resolvedJobId, resolvedTrainJobId, Date.now()]
    );
    res.json({ ok: true, id: insertedId });
  });

  router.delete("/api/accuracy/:id", (req, res) => {
    core.dbRun(`DELETE FROM accuracy WHERE id = ?`, [parseInt(req.params.id, 10)]);
    res.json({ ok: true });
  });

  return router;
};
