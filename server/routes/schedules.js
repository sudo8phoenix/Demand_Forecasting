const express = require("express");
const cron = require("node-cron");

module.exports = function createSchedulesRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  router.get("/api/schedules", (req, res) => res.json(core.dbAll(
    `SELECT s.*, m.name as model_name, d.name as dataset_name FROM schedules s
     LEFT JOIN models m ON m.id=s.model_id LEFT JOIN datasets d ON d.id=s.dataset_id
     ORDER BY s.created_at DESC`
  )));

  router.post("/api/schedules", (req, res) => {
    const { modelId, datasetId, cronTime, extraArgs = "", trainExtraArgs = "", runExtraArgs = "" } = req.body;
    if (!modelId || !datasetId || !cronTime) return res.status(400).json({ error: "modelId, datasetId and cronTime required" });
    if (!cron.validate(cronTime)) return res.status(400).json({ error: `Invalid cron: "${cronTime}"` });
    const m = core.dbGet(`SELECT * FROM models WHERE id=?`, [modelId]);
    const d = core.dbGet(`SELECT * FROM datasets WHERE id=?`, [datasetId]);
    if (!m) return res.status(400).json({ error: "Model not found" });
    if (!d) return res.status(400).json({ error: "Dataset not found" });
    const id = core.dbInsert(
      `INSERT INTO schedules (model_id, dataset_id, cron_time, extra_args, train_extra_args, run_extra_args, enabled, created_at) VALUES (?,?,?,?,?,?,1,?)`,
      [modelId, datasetId, cronTime, extraArgs, trainExtraArgs, runExtraArgs, Date.now()]
    );
    const row = core.dbGet(
      `SELECT s.*, m.name as model_name, d.name as dataset_name FROM schedules s
       LEFT JOIN models m ON m.id=s.model_id LEFT JOIN datasets d ON d.id=s.dataset_id WHERE s.id=?`, [id]
    );
    core.registerSchedule(row);
    res.status(201).json(row);
  });

  router.patch("/api/schedules/:id", (req, res) => {
    const id = parseInt(req.params.id, 10);
    const row = core.dbGet(`SELECT * FROM schedules WHERE id=?`, [id]);
    if (!row) return res.status(404).json({ error: "Not found" });
    const enabled = req.body.enabled !== undefined ? (req.body.enabled ? 1 : 0) : row.enabled;
    const cronTime = req.body.cronTime || row.cron_time;
    if (!cron.validate(cronTime)) return res.status(400).json({ error: `Invalid cron: "${cronTime}"` });
    core.dbRun(`UPDATE schedules SET enabled=?, cron_time=? WHERE id=?`, [enabled, cronTime, id]);
    const updated = core.dbGet(
      `SELECT s.*, m.name as model_name, d.name as dataset_name FROM schedules s
       LEFT JOIN models m ON m.id=s.model_id LEFT JOIN datasets d ON d.id=s.dataset_id WHERE s.id=?`, [id]
    );
    core.registerSchedule(updated);
    res.json(updated);
  });

  router.delete("/api/schedules/:id", (req, res) => {
    const id = parseInt(req.params.id, 10);
    if (core.cronTasks.has(id)) {
      core.cronTasks.get(id).stop();
      core.cronTasks.delete(id);
    }
    core.dbRun(`DELETE FROM schedules WHERE id=?`, [id]);
    res.json({ ok: true });
  });

  router.post("/api/schedules/:id/run", async (req, res) => {
    const id = parseInt(req.params.id, 10);
    const row = core.dbGet(`SELECT * FROM schedules WHERE id=?`, [id]);
    if (!row) return res.status(404).json({ error: "Not found" });
    res.json({ ok: true, message: "Pipeline triggered" });
    core.dbRun(`UPDATE schedules SET last_run=?, last_status='running' WHERE id=?`, [Date.now(), id]);
    core.runScheduledPipeline(row.model_id, row.dataset_id, row.extra_args || "", row.train_extra_args || "", row.run_extra_args || "")
      .then(() => core.dbRun(`UPDATE schedules SET last_status='done' WHERE id=?`, [id]))
      .catch((e) => { console.error(`[scheduler] error:`, e.message); core.dbRun(`UPDATE schedules SET last_status='failed' WHERE id=?`, [id]); });
  });

  router.post("/api/schedule/run", async (req, res) => {
    const { modelId, datasetId } = req.body;
    if (!modelId || !datasetId) return res.status(400).json({ error: "modelId and datasetId required" });
    res.json({ ok: true, message: "Pipeline started" });
    core.runScheduledPipeline(parseInt(modelId, 10), parseInt(datasetId, 10)).catch((e) => console.error(`[scheduler] error:`, e.message));
  });

  return router;
};
