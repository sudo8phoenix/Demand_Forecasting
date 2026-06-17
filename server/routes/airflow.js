const express = require("express");
const fs = require("fs");
const path = require("path");

module.exports = function createAirflowRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  function dagFilePaths(dagId) {
    return [
      path.join(require("../config").DAGS_PATH, `dag_${dagId}.py`),
      path.join(require("../config").DAGS_PATH, `${dagId}.py`),
    ];
  }

  router.get("/api/airflow/dags", async (req, res) => {
    try {
      const [airflowRes, runsRes] = await Promise.all([
        core.airflowFetch("/dags?limit=100"),
        core.airflowFetch("/dags/~/dagRuns?limit=200&order_by=-start_date").catch(() => ({ dag_runs: [] })),
      ]);

      const localDags = core.dbAll(`SELECT * FROM dag_registry`);
      const localMap = Object.fromEntries(localDags.map((d) => [d.dag_id, d]));
      const dagCfg = core.readDagConfig();
      const latestRun = {};
      for (const run of (runsRes.dag_runs || [])) {
        if (!latestRun[run.dag_id]) latestRun[run.dag_id] = run;
      }

      const enrichDag = (d, local, latest) => {
        const cfgEntry = dagCfg[d.dag_id] || null;
        const isHardcoded = local ? !!local.is_hardcoded : core.isSystemDagId(d.dag_id);
        const hasFile = dagFilePaths(d.dag_id).some((fp) => fs.existsSync(fp));
        const cron = cfgEntry?.schedule || local?.cron
          || (typeof d.schedule_interval === "object" ? d.schedule_interval?.value : d.schedule_interval)
          || d.timetable_description || "";
        return {
          dag_id: d.dag_id,
          is_paused: d.is_paused ?? true,
          is_hardcoded: isHardcoded,
          is_orphan: !isHardcoded && !hasFile,
          description: cfgEntry?.description || local?.description || d.description || "",
          model_name: local?.model_name || "",
          dataset_name: local?.dataset_name || "",
          cron,
          created_at: local?.created_at || 0,
          last_run_state: latest?.state || null,
          last_run_start: latest?.start_date || null,
          last_run_end: latest?.end_date || null,
          last_dag_run_id: latest?.dag_run_id || null,
        };
      };

      const seen = new Set();
      const dags = [];
      for (const d of (airflowRes.dags || [])) {
        const local = localMap[d.dag_id] || null;
        const isHardcoded = local ? !!local.is_hardcoded : core.isSystemDagId(d.dag_id);
        if (isHardcoded) {
          seen.add(d.dag_id);
          dags.push(enrichDag(d, local, latestRun[d.dag_id] || null));
          continue;
        }
        if (local || dagFilePaths(d.dag_id).some((fp) => fs.existsSync(fp))) {
          seen.add(d.dag_id);
          dags.push(enrichDag(d, local, latestRun[d.dag_id] || null));
        }
      }
      for (const local of localDags) {
        if (local.is_hardcoded || seen.has(local.dag_id)) continue;
        seen.add(local.dag_id);
        dags.push(enrichDag(
          { dag_id: local.dag_id, is_paused: true, description: local.description || "" },
          local,
          latestRun[local.dag_id] || null,
        ));
      }
      res.json(dags);
    } catch (e) {
      console.error("[airflow] GET /dags failed:", e.message);
      res.status(502).json({ error: e.message });
    }
  });

  router.post("/api/airflow/dags", async (req, res) => {
    const { modelId, datasetId, cron, description = "", istHour, istMinute, istAmpm, istDays } = req.body;
    if (!modelId || !datasetId || !cron) return res.status(400).json({ error: "modelId, datasetId, and cron required" });
    if (cron.trim().split(/\s+/).length !== 5) return res.status(400).json({ error: "Invalid cron — must have 5 parts e.g. 0 8 * * *" });

    const model = core.dbGet(`SELECT * FROM models   WHERE id = ?`, [modelId]);
    const dataset = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [datasetId]);
    if (!model) return res.status(400).json({ error: "Model not found" });
    if (!dataset) return res.status(400).json({ error: "Dataset not found" });

    const modelSeg = core.safeDagSegment(model.name);
    const datasetSeg = core.safeDagSegment(dataset.name);
    let dagId = `launcher_${modelSeg}_${datasetSeg}`;
    const existing = core.dbGet(`SELECT id FROM dag_registry WHERE dag_id = ?`, [dagId]);
    if (existing) dagId = `${dagId}_${Date.now().toString(36)}`;

    let firstRun;
    try {
      firstRun = (istHour != null && istAmpm != null && istDays != null)
        ? core.firstRunUtcFromIst(istHour, istMinute ?? 0, istAmpm, istDays)
        : core.nextCronUtcDate(cron);
      core.writeDagFile({
        dagId,
        modelName: model.name,
        datasetName: dataset.name,
        datasetPath: core.normalizeDatasetPathForJob(dataset.path || ""),
        cron,
        createdAt: new Date().toISOString(),
      });
    } catch (e) {
      return res.status(500).json({ error: e.message });
    }

    core.dbInsert(
      `INSERT INTO dag_registry (dag_id, model_id, dataset_id, model_name, dataset_name, cron, is_hardcoded, description, created_at)
       VALUES (?,?,?,?,?,?,0,?,?)`,
      [dagId, modelId, datasetId, model.name, dataset.name, cron, description, Date.now()]
    );

    try {
      await core.airflowFetch(`/dags/${encodeURIComponent(dagId)}`, {
        method: "PATCH",
        body: JSON.stringify({ is_paused: false }),
      });
    } catch (e) {
      console.warn(`[dag] airflow registration ${dagId}: ${e.message}`);
    }

    try { await core.triggerAirflowDagRescan(dagId); }
    catch (e) { console.warn(`[dag] reserialize after create ${dagId}: ${e.message}`); }

    const firstRunIst = firstRun.toLocaleString("en-IN", { timeZone: "Asia/Kolkata" });
    const minsUntil = Math.round((firstRun.getTime() - Date.now()) / 60000);
    res.status(201).json({
      ok: true,
      dag_id: dagId,
      model_name: model.name,
      dataset_name: dataset.name,
      cron,
      first_run_at: firstRun.toISOString(),
      note: minsUntil <= 0
        ? `DAG created — next scheduled run ${firstRunIst} IST.`
        : `DAG created — next run ${firstRunIst} IST (in ~${minsUntil} min).`,
    });
  });

  router.patch("/api/airflow/dags/:dagId/schedule", async (req, res) => {
    const { dagId } = req.params;
    const { cron } = req.body;
    if (!cron) return res.status(400).json({ error: "cron required" });
    if (cron.trim().split(/\s+/).length !== 5) return res.status(400).json({ error: "Invalid cron — must have 5 parts e.g. 0 8 * * *" });

    const local = core.dbGet(`SELECT * FROM dag_registry WHERE dag_id = ?`, [dagId]);
    if (!local || local.is_hardcoded) {
      const cfg = core.readDagConfig();
      if (!cfg[dagId]) cfg[dagId] = {};
      cfg[dagId].schedule = cron;
      try { core.writeDagConfig(cfg); } catch (e) { return res.status(500).json({ error: `dag_config.json write failed: ${e.message}` }); }
      const candidates = dagFilePaths(dagId);
      let patched = false;
      for (const fp of candidates) {
        if (fs.existsSync(fp)) {
          try {
            let src = fs.readFileSync(fp, "utf8");
            src = src.replace(/(schedule_interval\s*=\s*)[^\n,]*/, `$1"${cron}"`);
            fs.writeFileSync(fp, src);
            patched = true;
          } catch (e) {
            console.warn(`[dag] could not patch file ${fp}: ${e.message}`);
          }
          break;
        }
      }
      if (local) core.dbRun(`UPDATE dag_registry SET cron = ? WHERE dag_id = ?`, [cron, dagId]);
      if (patched) core.triggerAirflowDagRescan(dagId);
      return res.json({ ok: true, dag_id: dagId, cron, patched_file: patched });
    }

    const datasetPath = core.dbGet(`SELECT path FROM datasets WHERE id = ?`, [local.dataset_id])?.path || "";
    try {
      core.writeDagFile({ dagId, modelName: local.model_name, datasetName: local.dataset_name, datasetPath, cron, createdAt: new Date(local.created_at).toISOString() });
      core.triggerAirflowDagRescan(dagId);
      core.dbRun(`UPDATE dag_registry SET cron = ? WHERE dag_id = ?`, [cron, dagId]);
      res.json({ ok: true, dag_id: dagId, cron, note: "DAG file rewritten — Airflow is syncing in the background." });
    } catch (e) {
      res.status(500).json({ error: e.message });
    }
  });

  router.post("/api/airflow/dags/:dagId/trigger", async (req, res) => {
    const { dagId } = req.params;
    try {
      const dag = await core.airflowFetch(`/dags/${encodeURIComponent(dagId)}`);
      if (dag.is_paused) {
        await core.airflowFetch(`/dags/${encodeURIComponent(dagId)}`, { method: "PATCH", body: JSON.stringify({ is_paused: false }) });
      }
      const data = await core.airflowFetch(`/dags/${encodeURIComponent(dagId)}/dagRuns`, { method: "POST", body: JSON.stringify({ conf: req.body.conf || {} }) });
      res.json({ ok: true, dag_run_id: data.dag_run_id, dag_id: dagId });
    } catch (e) {
      res.status(502).json({ error: e.message });
    }
  });

  router.patch("/api/airflow/dags/:dagId/pause", async (req, res) => {
    const { dagId } = req.params, { paused } = req.body;
    try {
      await core.airflowFetch(`/dags/${encodeURIComponent(dagId)}`, { method: "PATCH", body: JSON.stringify({ is_paused: !!paused }) });
      res.json({ ok: true, dag_id: dagId, paused: !!paused });
    } catch (e) {
      res.status(502).json({ error: e.message });
    }
  });

  router.delete("/api/airflow/dags/:dagId", async (req, res) => {
    const { dagId } = req.params;
    const local = core.dbGet(`SELECT * FROM dag_registry WHERE dag_id = ?`, [dagId]);
    if (local?.is_hardcoded || (!local && core.isSystemDagId(dagId))) return res.status(403).json({ error: "Cannot delete a system DAG" });
    let hadFile = false;
    try { hadFile = core.deleteDagFiles(dagId); } catch (e) { return res.status(500).json({ error: `Could not delete DAG file: ${e.message}` }); }
    if (!local && !hadFile) {
      await core.deleteDagFromAirflow(dagId);
      core.triggerAirflowDagRescan(dagId);
      return res.status(404).json({ error: "DAG not found" });
    }
    core.removeDagConfigEntry(dagId);
    if (local) core.dbRun(`DELETE FROM dag_registry WHERE dag_id = ?`, [dagId]);
    try { await core.deleteDagFromAirflow(dagId); } catch (e) { console.warn(`[dag] Airflow cleanup ${dagId}: ${e.message}`); }
    core.triggerAirflowDagRescan(dagId);
    res.json({ ok: true, dag_id: dagId, file_deleted: hadFile });
  });

  router.get("/api/airflow/dags/:dagId/runs", async (req, res) => {
    const { dagId } = req.params;
    try {
      const data = await core.airflowFetch(`/dags/${encodeURIComponent(dagId)}/dagRuns?limit=20&order_by=-start_date`);
      res.json(data.dag_runs || []);
    } catch (e) {
      res.status(502).json({ error: e.message });
    }
  });

  router.get("/api/airflow/registry", (req, res) => res.json(core.dbAll(`SELECT * FROM dag_registry ORDER BY created_at DESC`)));

  return router;
};
