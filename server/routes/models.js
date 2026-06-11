const express = require("express");
const fs = require("fs");
const path = require("path");

module.exports = function createModelsRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  function allowedModelInspectionRoots() {
    const roots = [];
    roots.push(...(core.modelRootCandidates ? core.modelRootCandidates({ includeMissing: true }) : []));
    for (const row of core.dbAll(`SELECT path FROM models`)) {
      if (row.path) roots.push(row.path);
    }
    return roots;
  }

  router.get("/api/models", (req, res) => {
    try { core.discoverLocalModels(); } catch (e) { console.warn(`[models] discovery failed: ${e.message}`); }
    res.json(core.dbAll(`SELECT * FROM models ORDER BY name ASC`).map((row) => {
      const artifactMetadata = core.readJsonFileIfExists(require("path").join(row.path || "", "metadata.json"))
        || core.readJsonFileIfExists(require("path").join(row.path || "", "model_metadata.json"))
        || {};
      const artifactMetrics = core.readJsonFileIfExists(require("path").join(row.path || "", "metrics.json"))
        || artifactMetadata.metrics
        || {};
      const source = row.source === "job" ? "trained" : row.source;
      return { ...row, source, artifact_metadata: artifactMetadata, artifact_metrics: artifactMetrics };
    }));
  });

  router.post("/api/models/upload", (req, res) => {
    core.uploadModelFiles.array("files")(req, res, async (err) => {
      if (err) return res.status(400).json({ error: err.message });

      const name = String(req.body?.name || "").trim();
      const files = req.files || [];
      if (!name) return res.status(400).json({ error: "name required" });
      if (!files.length) return res.status(400).json({ error: "no files uploaded" });

      const existing = core.dbGet(`SELECT id FROM models WHERE name = ?`, [name]);
      if (existing) return res.status(409).json({ error: "Model name already exists" });

      const modelDir = require("path").join(core.resolveWritableModelsRoot(), core.safeUploadName(name));
      try {
        core.normalizeUploadedModelArtifact(modelDir);
        const detected = core.detectModelConfig(modelDir);
        if (!detected) return res.status(400).json({ error: "No recognised config found in uploaded files." });

        core.clearDeletedModelMarker(name, modelDir);
        core.dbRun(`INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`, [name, modelDir, Date.now()]);
        const row = core.dbGet(`SELECT * FROM models WHERE name = ?`, [name]);

        const folderName = core.safeModelFolderName(name);
        const allFiles = core.collectFiles(modelDir);
        for (const fullPath of allFiles) {
          const relative = require("path").relative(modelDir, fullPath).replace(/\\/g, "/");
          try { await core.minioUpload(core.BUCKETS.models, `${folderName}/${relative}`, fullPath); }
          catch (e) { console.error(`[minio] model upload failed for ${relative}:`, e.message); }
        }

        return res.status(201).json(row);
      } catch (e) {
        return res.status(400).json({ error: e.message });
      }
    });
  });

  router.post("/api/models", async (req, res) => {
    const { name, path: mpath } = req.body;
    if (!name || !mpath) return res.status(400).json({ error: "name and path required" });
    if (!require("fs").existsSync(mpath)) return res.status(400).json({ error: `Path does not exist: ${mpath}` });
    try {
      const detected = core.detectModelConfig(mpath);
      if (!detected) return res.status(400).json({ error: "No recognised config found. Use a model folder with model.json/config.json/model.py, a folder containing a .pkl/.joblib file, or a direct .pkl/.joblib path." });
    } catch (e) { return res.status(400).json({ error: e.message }); }
    try {
      core.clearDeletedModelMarker(name, mpath);
      core.dbRun(`INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`, [name, mpath, Date.now()]);
      const row = core.dbGet(`SELECT * FROM models WHERE name = ?`, [name]);
      const folderName = core.safeModelFolderName(name);
      const isPklFile = mpath.endsWith(".pkl") || mpath.endsWith(".joblib");
      const filesToUpload = isPklFile
        ? [mpath]
        : require("fs").readdirSync(mpath).filter(f => require("fs").statSync(require("path").join(mpath, f)).isFile()).map(f => require("path").join(mpath, f));
      for (const fullPath of filesToUpload) {
        const file = require("path").basename(fullPath);
        try { await core.minioUpload(core.BUCKETS.models, `${folderName}/${file}`, fullPath); }
        catch (e) { console.error(`[minio] model upload failed for ${file}:`, e.message); }
      }
      res.status(201).json(row);
    } catch (e) { res.status(409).json({ error: "Model name already exists" }); }
  });

  router.delete("/api/models/:id", (req, res) => {
    const id = parseInt(req.params.id);
    const row = core.dbGet(`SELECT id, name, path FROM models WHERE id = ?`, [id]);
    if (row) core.upsertDeletedModelMarker?.(row.name, row.path);
    if (row && row.path) {
      try {
        const deletedManagedPath = core.deleteModelFilesIfManaged(row.path);
        const deletedManagedPklCopy = core.deleteManagedPklCopy(row.path);
        if (deletedManagedPath || deletedManagedPklCopy) {
          console.log(`[models] Deleted managed files for model ${id}: ${row.path}`);
        } else {
          console.log(`[models] Unregistered model ${id} without deleting source files: ${row.path}`);
        }
      } catch (e) {
        console.warn(`[models] Failed to delete files for model ${id} (${row.path}): ${e.message}`);
      }
    }
    core.dbRun(`DELETE FROM models WHERE id = ?`, [id]);
    res.json({ ok: true });
  });

  router.get("/api/model-files", (req, res) => {
    const { modelPath } = req.query;
    if (!modelPath) return res.json({ files: [], error: null });
    try {
      const resolvedPath = path.resolve(modelPath);
      if (!fs.existsSync(resolvedPath)) return res.json({ files: [], error: "Path not found" });
      if (!core.pathWithinAllowedRoots(resolvedPath, allowedModelInspectionRoots())) {
        return res.status(403).json({ files: [], error: "Access denied: path outside model directories" });
      }
      const stat = fs.statSync(resolvedPath);
      if (stat.isFile()) return res.json({ files: [path.basename(resolvedPath)] });
      const files = fs.readdirSync(resolvedPath, { withFileTypes: true })
        .filter((entry) => entry.isFile())
        .map((entry) => entry.name)
        .sort();
      res.json({ files });
    } catch (e) {
      res.json({ files: [], error: e.message });
    }
  });

  router.get("/api/model-requirements", (req, res) => {
    try {
      let modelPath = req.query.modelPath || "";
      if (req.query.modelId) {
        const row = core.dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(req.query.modelId)]);
        if (!row) return res.status(404).json({ valid: false, error: "Model not found" });
        modelPath = row.path;
      }
      if (!modelPath) return res.status(400).json({ valid: false, error: "modelPath or modelId required" });
      let datasetPath = req.query.datasetPath || "";
      if (req.query.datasetId) {
        const ds = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [parseInt(req.query.datasetId)]);
        if (!ds) return res.status(404).json({ valid: false, error: "Dataset not found" });
        datasetPath = core.normalizeDatasetPathForJob(ds.test_path || ds.path || "");
      }
      res.json(core.buildModelRequirements({
        modelPath,
        datasetPath: datasetPath ? core.normalizeDatasetPathForJob(datasetPath) : "",
        extraArgs: req.query.extraArgs || "",
      }));
    } catch (e) {
      res.status(500).json({ valid: false, error: e.message });
    }
  });

  router.get("/api/model-readme", (req, res) => {
    const { modelPath } = req.query;
    if (!modelPath) return res.json({ readme: null });
    const resolvedPath = path.resolve(modelPath);
    if (!fs.existsSync(resolvedPath)) return res.json({ readme: null });
    if (!core.pathWithinAllowedRoots(resolvedPath, allowedModelInspectionRoots())) {
      return res.status(403).json({ error: "Access denied: path outside model directories" });
    }
    const candidates = ["README.md", "readme.md", "README.txt"];
    for (const f of candidates) {
      const fp = path.join(resolvedPath, f);
      if (fs.existsSync(fp)) {
        try { return res.json({ readme: fs.readFileSync(fp, "utf8") }); } catch (_) {}
      }
    }
    res.json({ readme: null });
  });

  return router;
};
