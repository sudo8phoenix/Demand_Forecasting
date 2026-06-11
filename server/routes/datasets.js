const express = require("express");
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");

module.exports = function createDatasetsRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  function allowedDatasetInspectionRoots() {
    const roots = [require("../config").DATASETS_ROOT];
    for (const row of core.dbAll(`SELECT path, test_path FROM datasets`)) {
      if (row.path) roots.push(row.path);
      if (row.test_path) roots.push(row.test_path);
    }
    return roots;
  }

  router.get("/api/datasets", (req, res) => {
    const datasets = core.dbAll(`SELECT * FROM datasets ORDER BY name ASC`).map((row) => ({
      ...row,
      m5: core.datasetLooksLikeM5Bundle(row.path || ""),
    }));
    res.json(datasets);
  });

  router.get("/api/dataset-info", (req, res) => {
    const ds = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [parseInt(req.query.datasetId)]);
    if (!ds) return res.status(404).json({ error: "Dataset not found" });
    const isGluon = !ds.path;
    res.json({ name: ds.name, path: ds.path || null, isGluon, type: isGluon ? "gluonts" : ds.path.endsWith(".csv") ? "csv" : ds.path.endsWith(".json") ? "json" : ds.path.endsWith(".parquet") ? "parquet" : "unknown" });
  });

  router.post("/api/datasets/upload", (req, res) => {
    core.uploadDatasetFiles.array("files")(req, res, async (err) => {
      if (err) return res.status(400).json({ error: err.message });

      const name = String(req.body?.name || "").trim();
      const mode = String(req.body?.mode || "auto").trim();
      const files = req.files || [];
      if (!name) return res.status(400).json({ error: "name required" });
      if (!files.length) return res.status(400).json({ error: "no files uploaded" });

      const existing = core.dbGet(`SELECT id FROM datasets WHERE name = ?`, [name]);
      if (existing) return res.status(409).json({ error: "Dataset name already exists" });

      const datasetDir = require("path").join(require("../config").DATASETS_ROOT, core.safeUploadName(name));
      const relativeFiles = core.collectFiles(datasetDir)
        .map(fp => require("path").relative(datasetDir, fp).replace(/\\/g, "/"))
        .filter(Boolean)
        .sort();
      const topLevelFiles = relativeFiles.filter(rel => !rel.includes("/"));
      const isSingleFile = files.length === 1 && mode !== "folder";
      const registeredPath = isSingleFile
        ? require("path").join(datasetDir, require("path").basename(files[0].originalname))
        : datasetDir;

      try {
        if (!require("fs").existsSync(registeredPath)) {
          return res.status(500).json({ error: `Uploaded dataset path was not created: ${registeredPath}` });
        }
        core.dbRun(`INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`, [name, registeredPath, Date.now()]);
        const row = core.dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]);
        const folderName = core.safeModelFolderName(name);
        for (const fullPath of core.collectFiles(datasetDir)) {
          const relative = require("path").relative(datasetDir, fullPath).replace(/\\/g, "/");
          try { await core.minioUpload(core.BUCKETS.datasets, `${folderName}/${relative}`, fullPath); }
          catch (e) { console.error(`[minio] dataset upload failed for ${relative}:`, e.message); }
        }
        let m5 = null;
        if (!isSingleFile && topLevelFiles.length === core.M5_REQUIRED_FILES?.size) {
          try { m5 = core.validateM5BundlePath(datasetDir); } catch (_) {}
        }
        return res.status(201).json({ ok: true, dataset: row, files: relativeFiles, m5 });
      } catch (e) {
        return res.status(500).json({ error: e.message });
      }
    });
  });

  router.post("/api/datasets", async (req, res) => {
    const { name, path: dpath = "" } = req.body;
    if (!name) return res.status(400).json({ error: "name required" });
    if (name === "m5_bundle") {
      try { core.validateM5BundlePath(dpath); }
      catch (e) { return res.status(400).json({ error: `m5_bundle is reserved for the M5 3-file folder. ${e.message}` }); }
    }
    try {
      core.dbRun(`INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`, [name, dpath, Date.now()]);
      const row = core.dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]);
      if (dpath && require("fs").existsSync(dpath)) {
        const folderName = name.toLowerCase().replace(/\s+/g, "-");
        const stat = require("fs").statSync(dpath);
        if (stat.isDirectory()) {
          const allFiles = core.collectFiles(dpath);
          for (const fullPath of allFiles) {
            const relative = require("path").relative(dpath, fullPath).replace(/\\/g, "/");
            try { await core.minioUpload(core.BUCKETS.datasets, `${folderName}/${relative}`, fullPath); }
            catch (e) { console.error(`[minio] dataset upload failed for ${relative}:`, e.message); }
          }
        } else {
          try { await core.minioUpload(core.BUCKETS.datasets, `${folderName}/${require("path").basename(dpath)}`, dpath); }
          catch (e) { console.error(`[minio] dataset upload failed:`, e.message); }
        }
      }
      res.status(201).json(row);
    } catch (e) { res.status(409).json({ error: "Dataset name already exists" }); }
  });

  router.post("/api/datasets/upsert", (req, res) => {
    const { name, path: dpath = "" } = req.body;
    if (!name) return res.status(400).json({ error: "name required" });
    if (name === "m5_bundle") {
      try { core.validateM5BundlePath(dpath); }
      catch (e) { return res.status(400).json({ error: `m5_bundle is reserved for the M5 3-file folder. ${e.message}` }); }
    }
    const existing = core.dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]);
    if (existing) {
      core.dbRun(`UPDATE datasets SET path = ? WHERE id = ?`, [dpath, existing.id]);
      return res.json(core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [existing.id]));
    }
    try {
      core.dbRun(`INSERT INTO datasets (name, path, created_at) VALUES (?, ?, ?)`, [name, dpath, Date.now()]);
      res.status(201).json(core.dbGet(`SELECT * FROM datasets WHERE name = ?`, [name]));
    } catch (e) { res.status(500).json({ error: e.message }); }
  });

  router.delete("/api/datasets/:id", (req, res) => {
    core.dbRun(`DELETE FROM datasets WHERE id = ?`, [parseInt(req.params.id)]);
    res.json({ ok: true });
  });

  router.patch("/api/datasets/:id", (req, res) => {
    const id = parseInt(req.params.id);
    const ds = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [id]);
    if (!ds) return res.status(404).json({ error: "Dataset not found" });
    if (ds.name === "m5_bundle" && req.body.path !== undefined) {
      try { core.validateM5BundlePath(req.body.path); }
      catch (e) { return res.status(400).json({ error: `m5_bundle is reserved for the M5 3-file folder. ${e.message}` }); }
    }
    core.dbRun(`UPDATE datasets SET path = ?, url = ?, test_path = ? WHERE id = ?`, [
      req.body.path ?? ds.path,
      req.body.url ?? ds.url ?? "",
      req.body.test_path ?? ds.test_path ?? "",
      id,
    ]);
    res.json(core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [id]));
  });

  router.get("/api/dataset-files", (req, res) => {
    const { path: dpath } = req.query;
    if (!dpath) return res.json({ files: [] });
    try {
      const resolvedPath = path.resolve(dpath);
      if (!fs.existsSync(resolvedPath)) return res.json({ files: [], error: "Path not found" });
      if (!core.pathWithinAllowedRoots(resolvedPath, allowedDatasetInspectionRoots())) {
        return res.status(403).json({ files: [], error: "Access denied: path outside dataset directories" });
      }
      const stat = fs.statSync(resolvedPath);
      if (stat.isDirectory()) {
        return res.json({ files: fs.readdirSync(resolvedPath, { withFileTypes: true }).filter(e => e.isFile()).map(e => e.name).sort() });
      }
      return res.json({ files: [path.basename(resolvedPath)] });
    } catch (e) { return res.json({ files: [], error: e.message }); }
  });

  router.get("/api/dataset-preview", (req, res) => {
    const previewScript = path.join(require("../config").ROOT_DIR, "_dataset_preview.py");
    const id = parseInt(req.query.datasetId, 10);
    const limit = Math.min(200, Math.max(1, parseInt(req.query.limit || "20", 10)));
    const ds = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [id]);
    if (!ds) return res.status(404).json({ error: "Dataset not found" });
    if (!fs.existsSync(previewScript)) return res.status(500).json({ error: `_dataset_preview.py missing` });
    const python = process.platform === "win32" ? "python" : "python3";
    const child = spawn(python, [previewScript, ds.name, ds.path || "", String(limit)], {
      env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    });
    let out = "", err = "";
    child.stdout.on("data", (d) => out += d.toString());
    child.stderr.on("data", (d) => err += d.toString());
    child.on("close", (code) => {
      if (code !== 0) return res.status(500).json({ error: (err || `exit ${code}`).trim() });
      try { res.json(JSON.parse(out)); } catch (e) { res.status(500).json({ error: "Bad preview output", raw: out.slice(0, 500) }); }
    });
    child.on("error", (e) => res.status(500).json({ error: e.message }));
  });

  return router;
};
