const express = require("express");
const fs = require("fs");
const path = require("path");
const archiver = require("archiver");

module.exports = function createPublishingRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  function nextVersionTag(currentLatest) {
    if (!currentLatest) return "v1";
    const m = currentLatest.match(/^v(\d+)(?:\.(\d+))?$/);
    if (!m) return "v1";
    const major = parseInt(m[1], 10);
    const minor = m[2] !== undefined ? parseInt(m[2], 10) : 0;
    return `v${major}.${minor + 1}`;
  }

  async function readModelMeta(folderName) {
    try {
      const raw = await core.minioGetString(core.BUCKETS.models, `${folderName}/meta.json`);
      return JSON.parse(raw);
    } catch (_) {
      return { latest: null, versions: [] };
    }
  }

  function normalizePublishedVersionTag(input) {
    const tag = String(input || "").trim();
    if (!tag || tag.includes("/") || tag.includes("\\") || tag === "." || tag === "..") return null;
    return tag;
  }

  function decodeWildcardPath(input) {
    const raw = String(input || "");
    try { return decodeURIComponent(raw); } catch (_) { return null; }
  }

  function validatePublishedRelativePath(input) {
    const decoded = decodeWildcardPath(input);
    if (decoded == null) return { ok: false, status: 400, error: "Invalid file path" };
    const slashNormalized = decoded.replace(/\\/g, "/").replace(/^\/+/, "");
    if (!slashNormalized) return { ok: false, status: 400, error: "File path is required" };
    if (slashNormalized === "finetuned" || slashNormalized.startsWith("finetuned/")) {
      return { ok: false, status: 404, error: "File not found" };
    }
    const relative = core.safeRelativePath(slashNormalized);
    if (!relative) return { ok: false, status: 400, error: "Invalid file path" };
    const normalized = path.posix.normalize(relative);
    if (normalized !== relative || normalized.startsWith("../") || normalized === ".." || normalized.startsWith("/")) {
      return { ok: false, status: 400, error: "Invalid file path" };
    }
    return { ok: true, relativePath: normalized };
  }

  function buildPublishedVersionFilePath(modelId, tag, relativePath) {
    const encodedRelative = String(relativePath || "")
      .split("/")
      .map((part) => encodeURIComponent(part))
      .join("/");
    return `/api/models/${encodeURIComponent(String(modelId))}/versions/${encodeURIComponent(tag)}/files/${encodedRelative}`;
  }

  function buildPublishedVersionFileUrl(req, modelId, tag, relativePath) {
    const relativeUrl = buildPublishedVersionFilePath(modelId, tag, relativePath);
    const forwardedProto = req.get && req.get("x-forwarded-proto");
    const protocol = (forwardedProto ? forwardedProto.split(",")[0].trim() : req.protocol) || "http";
    const host = req.get ? req.get("host") : "";
    return host ? `${protocol}://${host}${relativeUrl}` : relativeUrl;
  }

  function publishedFileContentType(filePath) {
    switch (path.extname(filePath).toLowerCase()) {
      case ".json": return "application/json; charset=utf-8";
      case ".txt":
      case ".md":
      case ".py":
      case ".sh":
      case ".yaml":
      case ".yml":
      case ".toml":
      case ".cfg":
      case ".ini":
        return "text/plain; charset=utf-8";
      case ".png": return "image/png";
      case ".jpg":
      case ".jpeg": return "image/jpeg";
      case ".csv": return "text/csv; charset=utf-8";
      case ".joblib":
      case ".pkl":
      case ".pt":
      case ".pth":
      case ".ckpt":
      case ".bin":
      case ".safetensors":
        return "application/octet-stream";
      default:
        return "application/octet-stream";
    }
  }

  function isMissingMinioObjectError(error) {
    return !!error && (
      error.code === "NoSuchKey" ||
      error.code === "NoSuchObject" ||
      error.code === "NotFound" ||
      error.statusCode === 404
    );
  }

  async function listPublishedVersionFiles(req, modelId, folderName, versionTag, listObjects = core.minioListObjects) {
    const prefix = `${folderName}/${versionTag}/`;
    try {
      let objects = await listObjects(core.BUCKETS.models, prefix);
      objects = objects.filter((o) => !o.name.includes("/finetuned/"));
      return objects.map((obj) => {
        const relativePath = obj.name.replace(prefix, "");
        return {
          name: relativePath,
          size: obj.size,
          url: buildPublishedVersionFileUrl(req, modelId, versionTag, relativePath),
        };
      });
    } catch (_) {
      return [];
    }
  }

  async function streamPublishedVersionFile(res, folderName, tag, relativePath, client = core.getMinioClient()) {
    const objectKey = `${folderName}/${tag}/${relativePath}`;
    try {
      const stat = await client.statObject(core.BUCKETS.models, objectKey);
      const stream = await client.getObject(core.BUCKETS.models, objectKey);
      res.setHeader("Content-Type", publishedFileContentType(relativePath));
      res.setHeader("Content-Disposition", `attachment; filename="${path.basename(relativePath).replace(/"/g, "")}"`);
      if (stat && typeof stat.size === "number") res.setHeader("Content-Length", String(stat.size));
      stream.on("error", (e) => {
        console.error(`[download] stream error for ${objectKey}:`, e.message);
        if (!res.headersSent) res.status(500).json({ error: "Failed to read file" });
        else res.destroy(e);
      });
      stream.pipe(res);
      return true;
    } catch (e) {
      if (isMissingMinioObjectError(e)) {
        res.status(404).json({ error: "File not found" });
        return false;
      }
      console.error(`[download] object fetch error for ${objectKey}:`, e.message);
      res.status(500).json({ error: "Failed to download file" });
      return false;
    }
  }

  router.post("/api/models/:id/publish", async (req, res) => {
    const id = parseInt(req.params.id, 10);
    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
    if (!model) return res.status(404).json({ error: "Model not found" });

    const { tag: requestedTag, notes = "", jobId } = req.body || {};
    const folderName = core.safeModelFolderName(model.name);
    const meta = await readModelMeta(folderName);
    const tag = requestedTag && requestedTag.trim() ? requestedTag.trim() : nextVersionTag(meta.latest);

    if ((meta.versions || []).some((v) => v.tag === tag)) return res.status(409).json({ error: `Version "${tag}" already exists.` });
    if (!fs.existsSync(model.path)) return res.status(400).json({ error: "Model folder not found on disk" });

    const PUBLISH_ALLOW_EXTS = [".py", ".json", ".yaml", ".yml", ".txt", ".md", ".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".sh", ".toml", ".cfg", ".ini", ".pkl", ".joblib"];
    const allFiles = core.collectFiles(model.path).filter((f) => {
      const relative = path.relative(model.path, f).replace(/\\/g, "/");
      const ext = path.extname(f).toLowerCase();
      if (relative.split("/").some((part) => part.startsWith("."))) return false;
      if (["experiments", "pycache", "node_modules", "wandb", "lightning_logs", "outputs", "data", "logs"].some((d) => relative.startsWith(d + "/"))) return false;
      return PUBLISH_ALLOW_EXTS.includes(ext);
    });

    let wape = null;
    let smape = null;
    let rmse = null;
    let accuracy = null;
    if (jobId) {
      const acc = core.dbGet(
        `SELECT wape, smape, rmse, accuracypercentage
         FROM accuracy
         WHERE job_id = ?
         ORDER BY recorded_at DESC
         LIMIT 1`,
        [parseInt(jobId, 10)]
      );
      if (acc) {
        wape = acc.wape != null && Number.isFinite(Number(acc.wape)) ? Number(acc.wape) : null;
        smape = acc.smape != null && Number.isFinite(Number(acc.smape)) ? Number(acc.smape) : null;
        rmse = acc.rmse != null && Number.isFinite(Number(acc.rmse)) ? Number(acc.rmse) : null;
        accuracy = acc.accuracypercentage != null && Number.isFinite(Number(acc.accuracypercentage))
          ? Number(acc.accuracypercentage)
          : null;
      }
    }

    let fileCount = 0;
    try { await core.getMinioClient().listBuckets(); } catch (e) {
      return res.status(503).json({ error: `MinIO is unreachable: ${e.message}` });
    }

    for (const fullPath of allFiles) {
      const relative = path.relative(model.path, fullPath).replace(/\\/g, "/");
      try {
        await core.minioUpload(core.BUCKETS.models, `${folderName}/${tag}/${relative}`, fullPath);
        await core.minioUpload(core.BUCKETS.models, `${folderName}/vlatest/${relative}`, fullPath);
        fileCount++;
      } catch (e) {
        return res.status(503).json({ error: `Upload failed for "${relative}": ${e.message}.` });
      }
    }

    meta.latest = tag;
    if (!meta.versions) meta.versions = [];
    meta.versions.push({ tag, publishedAt: new Date().toISOString(), notes, jobId: jobId || null, wape, smape, rmse, accuracy });
    await core.minioPutBuffer(core.BUCKETS.models, `${folderName}/meta.json`, JSON.stringify(meta, null, 2));

    console.log(`[publish] model "${model.name}" published as ${tag} (${fileCount} files)`);
    res.json({ ok: true, tag, fileCount, wape, smape, rmse, accuracy });
  });

  router.get("/api/models/:id/versions", async (req, res) => {
    const id = parseInt(req.params.id, 10);
    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
    if (!model) return res.status(404).json({ error: "Model not found" });

    const folderName = core.safeModelFolderName(model.name);
    const meta = await readModelMeta(folderName);
    const versionsWithFiles = await Promise.all((meta.versions || []).map(async (v) => ({
      ...v,
      files: await listPublishedVersionFiles(req, id, folderName, v.tag),
    })));
    const vlatestFiles = await listPublishedVersionFiles(req, id, folderName, "vlatest");
    res.json({ latest: meta.latest, versions: versionsWithFiles, vlatest: vlatestFiles });
  });

  router.post("/api/models/:id/versions/repair", async (req, res) => {
    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [parseInt(req.params.id, 10)]);
    if (!model) return res.status(404).json({ error: "Model not found" });

    const folderName = core.safeModelFolderName(model.name);
    const allObjects = await core.minioListObjects(core.BUCKETS.models, `${folderName}/`);

    const versionSet = new Set();
    for (const obj of allObjects) {
      const relative = obj.name.slice(`${folderName}/`.length);
      const parts = relative.split("/");
      if (parts.length >= 2 && parts[0] !== "finetuned" && parts[0] !== "vlatest" && parts[0] !== "meta.json") {
        versionSet.add(parts[0]);
      }
    }

    const sorted = [...versionSet].sort((a, b) => {
      const parse = (s) => { const m = s.match(/^v(\d+)(?:\.(\d+))?$/); return m ? parseInt(m[1], 10) * 1000 + (m[2] ? parseInt(m[2], 10) : 0) : 0; };
      return parse(a) - parse(b);
    });

    const existingMeta = await readModelMeta(folderName);
    const existingByTag = Object.fromEntries((existingMeta.versions || []).map((v) => [v.tag, v]));
    const versions = sorted.map((tag) => existingByTag[tag] || {
      tag,
      publishedAt: new Date().toISOString(),
      notes: "(recovered)",
      jobId: null,
      wape: null,
      smape: null,
      rmse: null,
      accuracy: null,
    });

    const latest = sorted.length ? sorted[sorted.length - 1] : null;
    const meta = { latest, versions };
    await core.minioPutBuffer(core.BUCKETS.models, `${folderName}/meta.json`, JSON.stringify(meta, null, 2));

    res.json({ ok: true, recovered: sorted.length, versions: sorted, latest });
  });

  router.get("/api/models/:id/versions/:tag/download", async (req, res) => {
    const id = parseInt(req.params.id, 10), tag = req.params.tag;
    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
    if (!model) return res.status(404).json({ error: "Model not found" });

    const folderName = core.safeModelFolderName(model.name);
    const prefix = `${folderName}/${tag}/`;
    try {
      let objects = await core.minioListObjects(core.BUCKETS.models, prefix);
      objects = objects.filter((o) => !o.name.includes("/finetuned/"));
      if (!objects.length) return res.status(404).json({ error: `Version "${tag}" not found` });
      const files = await listPublishedVersionFiles(req, id, folderName, tag);
      res.json({ tag, files });
    } catch (e) {
      console.error(`[download] error:`, e.message);
      res.status(500).json({ error: e.message });
    }
  });

  router.get("/api/models/:id/versions/:tag/files/*", async (req, res) => {
    const id = parseInt(req.params.id, 10);
    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
    if (!model) return res.status(404).json({ error: "Model not found" });

    const tag = normalizePublishedVersionTag(req.params.tag);
    if (!tag) return res.status(404).json({ error: `Version "${req.params.tag}" not found` });

    const pathCheck = validatePublishedRelativePath(req.params[0]);
    if (!pathCheck.ok) return res.status(pathCheck.status).json({ error: pathCheck.error });

    const folderName = core.safeModelFolderName(model.name);
    await streamPublishedVersionFile(res, folderName, tag, pathCheck.relativePath);
  });

  router.delete("/api/models/:id/versions/:tag", async (req, res) => {
    const id = parseInt(req.params.id, 10), tag = req.params.tag;
    if (tag === "vlatest") return res.status(400).json({ error: "Cannot delete vlatest directly" });

    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
    if (!model) return res.status(404).json({ error: "Model not found" });

    const folderName = core.safeModelFolderName(model.name);
    const meta = await readModelMeta(folderName);

    if (meta.latest === tag) {
      try {
        const vlatestObjects = await core.minioListObjects(core.BUCKETS.models, `${folderName}/vlatest/`);
        await Promise.all(vlatestObjects.map((obj) => core.getMinioClient().removeObject(core.BUCKETS.models, obj.name)));
      } catch (e) {
        console.error(`[publish] vlatest cleanup failed:`, e.message);
      }
      const remaining = (meta.versions || []).filter((v) => v.tag !== tag);
      meta.latest = remaining.length ? remaining[remaining.length - 1].tag : null;
    }

    const versionIndex = (meta.versions || []).findIndex((v) => v.tag === tag);
    if (versionIndex === -1) return res.status(404).json({ error: `Version "${tag}" not found` });

    const prefix = `${folderName}/${tag}/`;
    try {
      const objects = await core.minioListObjects(core.BUCKETS.models, prefix);
      await Promise.all(objects.map((obj) => core.getMinioClient().removeObject(core.BUCKETS.models, obj.name)));
    } catch (e) {
      console.error(`[publish] delete objects failed for ${tag}:`, e.message);
    }

    meta.versions.splice(versionIndex, 1);
    await core.minioPutBuffer(core.BUCKETS.models, `${folderName}/meta.json`, JSON.stringify(meta, null, 2));
    res.json({ ok: true, tag });
  });

  router.get("/api/models/:id/versions/:tag/zip", async (req, res) => {
    const id = parseInt(req.params.id, 10), tag = req.params.tag;
    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [id]);
    if (!model) return res.status(404).json({ error: "Model not found" });

    const folderName = core.safeModelFolderName(model.name);
    const prefix = `${folderName}/${tag}/`;
    try {
      let objects = await core.minioListObjects(core.BUCKETS.models, prefix);
      objects = objects.filter((o) => !o.name.includes("/finetuned/"));
      if (!objects.length) return res.status(404).json({ error: `Version "${tag}" not found` });

      const zipName = `${folderName}-${tag}.zip`;
      res.setHeader("Content-Type", "application/zip");
      res.setHeader("Content-Disposition", `attachment; filename="${zipName}"`);

      const archive = archiver("zip", { zlib: { level: 1 } });
      archive.on("error", (e) => console.error("[zip] archiver error:", e));
      archive.pipe(res);

      for (const obj of objects) {
        const stream = await core.minioGetObject(core.BUCKETS.models, obj.name);
        archive.append(stream, { name: obj.name.replace(prefix, "") });
      }
      await archive.finalize();
    } catch (e) {
      if (!res.headersSent) res.status(500).json({ error: e.message });
    }
  });

  return router;
};
