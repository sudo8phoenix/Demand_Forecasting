const express = require("express");
const fs = require("fs");
const path = require("path");

module.exports = function createJobsRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  function withJobIdSuffix(name, jobId) {
    const trimmed = String(name || "").trim();
    const normalizedJobId = Number(jobId);
    if (!trimmed || !Number.isInteger(normalizedJobId) || normalizedJobId <= 0) return trimmed;
    const suffix = `_${normalizedJobId}`;
    return trimmed.endsWith(suffix) ? trimmed : `${trimmed}${suffix}`;
  }

  function parseJobExtraArgs(job) {
    const raw = job?.extra_args;
    if (!raw) return {};
    if (typeof core.parseStoredJsonObject === "function") {
      const parsed = core.parseStoredJsonObject(raw);
      if (parsed && typeof parsed === "object") return parsed;
    }
    try {
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch (_) {
      return {};
    }
  }

  function resolveM5PipelineArtifacts(job) {
    if (job?.type !== "pipeline") return null;
    const meta = parseJobExtraArgs(job);
    const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
    const runId = String(conf.run_id || meta?.run_id || "").trim();
    const configuredWorkDir = String(conf.work_dir || process.env.M5_WORK_DIR || "/app/m5_runs").trim();
    const artifactDirFromConf = String(conf.model_artifact || "").trim();
    const candidateDirs = [];

    if (artifactDirFromConf) {
      candidateDirs.push(artifactDirFromConf);
      const ext = path.extname(artifactDirFromConf).toLowerCase();
      if (ext === ".joblib" || ext === ".pkl" || ext === ".pickle") {
        candidateDirs.push(path.dirname(artifactDirFromConf));
      }
    }
    if (runId) {
      candidateDirs.push(path.join(configuredWorkDir, runId, "artifact"));
      candidateDirs.push(path.join(configuredWorkDir, runId));
    }

    const preferredNames = ["model.joblib", "model_bundle.joblib", "model.pkl", "model.pickle"];
    for (const candidateDir of candidateDirs) {
      if (!candidateDir || !fs.existsSync(candidateDir)) continue;
      const stat = fs.statSync(candidateDir);
      if (stat.isFile()) {
        const ext = path.extname(candidateDir).toLowerCase();
        if ([".joblib", ".pkl", ".pickle"].includes(ext)) {
          return {
            bundleSourcePath: candidateDir,
            artifactDir: path.dirname(candidateDir),
            runId,
          };
        }
        continue;
      }
      if (!stat.isDirectory()) continue;
      for (const name of preferredNames) {
        const bundlePath = path.join(candidateDir, name);
        if (fs.existsSync(bundlePath) && fs.statSync(bundlePath).isFile()) {
          return {
            bundleSourcePath: bundlePath,
            artifactDir: candidateDir,
            runId,
          };
        }
      }
    }
    return null;
  }

  function isChronosZeroShotJob(job) {
    const meta = parseJobExtraArgs(job);
    const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
    return String(conf.model_type || meta?.model_type || "").trim() === "chronos_2";
  }

  async function storeJobArtifact(req, res, artifactKind, sourceFilename, mimeType, objectName, defaultLabel) {
    const id = parseInt(req.params.id, 10);
    try {
      const job = core.dbGet(`SELECT id, type, model_name, model_path, dataset FROM jobs WHERE id = ?`, [id]);
      if (!job) return res.status(404).json({ error: "Not found" });
      const payload = Buffer.isBuffer(req.body) ? req.body : Buffer.from(req.body || "");
      await core.minioPutBuffer(core.BUCKETS.outputs, objectName, payload);
      const sha256 = require("crypto").createHash("sha256").update(payload).digest("hex");
      try {
        core.insertForecastArtifact({
          jobId: id,
          jobType: job.type || "",
          modelName: job.model_name || "",
          modelPath: job.model_path || "",
          datasetName: job.dataset || "",
          artifactKind,
          sourceFilename,
          storageBucket: core.BUCKETS.outputs,
          storageKey: objectName,
          mimeType,
          sizeBytes: payload.length,
          sha256,
          createdAt: Date.now(),
        });
      } catch (e) {
        try {
          await core.getMinioClient().removeObject(core.BUCKETS.outputs, objectName);
          console.warn(`[artifact] removed uploaded ${artifactKind} object after DB insert failure for job ${id}`);
        } catch (cleanupErr) {
          console.warn(`[artifact] failed to remove uploaded ${artifactKind} object after DB insert failure for job ${id}: ${cleanupErr.message}`);
        }
        throw e;
      }
      res.json({ ok: true, artifact_kind: artifactKind, label: defaultLabel });
    } catch (err) {
      res.status(500).json({ error: err.message });
    }
  }

  router.post("/api/pipeline", async (req, res) => {
    const { modelId, datasetId, table = "energy_consumption", gluontsName = "electricity", mode = "train" } = req.body;
    if (!modelId) return res.status(400).json({ error: "modelId required" });
    const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [modelId]);
    const dataset = datasetId ? core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [datasetId]) : null;
    if (!model) return res.status(400).json({ error: "Model not found" });
    try {
      core.assertModelPreflight({ modelPath: model.path, datasetPath: dataset ? core.normalizeDatasetPathForJob(dataset.path || "") : "" });
    } catch (e) {
      return res.status(400).json({ error: e.message });
    }
    const conf = { model_name: model.name, dataset_name: dataset ? dataset.name : "", table, gluonts_name: gluontsName, mode };
    if (mode === "inference") {
      const active = core.dbGet("SELECT * FROM active_models WHERE model_name = ? AND dataset_name = ?", [model.name, conf.dataset_name]);
      if (!active || !fs.existsSync(active.bundle_path)) {
        return res.status(400).json({ error: `No trained model bundle found for dataset "${conf.dataset_name}". Please run Training first.` });
      }
    }
    try {
      const data = await core.triggerAirflowDag("launcher_pipeline", conf);
      const jobId = core.createAirflowBackedJob({
        dagId: "launcher_pipeline",
        dagRunId: data.dag_run_id,
        datasetName: dataset ? dataset.name : "",
        description: `Airflow DAG launcher_pipeline run ${data.dag_run_id}`,
      });
      res.json({ ok: true, dagRunId: data.dag_run_id, conf, jobId });
    } catch (e) {
      res.status(502).json({ error: e.message });
    }
  });

  router.get("/api/jobs", async (req, res) => {
    const q = (req.query.search || "").trim(), like = `%${q}%`;
    const page = Math.max(1, parseInt(req.query.page || "1", 10) || 1);
    const limit = Math.min(200, Math.max(1, parseInt(req.query.limit || "200", 10) || 200));
    const offset = (page - 1) * limit;
    const where = q
      ? "WHERE model_name LIKE ? OR dataset LIKE ? OR type LIKE ? OR status LIKE ? OR EXISTS (SELECT 1 FROM models m WHERE (m.source_job_id = jobs.id OR m.job_id = jobs.id OR m.path = jobs.model_path) AND m.name LIKE ?)"
      : "";
    const params = q ? [like, like, like, like, like] : [];
    const total = (core.dbGet(`SELECT COUNT(*) AS cnt FROM jobs ${where}`, params) || {}).cnt || 0;
    const jobs = core.dbAll(`SELECT * FROM jobs ${where} ORDER BY started_at DESC LIMIT ? OFFSET ?`, [...params, limit, offset]);
    const syncedJobs = await Promise.all(jobs.map((j) => {
      if (core.isAirflowBackedJob(j)) return core.syncAirflowBackedJob(j);
      return Promise.resolve(core.enrichJob({ ...j, duration_ms: core.procs.has(j.id) ? Date.now() - j.started_at : j.duration_ms }));
    }));
    res.json({
      jobs: syncedJobs,
      total,
      page,
      pageSize: limit,
      totalPages: total ? Math.ceil(total / limit) : 1,
    });
  });

  router.get("/api/jobs/resolve-airflow", (req, res) => {
    const dagId = String(req.query.dagId || "").trim();
    const dagRunId = String(req.query.dagRunId || "").trim();
    if (!dagId || !dagRunId) {
      return res.status(400).json({ error: "dagId and dagRunId are required" });
    }

    const jobs = core.dbAll(
      `SELECT * FROM jobs
       WHERE type = 'pipeline' AND extra_args LIKE ?
       ORDER BY started_at DESC, id DESC
       LIMIT 200`,
      [`%"dag_run_id":"${dagRunId.replace(/"/g, '\\"')}"%`]
    );

    const job = jobs.find((candidate) => {
      const meta = parseJobExtraArgs(candidate);
      return meta?.dag_id === dagId && meta?.dag_run_id === dagRunId;
    });

    if (!job) return res.status(404).json({ error: "Airflow-backed job not found" });
    return res.json({ jobId: job.id });
  });

  router.get("/api/jobs/:id", async (req, res) => {
    const id = parseInt(req.params.id);
    const job = core.dbGet(`SELECT * FROM jobs WHERE id = ?`, [id]);
    if (!job) return res.status(404).json({ error: "Not found" });
    try {
      const cfg = core.loadModelConfig(job.model_path);
      if (cfg) {
        job.train_script = cfg.train_script;
        job.run_script = cfg.run_script;
        job.dataset_param = cfg.dataset_param;
        job.model_type = cfg.model_type;
      }
    } catch (_) {}
    const resolvedJob = core.isAirflowBackedJob(job)
      ? await core.syncAirflowBackedJob(job)
      : core.enrichJob({ ...job, duration_ms: core.procs.has(id) ? Date.now() - job.started_at : job.duration_ms });
    res.json(resolvedJob);
  });

  router.post("/api/jobs/:id/save-model", async (req, res) => {
    const id = parseInt(req.params.id, 10);
    const requestedName = String(req.body?.name || "").trim();
    if (!requestedName) return res.status(400).json({ error: "name required" });
    const name = withJobIdSuffix(requestedName, id);

    const job = core.dbGet(`SELECT * FROM jobs WHERE id = ?`, [id]);
    if (!job) return res.status(404).json({ error: "Job not found" });
    if (isChronosZeroShotJob(job)) {
      return res.status(400).json({
        error: "Chronos-2 zero-shot M5 jobs do not create saveable trained model artifacts. Download the predictions artifact instead.",
      });
    }
    if (job.status !== "done") return res.status(400).json({ error: "Only completed jobs can be saved as models" });
    if (core.dbGet(`SELECT id FROM models WHERE name = ?`, [name])) {
      return res.status(409).json({ error: "Model name already exists" });
    }

    try {
      const modelRoot = core.resolveWritableModelsRoot();
      const modelDir = path.join(modelRoot, core.safeModelFolderName(name));
      if (fs.existsSync(modelDir)) return res.status(409).json({ error: `Model folder already exists: ${modelDir}` });

      fs.mkdirSync(modelDir, { recursive: true });
      if (job.model_path && fs.existsSync(job.model_path)) {
        const stat = fs.statSync(job.model_path);
        if (stat.isDirectory()) {
          core.copyDirectoryRecursive(job.model_path, modelDir);
        } else if (stat.isFile()) {
          fs.copyFileSync(job.model_path, path.join(modelDir, path.basename(job.model_path)));
        }
      }

      const artifactsDir = path.join(modelDir, "job_artifacts");
      const sourceArtifactsDir = core.jobOutputDir(id);
      if (fs.existsSync(sourceArtifactsDir)) {
        core.copyDirectoryRecursive(sourceArtifactsDir, artifactsDir);
      }

      const bundleCandidates = [
        path.join(artifactsDir, "model.joblib"),
        path.join(artifactsDir, "model_bundle.joblib"),
        path.join(artifactsDir, "model.pkl"),
        path.join(artifactsDir, "model.pickle"),
      ];
      let bundleFileName = "model.joblib";
      let bundleSourcePath = bundleCandidates.find((candidate) => fs.existsSync(candidate) && fs.statSync(candidate).isFile()) || "";
      if (!bundleSourcePath) {
        const activeModelCandidates = [
          path.join(artifactsDir, "active_model.json"),
          path.join(sourceArtifactsDir, "active_model.json"),
        ];
        for (const activePath of activeModelCandidates) {
          if (!fs.existsSync(activePath)) continue;
          try {
            const meta = JSON.parse(fs.readFileSync(activePath, "utf8"));
            const activeBundlePath = String(meta?.active_bundle_path || "").trim();
            if (activeBundlePath && fs.existsSync(activeBundlePath) && fs.statSync(activeBundlePath).isFile()) {
              bundleSourcePath = activeBundlePath;
              break;
            }
          } catch (e) {
            console.warn(`[save-model] could not parse ${activePath}: ${e.message}`);
          }
        }
      }
      if (!bundleSourcePath && job.model_path && fs.existsSync(job.model_path)) {
        const stat = fs.statSync(job.model_path);
        if (stat.isFile() && [".joblib", ".pkl"].includes(path.extname(job.model_path).toLowerCase())) {
          bundleSourcePath = job.model_path;
        } else if (stat.isDirectory()) {
          const sourceCandidates = [
            path.join(job.model_path, "model.joblib"),
            path.join(job.model_path, "model_bundle.joblib"),
            path.join(job.model_path, "model.pkl"),
            path.join(job.model_path, "model.pickle"),
          ];
          bundleSourcePath = sourceCandidates.find((candidate) => fs.existsSync(candidate) && fs.statSync(candidate).isFile()) || "";
        }
      }
      if (!bundleSourcePath) {
        const resolvedM5 = resolveM5PipelineArtifacts(job);
        if (resolvedM5?.artifactDir && fs.existsSync(resolvedM5.artifactDir) && fs.statSync(resolvedM5.artifactDir).isDirectory()) {
          core.copyDirectoryRecursive(resolvedM5.artifactDir, artifactsDir);
        }
        if (resolvedM5?.bundleSourcePath) {
          bundleSourcePath = resolvedM5.bundleSourcePath;
        }
      }
      if (!bundleSourcePath) {
        return res.status(500).json({ error: "No reusable .joblib/.pkl bundle was found for this job" });
      }
      if (bundleSourcePath) {
        const ext = path.extname(bundleSourcePath).toLowerCase();
        bundleFileName = ext === ".pkl" ? "model.pkl" : "model.joblib";
        fs.copyFileSync(bundleSourcePath, path.join(modelDir, bundleFileName));
      }

      const repoRoot = require("../config").ROOT_DIR;
      for (const helperFile of ["train_wrapper.py", "run_wrapper.py", "model_wrapper.py", "_model_requirements.py"]) {
        const sourceHelper = path.join(repoRoot, helperFile);
        const destHelper = path.join(modelDir, helperFile);
        if (fs.existsSync(sourceHelper) && !fs.existsSync(destHelper)) {
          fs.copyFileSync(sourceHelper, destHelper);
        }
      }

      core.writeFileAtomic(
        path.join(modelDir, "model.json"),
        JSON.stringify(core.buildSavedModelConfig(job, name, bundleFileName), null, 2)
      );
      core.writeFileAtomic(
        path.join(modelDir, "metadata.json"),
        JSON.stringify({
          name,
          source: "job",
          source_job_id: id,
          source_model_name: job.model_name,
          source_model_path: job.model_path,
          dataset_name: job.dataset || "",
          pipeline_run_id: resolveM5PipelineArtifacts(job)?.runId || "",
          saved_at: Date.now(),
        }, null, 2)
      );

      core.clearDeletedModelMarker(name, modelDir);
      const parent = core.dbGet(`SELECT id, name FROM models WHERE path = ? OR name = ? ORDER BY id ASC LIMIT 1`, [job.model_path, job.model_name]);
      const modelId = core.dbInsert(
        `INSERT INTO models
           (name, path, created_at, source, source_kind, parent_model_id, parent_model_name,
            original_model_id, job_id, source_job_id, dataset_name, artifact_path)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          name,
          modelDir,
          Date.now(),
          "trained",
          job.type || "",
          parent?.id || null,
          parent?.name || job.model_name || "",
          parent?.id || null,
          id,
          id,
          job.dataset || "",
          artifactsDir,
        ]
      );
      const model = core.dbGet(`SELECT * FROM models WHERE id = ?`, [modelId]);

      const folderName = core.safeModelFolderName(name);
      for (const fullPath of core.collectFiles(modelDir)) {
        const relative = path.relative(modelDir, fullPath).replace(/\\/g, "/");
        try { await core.minioUpload(core.BUCKETS.models, `${folderName}/${relative}`, fullPath); }
        catch (e) { console.error(`[minio] saved model upload failed for ${relative}:`, e.message); }
      }

      return res.status(201).json({ ok: true, model });
    } catch (e) {
      return res.status(500).json({ error: e.message });
    }
  });

  router.get("/api/jobs/:id/log", async (req, res) => {
    const id = parseInt(req.params.id);
    if (core.procs.has(id)) {
      const job = core.dbGet(`SELECT log_file FROM jobs WHERE id = ?`, [id]);
      if (!job?.log_file || !fs.existsSync(job.log_file)) return res.json({ log: "", size: 0 });
      try {
        const stat = fs.statSync(job.log_file);
        const offset = Math.max(0, parseInt(req.query.offset || "0", 10));
        if (offset >= stat.size) return res.json({ log: "", size: stat.size });
        const buf = Buffer.alloc(stat.size - offset), fd = fs.openSync(job.log_file, "r");
        fs.readSync(fd, buf, 0, buf.length, offset);
        fs.closeSync(fd);
        return res.json({ log: buf.toString("utf8"), size: stat.size });
      } catch {
        return res.json({ log: "", size: 0 });
      }
    }
    try {
      const text = await core.minioGetString(core.BUCKETS.logs, `job_${id}.log`);
      return res.json({ log: text, size: Buffer.byteLength(text, "utf8") });
    } catch (_) {
      const job = core.dbGet(`SELECT log_file FROM jobs WHERE id = ?`, [id]);
      if (job?.log_file && fs.existsSync(job.log_file)) {
        try {
          const text = fs.readFileSync(job.log_file, "utf8");
          return res.json({ log: text, size: Buffer.byteLength(text, "utf8") });
        } catch {}
      }
      return res.json({ log: "", size: 0 });
    }
  });

  router.post("/api/jobs/:id/cancel", (req, res) => {
    const jobId = parseInt(req.params.id);
    const proc = core.procs.get(jobId);
    if (!proc) {
      const job = core.dbGet("SELECT status FROM jobs WHERE id = ?", [jobId]);
      if (!job) return res.status(404).json({ error: "Job not found" });
      if (job.status !== "running") return res.json({ ok: true, message: "Job already finished" });
      core.dbRun("UPDATE jobs SET status=?, fail_reason=?, ended_at=? WHERE id=?", ["cancelled", "Cancelled by user", Date.now(), jobId]);
      return res.json({ ok: true });
    }
    try {
      proc.kill("SIGTERM");
      setTimeout(() => {
        try { proc.kill("SIGKILL"); } catch (_) {}
      }, 5000);
      core.dbRun("UPDATE jobs SET status=?, fail_reason=?, ended_at=? WHERE id=?", ["cancelled", "Cancelled by user", Date.now(), jobId]);
      core.procs.delete(jobId);
      res.json({ ok: true });
    } catch (e) {
      res.status(500).json({ error: e.message });
    }
  });

  router.get("/api/jobs/:id/progress", (req, res) => {
    const id = parseInt(req.params.id), p = core.progress.get(id);
    res.json(p ? { percent: p.percent, detail: p.detail, running: core.procs.has(id) } : { percent: 0, detail: "", running: false });
  });

  router.post("/api/train", async (req, res) => {
    try {
      let modelPath, modelName, datasetName = "", datasetPath = "";
      if (req.body.modelId) {
        const m = core.dbGet(`SELECT * FROM models WHERE id = ?`, [req.body.modelId]);
        if (!m) return res.status(400).json({ error: "Model not found" });
        modelPath = m.path;
        modelName = m.name;
      } else {
        modelPath = req.body.modelPath;
        if (!modelPath) return res.status(400).json({ error: "modelId or modelPath required" });
      }
      if (req.body.datasetId) {
        const d = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [req.body.datasetId]);
        if (!d) return res.status(400).json({ error: "Dataset not found" });
        datasetName = d.name;
        datasetPath = core.normalizeDatasetPathForJob(d.path || "");
      } else if (req.body.datasetPath) {
        const filename = path.basename(req.body.datasetPath.replace(/\\/g, "/"));
        datasetPath = core.normalizeDatasetPathForJob(req.body.datasetPath);
        datasetName = path.parse(filename).name;
      } else {
        return res.status(400).json({ error: "A dataset must be selected for training. Please select or upload a dataset." });
      }
      core.assertGenericDatasetFile(datasetPath, "training");
      const cfg = core.loadModelConfig(modelPath);
      if (!cfg) return res.status(400).json({ error: "No recognised model config found" });
      if (!modelName) modelName = cfg.name;
      const scriptDir = cfg._folder || modelPath;
      const jobCwd = cfg._cwd || scriptDir;
      const runtimeModelPath = cfg._cwd || modelPath;
      const scriptPath = path.join(scriptDir, cfg.train_script);
      if (!fs.existsSync(scriptPath)) return res.status(400).json({ error: "train_script not found" });
      const extraArgs = req.body.extraArgs || "";
      const args = ["--dataset", datasetName];
      if (datasetPath) args.push("--dataset_path", datasetPath);
      if (cfg.model_param) args.push(cfg.model_param, cfg._runtimeModelValue || cfg._pklFile || modelPath);
      args.push(...core.inferTrainArgsFromCsv(datasetPath, args));
      if (extraArgs.trim()) args.push(...extraArgs.trim().split(/\s+/));
      if (!cfg.model_param) {
        const sanitizedArgs = core.stripArgWithValue(args, ["--model", "--model_path"]);
        args.length = 0;
        args.push(...sanitizedArgs);
      }
      core.assertModelPreflight({ modelPath, datasetPath, extraArgs }, args);
      const jobId = await core.startJob("train", scriptPath, args, jobCwd, { modelName, modelPath: runtimeModelPath, dataset: datasetName, extraArgs });
      res.status(202).json({ ok: true, jobId });
    } catch (e) {
      res.status(400).json({ error: e.message });
    }
  });

  router.post("/api/run", async (req, res) => {
    try {
      let modelPath, modelName, datasetName = "", datasetPath = "";
      if (req.body.modelId) {
        const m = core.dbGet(`SELECT * FROM models WHERE id = ?`, [req.body.modelId]);
        if (!m) return res.status(400).json({ error: "Model not found" });
        modelPath = m.path;
        modelName = m.name;
      } else {
        modelPath = req.body.modelPath;
        if (!modelPath) return res.status(400).json({ error: "modelId or modelPath required" });
      }
      if (req.body.datasetId) {
        const d = core.dbGet(`SELECT * FROM datasets WHERE id = ?`, [req.body.datasetId]);
        if (!d) return res.status(400).json({ error: "Dataset not found" });
        datasetName = d.name;
        datasetPath = core.normalizeDatasetPathForJob(d.test_path || d.path || "");
      } else if (req.body.datasetPath) {
        const filename = path.basename(req.body.datasetPath.replace(/\\/g, "/"));
        datasetPath = core.normalizeDatasetPathForJob(req.body.datasetPath);
        datasetName = path.parse(filename).name;
      }
      core.assertGenericDatasetFile(datasetPath, "run");
      const cfg = core.loadModelConfig(modelPath);
      if (!cfg) return res.status(400).json({ error: "No recognised model config found" });
      if (!modelName) modelName = cfg.name;
      const scriptDir = cfg._folder || modelPath;
      const jobCwd = cfg._cwd || scriptDir;
      const runtimeModelPath = cfg._cwd || modelPath;
      const scriptPath = path.join(scriptDir, cfg.run_script);
      if (!fs.existsSync(scriptPath)) return res.status(400).json({ error: "run_script not found" });
      const extraArgs = req.body.extraArgs || "";
      const args = ["--dataset", datasetName || "unknown"];
      if (datasetPath) args.push("--dataset_path", datasetPath);
      const modelToLoad = cfg._runtimeModelValue || cfg._pklFile || modelPath;
      if (cfg.model_param) args.push(cfg.model_param, modelToLoad);
      else args.push("--model", modelToLoad);
      const activeBundlePath = core.scriptSupportsModelBundlePath(scriptPath)
        ? core.activeBundlePathForRun(modelName, datasetName)
        : "";
      if (activeBundlePath) args.push("--model-bundle-path", activeBundlePath);
      if (extraArgs.trim()) args.push(...extraArgs.trim().split(/\s+/));
      core.assertModelPreflight({ modelPath, datasetPath, extraArgs }, args);
      const jobId = await core.startJob("run", scriptPath, args, jobCwd, { modelName, modelPath: runtimeModelPath, dataset: datasetName, extraArgs });
      res.status(202).json({ ok: true, jobId });
    } catch (e) {
      res.status(400).json({ error: e.message });
    }
  });

  router.post("/api/jobs/:id/forecast.png", express.raw({ type: "image/png", limit: "10mb" }), async (req, res) => {
    const id = parseInt(req.params.id, 10);
    return storeJobArtifact(req, res, "forecast", "forecast.png", "image/png", `job_${id}/forecast.png`, "forecast");
  });

  router.get("/api/jobs/:id/forecast.png", async (req, res) => {
    const id = parseInt(req.params.id);
    try {
      const artifact = core.getForecastArtifactForJob(id, "forecast");
      if (!artifact) return res.status(404).json({ error: "Forecast image not found for this job" });
      const stream = await core.minioGetObject(artifact.storage_bucket, artifact.storage_key);
      res.setHeader("Content-Type", artifact.mime_type || "image/png");
      res.setHeader("Cache-Control", "no-store");
      return stream.pipe(res);
    } catch (_) {
      return res.status(404).json({ error: "Forecast image not found for this job" });
    }
  });

  router.post("/api/jobs/:id/predictions.csv", express.raw({ type: "text/csv", limit: "10mb" }), async (req, res) => {
    const id = parseInt(req.params.id, 10);
    return storeJobArtifact(req, res, "predictions", "predictions.csv", "text/csv", `job_${id}/predictions.csv`, "predictions");
  });

  router.get("/api/jobs/:id/predictions.csv", async (req, res) => {
    const id = parseInt(req.params.id);
    try {
      const artifact = core.getForecastArtifactForJob(id, "predictions");
      if (!artifact) return res.status(404).json({ error: "Predictions file not found for this job" });
      const stream = await core.minioGetObject(artifact.storage_bucket, artifact.storage_key);
      res.setHeader("Content-Type", artifact.mime_type || "text/csv");
      res.setHeader("Cache-Control", "no-store");
      return stream.pipe(res);
    } catch (_) {
      return res.status(404).json({ error: "Predictions file not found for this job" });
    }
  });

  router.get("/api/jobs/:id/forecast-artifacts", async (req, res) => {
    const id = parseInt(req.params.id, 10);
    const job = core.dbGet(`SELECT id FROM jobs WHERE id = ?`, [id]);
    if (!job) return res.status(404).json({ error: "Not found" });
    const artifacts = core.listForecastArtifactsForJob(id);
    res.json({ artifacts });
  });

  router.get("/api/forecast-artifacts/latest", async (req, res) => {
    const modelName = String(req.query.modelName || "").trim();
    const datasetName = String(req.query.datasetName || "").trim();
    const jobType = String(req.query.jobType || "").trim();
    if (!modelName || !datasetName) {
      return res.status(400).json({ error: "modelName and datasetName are required" });
    }
    const artifact = core.findLatestForecastArtifact(modelName, datasetName, jobType);
    if (!artifact) return res.status(404).json({ error: "Forecast artifact not found" });
    res.json({ artifact });
  });

  return router;
};
