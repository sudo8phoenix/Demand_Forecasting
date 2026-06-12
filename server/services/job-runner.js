const fs = require("fs");
const path = require("path");
const crypto = require("crypto");
const { spawn } = require("child_process");

function createJobRunnerService(deps) {
  const {
    BUCKETS,
    dbGet,
    dbInsert,
    dbRun,
    insertForecastArtifact,
    JOB_RUN_TIMEOUT,
    JOB_TRAIN_TIMEOUT,
    fmtMs,
    jobOutputDir,
    minioGetString,
    minioPutBuffer,
    minioUpload,
    parseMetrics,
    parseProgress,
    progress,
    procs,
    recordAccuracy,
    repairMetricModelName,
    resolveActualModelName,
    resolveActualModelNameFromLog,
    resolvedDisplayModelName,
    safeDatasetDirName,
    logPath,
    writeLog,
    writeLogMinio,
  } = deps;

  let syncModelFromMinio = async () => {};
  let syncFinetunedModelFromMinio = async () => false;

  function setSyncHandlers(handlers = {}) {
    if (typeof handlers.syncModelFromMinio === "function") syncModelFromMinio = handlers.syncModelFromMinio;
    if (typeof handlers.syncFinetunedModelFromMinio === "function") syncFinetunedModelFromMinio = handlers.syncFinetunedModelFromMinio;
  }

  function computeFileMetadata(filePath) {
    const fileBuffer = fs.readFileSync(filePath);
    return {
      sizeBytes: fileBuffer.length,
      sha256: crypto.createHash("sha256").update(fileBuffer).digest("hex"),
    };
  }

  async function uploadAndRegisterForecastArtifact({
    jobId,
    jobType,
    displayModelName,
    modelPath,
    datasetName,
    sourceFile,
  }) {
    const storageKey = `job_${jobId}/forecast.png`;
    const createdAt = Date.now();
    const sourceFilename = path.basename(sourceFile);
    const { sizeBytes, sha256 } = computeFileMetadata(sourceFile);

    await minioUpload(BUCKETS.outputs, storageKey, sourceFile);
    try {
      const row = insertForecastArtifact({
        jobId,
        jobType,
        modelName: displayModelName || "",
        modelPath: modelPath || "",
        datasetName: datasetName || "",
        artifactKind: "forecast",
        sourceFilename,
        storageBucket: BUCKETS.outputs,
        storageKey,
        mimeType: "image/png",
        sizeBytes,
        sha256,
        createdAt,
      });
      return row;
    } catch (err) {
      try {
        const client = deps.getMinioClient ? deps.getMinioClient() : null;
        if (client) await client.removeObject(BUCKETS.outputs, storageKey);
      } catch (cleanupErr) {
        console.warn(`[artifact] rollback cleanup failed for job ${jobId}: ${cleanupErr.message}`);
      }
      throw err;
    }
  }

  async function promoteTrainedModel(jobId, datasetName, modelPath, cwd, logText, startedAt, launcherModelName) {
    if (!datasetName) {
      console.log(`[promote] no dataset name for job ${jobId}; skipping promotion.`);
      return;
    }

    const safeDataset = safeDatasetDirName(datasetName);
    const activeMetaCandidates = [
      path.join(jobOutputDir(jobId), "active_model.json"),
      path.join(cwd, "experiments", "finetuned", safeDataset, "active_model.json"),
      path.join(path.dirname(modelPath || cwd), "experiments", "finetuned", safeDataset, "active_model.json"),
    ];
    const activeMetaPath = activeMetaCandidates.find((fp) => fs.existsSync(fp));
    if (!activeMetaPath) {
      console.warn(`[promote] active_model.json not found after job ${jobId}; skipping promotion.`);
      return;
    }

    let meta;
    try {
      meta = JSON.parse(fs.readFileSync(activeMetaPath, "utf8"));
    } catch (e) {
      console.error(`[promote] could not read active_model.json after job ${jobId}: ${e.message}`);
      return;
    }

    const bundlePath = meta.active_bundle_path || "";
    if (!bundlePath || !fs.existsSync(bundlePath)) {
      console.error(`[promote] active_model.json points to missing bundle: ${bundlePath}; skipping promotion.`);
      return;
    }

    const bundleStat = fs.statSync(bundlePath);
    const bundleMtimeMs = Math.floor(bundleStat.mtimeMs);
    if (bundleMtimeMs < startedAt - 5000) {
      console.error(
        `[promote] bundle mtime ${bundleMtimeMs} is older than job start ${startedAt}; ` +
        `artifact was not freshly written by job ${jobId}. Skipping promotion.`
      );
      return;
    }

    const loggedPath = parseActiveModelPath(logText);
    if (loggedPath && path.resolve(loggedPath) !== path.resolve(bundlePath)) {
      console.warn(
        `[promote] [ACTIVE_MODEL] log tag (${loggedPath}) differs from active_model.json ` +
        `(${bundlePath}). Using active_model.json.`
      );
    }

    const modelName = launcherModelName || safeDatasetDirName(datasetName);

    dbRun(
      `INSERT OR REPLACE INTO active_models
         (model_name, dataset_name, bundle_path, train_job_id, hash_sha256, artifact_mtime_ms, promoted_at)
       VALUES (?, ?, ?, ?, ?, ?, ?)`,
      [
        modelName,
        datasetName,
        bundlePath,
        jobId,
        meta.artifact_hash_sha256 || null,
        bundleMtimeMs,
        Date.now(),
      ]
    );

    console.log(
      `[promote] job ${jobId} → active model promoted for model="${modelName}" ` +
      `dataset="${datasetName}" bundle=${bundlePath} sha256=${(meta.artifact_hash_sha256 || "").slice(0, 12)}...`
    );
  }

  async function startJob(type, scriptPath, args, cwd, meta) {
    const { modelName, modelPath } = meta;
    const requestedArgs = [...args];
    const startedAt = Date.now();
    const jobId = dbInsert(
      `INSERT INTO jobs (type, model_name, model_path, dataset, extra_args, status, started_at) VALUES (?,?,?,?,?,'running',?)`,
      [type, modelName, modelPath, meta.dataset || "", meta.extraArgs || "", startedAt]
    );
    const lp = logPath(jobId), outDir = jobOutputDir(jobId);
    dbRun(`UPDATE jobs SET log_file = ? WHERE id = ?`, [lp, jobId]);
    try { fs.mkdirSync(outDir, { recursive: true }); } catch (_) {}
    progress.set(jobId, { percent: 0, detail: "", totalEpochs: 50 });

    try { await syncModelFromMinio(modelName, modelPath); }
    catch (e) { console.warn(`[minio] base weight sync skipped: ${e.message}`); }

    if (type === "run" && meta.dataset) {
      try {
        const synced = await syncFinetunedModelFromMinio(modelName, modelPath, meta.dataset);
        if (synced) {
          console.log(`[minio] finetuned weights synced for model="${modelName}" dataset="${meta.dataset}"`);
        }
      } catch (e) {
        console.warn(`[minio] finetuned sync skipped: ${e.message}`);
      }
    }

    const header = [
      `[launcher] job #${jobId} — ${type} — ${new Date().toISOString()}`,
      `[launcher] $ python ${path.basename(scriptPath)} ${args.join(" ")}`,
      "",
    ].join("\n");
    fs.writeFileSync(lp, header);
    writeLogMinio(jobId, header);

    const python = process.platform === "win32" ? "python" : "python3";
    const child = spawn(python, ["-u", scriptPath, ...args], {
      cwd,
      stdio: ["ignore", "pipe", "pipe"],
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
        PYTHONIOENCODING: "utf-8",
        JOB_OUTPUT_DIR: outDir,
        JOB_ID: String(jobId),
      },
    });
    procs.set(jobId, child);
    console.log(`[job ${jobId}] started PID ${child.pid}`);

    const timeoutMs = type === "train" ? JOB_TRAIN_TIMEOUT : JOB_RUN_TIMEOUT;
    const jobTimer = setTimeout(() => {
      if (procs.has(jobId)) {
        console.warn(`[job ${jobId}] timed out after ${timeoutMs}ms, killing...`);
        try { child.kill("SIGTERM"); } catch (_) {}
        setTimeout(() => { try { child.kill("SIGKILL"); } catch (_) {} }, 5000);
        const timedOutAt = Date.now();
        dbRun(
          `UPDATE jobs SET status='failed', fail_reason='Job timed out', ended_at=?, duration_ms=? WHERE id=? AND status='running'`,
          [timedOutAt, timedOutAt - startedAt, jobId]
        );
        procs.delete(jobId);
      }
    }, timeoutMs);

    child.stdout.on("data", (d) => { const t = d.toString(); writeLog(lp, t); writeLogMinio(jobId, t); parseProgress(t, jobId); });
    child.stderr.on("data", (d) => { const t = d.toString(); writeLog(lp, t); writeLogMinio(jobId, t); });

    const cleanup = async () => {
      setTimeout(() => { deps.logBuffers.delete(jobId); }, 30000);
    };

    child.on("close", async (code) => {
      clearTimeout(jobTimer);
      console.log(`[debug] close fired job=${jobId} type=${type} fromPipeline=${meta.fromPipeline}`);
      const endedAt = Date.now(), duration_ms = endedAt - startedAt;
      const resolvedModelName = resolveActualModelName(type, requestedArgs, meta, cwd);
      const row = dbGet(`SELECT status, fail_reason FROM jobs WHERE id = ?`, [jobId]);
      procs.delete(jobId);
      progress.delete(jobId);

      if (row?.status === "failed") {
        dbRun(`UPDATE jobs SET ended_at=?, duration_ms=? WHERE id=? AND status='failed'`, [endedAt, duration_ms, jobId]);
        writeLog(lp, `\n[ERROR] ${row.fail_reason || "Job failed"}. Duration: ${fmtMs(duration_ms)}\n`);
        writeLogMinio(jobId, `\n[ERROR] ${row.fail_reason || "Job failed"}. Duration: ${fmtMs(duration_ms)}\n`);
      } else if (row?.status === "cancelled") {
        dbRun(`UPDATE jobs SET ended_at=?, duration_ms=? WHERE id=?`, [endedAt, duration_ms, jobId]);
        writeLog(lp, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
        writeLogMinio(jobId, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
      } else if (code === 0) {
        writeLog(lp, `\n[DONE] Duration: ${fmtMs(duration_ms)}\n`);
        writeLogMinio(jobId, `\n[DONE] Duration: ${fmtMs(duration_ms)}\n`);
        const logText = fs.existsSync(lp) ? fs.readFileSync(lp, "utf8") : "";
        const finalModelName = resolveActualModelNameFromLog(type, logText, resolvedModelName, cwd);
        const displayModelName = resolvedDisplayModelName(finalModelName, jobId, meta.modelPath);
        dbRun(`UPDATE jobs SET status="done", model_name=?, exit_code=0, ended_at=?, duration_ms=? WHERE id=?`, [displayModelName, endedAt, duration_ms, jobId]);

        if (type === "train") {
          try {
            await promoteTrainedModel(jobId, meta.dataset, meta.modelPath, cwd, logText, startedAt, meta.modelName);
          } catch (e) {
            console.error(`[promote] job ${jobId} promotion failed:`, e.message);
          }
        }

        if (!meta.fromPipeline && !deps.recordedJobs.has(jobId)) {
          deps.recordedJobs.add(jobId);
          const { smape, wape, rmse } = parseMetrics(logText);
          console.log(`[debug] parsed metrics — smape=${smape} wape=${wape} rmse=${rmse}`);
          if (smape !== null || wape !== null || rmse !== null) {
            try { recordAccuracy(displayModelName, meta.dataset, smape, wape, rmse, jobId, null); }
            catch (e) { console.error(`[accuracy] recordAccuracy failed:`, e.message); }
          }
        }

        const forecastFile = findForecastImage(jobId, meta.modelPath, startedAt, type);
        if (forecastFile) {
          try {
            const forecastArtifact = await uploadAndRegisterForecastArtifact({
              jobId,
              jobType: type,
              displayModelName,
              modelPath: meta.modelPath || "",
              datasetName: meta.dataset || "",
              sourceFile: forecastFile,
            });
            if (forecastArtifact) {
              console.log(
                `[artifact] forecast recorded for job ${jobId}: ` +
                `key=${forecastArtifact.storage_key} source=${forecastArtifact.source_filename} ` +
                `bytes=${forecastArtifact.size_bytes ?? 0} sha256=${String(forecastArtifact.sha256 || "").slice(0, 12)}...`
              );
            } else {
              console.log(`[artifact] no per-job artifact was produced for job ${jobId}`);
            }
          } catch (e) {
            console.error(`[artifact] forecast upload/register failed for job ${jobId}:`, e.message);
          }
        } else {
          console.log(`[artifact] no per-job artifact was produced for job ${jobId}`);
        }
      } else if (code !== null) {
        const reason = `Exited with code ${code}`;
        const displayModelName = resolvedDisplayModelName(resolvedModelName, jobId, meta.modelPath);
        dbRun(`UPDATE jobs SET status='failed', model_name=?, exit_code=?, fail_reason=?, ended_at=?, duration_ms=? WHERE id=?`, [displayModelName, code, reason, endedAt, duration_ms, jobId]);
        writeLog(lp, `\n[ERROR] ${reason}. Duration: ${fmtMs(duration_ms)}\n`);
        writeLogMinio(jobId, `\n[ERROR] ${reason}. Duration: ${fmtMs(duration_ms)}\n`);
      } else {
        const displayModelName = resolvedDisplayModelName(resolvedModelName, jobId, meta.modelPath);
        dbRun(`UPDATE jobs SET status='cancelled', model_name=?, ended_at=?, duration_ms=? WHERE id=?`, [displayModelName, endedAt, duration_ms, jobId]);
        writeLog(lp, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
        writeLogMinio(jobId, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
      }

      const finalBuf = deps.logBuffers.get(jobId);
      if (finalBuf) {
        deps.logBuffers.delete(jobId);
        try {
          const objectName = `job_${jobId}.log`;
          let existing = "";
          try { existing = await minioGetString(BUCKETS.logs, objectName); } catch (_) {}
          await minioPutBuffer(BUCKETS.logs, objectName, existing + finalBuf);
          console.log(`[minio] final log flushed for job ${jobId}`);
        } catch (e) {
          console.error(`[minio] final log flush failed for job ${jobId}:`, e.message);
        }
      }
      await cleanup();
    });

    child.on("error", (err) => {
      procs.delete(jobId); progress.delete(jobId);
      const endedAt = Date.now();
      dbRun(`UPDATE jobs SET status='failed', fail_reason=?, ended_at=?, duration_ms=? WHERE id=?`, [err.message, endedAt, endedAt - startedAt, jobId]);
      writeLog(lp, `\n[ERROR] ${err.message}\n`);
      writeLogMinio(jobId, `\n[ERROR] ${err.message}\n`);
      cleanup();
    });

    return jobId;
  }

  function findForecastImage(jobId, modelPath, startedAt, type = "") {
    const freshnessGraceMs = 2000;
    const outDir = jobOutputDir(jobId);
    console.log(`[forecast] outDir: ${outDir}, exists: ${fs.existsSync(outDir)}`);
    const preferredNames = type === "train"
      ? ["forecast.png", "forecast_inference.png"]
      : ["forecast_inference.png", "forecast.png"];
    const freshForecastCandidates = [];

    if (fs.existsSync(outDir)) {
      const files = fs.readdirSync(outDir);
      console.log(`[forecast] files in outDir:`, files);
      for (const name of preferredNames) {
        const explicit = path.join(outDir, name);
        if (fs.existsSync(explicit)) return explicit;
      }
    }

    const resolvedModelPath = String(modelPath || "").trim();
    if (type === "train" && resolvedModelPath && fs.existsSync(resolvedModelPath)) {
      const stat = fs.statSync(resolvedModelPath);
      if (stat.isFile()) {
        freshForecastCandidates.push(path.dirname(resolvedModelPath));
      } else if (stat.isDirectory()) {
        freshForecastCandidates.push(
          resolvedModelPath,
          path.join(resolvedModelPath, "artifact"),
          path.join(resolvedModelPath, "artifacts"),
          path.join(resolvedModelPath, "job_artifacts"),
        );
      }
    }

    for (const candidateDir of freshForecastCandidates) {
      if (!candidateDir || !fs.existsSync(candidateDir) || !fs.statSync(candidateDir).isDirectory()) continue;
      for (const name of preferredNames) {
        const explicit = path.join(candidateDir, name);
        if (!fs.existsSync(explicit)) continue;
        try {
          const stat = fs.statSync(explicit);
          if (Number.isFinite(startedAt) && stat.mtimeMs < (startedAt - freshnessGraceMs)) continue;
          console.log(`[forecast] using fresh fallback forecast from ${explicit} (mtime=${stat.mtimeMs}, startedAt=${startedAt})`);
          return explicit;
        } catch (_) {}
      }
    }
    console.warn(`[forecast] no per-job forecast PNG found for job ${jobId}`);
    return null;
  }

  function parseActiveModelPath(logText) {
    if (!logText) return "";
    const m = logText.match(/^\[ACTIVE_MODEL\]\s+(.+)$/m);
    return m ? m[1].trim() : "";
  }

  return {
    findForecastImage,
    parseActiveModelPath,
    promoteTrainedModel,
    setSyncHandlers,
    startJob,
  };
}

module.exports = { createJobRunnerService };
