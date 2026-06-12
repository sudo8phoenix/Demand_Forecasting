const fs = require("fs");
const path = require("path");

function createJobDisplayService(deps) {
  const {
    dbAll,
    dbGet,
    loadModelConfig,
    parseStoredJsonObject,
    procs,
    progress,
    readJsonObjectIfExists,
  } = deps;

  function fmtMs(ms) {
    const s = Math.floor(ms / 1000), m = Math.floor(s / 60);
    return m ? `${m}m ${s % 60}s` : `${s}s`;
  }

  function normalizeLabelToken(value) {
    return String(value || "").trim().toLowerCase().replace(/[\s_-]+/g, "_");
  }

  function capitalizedLabel(value) {
    const trimmed = String(value || "").trim();
    if (!trimmed) return "";
    return trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
  }

  function appendJobIdSuffix(name, jobId = null) {
    const trimmed = String(name || "").trim();
    const normalizedJobId = Number(jobId);
    if (!trimmed || !Number.isInteger(normalizedJobId) || normalizedJobId <= 0) return trimmed;
    const suffix = `_${normalizedJobId}`;
    return trimmed.endsWith(suffix) ? trimmed : `${trimmed}${suffix}`;
  }

  function friendlyModelTypeName(modelType) {
    const normalized = normalizeLabelToken(modelType);
    if (!normalized) return "";
    const known = {
      random_forest: "Random Forest",
      extra_trees: "Extra Trees",
      hist_gradient_boosting: "Hist Gradient Boosting",
      lightgbm: "LightGBM",
      xgboost: "XGBoost",
      chronos: "Chronos",
      chronos_2: "Chronos",
      chronos_bolt: "Chronos",
      moirai: "Moirai",
      timesfm: "TimesFM",
      lag_llama: "Lag-Llama",
      pipeline: "Pipeline",
      train: "Train",
      run: "Inference",
      inference: "Inference",
    };
    if (known[normalized]) return known[normalized];
    if (normalized.includes("chronos")) return "Chronos";
    if (normalized.includes("lightgbm")) return "LightGBM";
    if (normalized.includes("xgboost")) return "XGBoost";
    if (normalized.includes("random_forest")) return "Random Forest";
    if (normalized.includes("extra_trees")) return "Extra Trees";
    if (normalized.includes("hist_gradient_boosting")) return "Hist Gradient Boosting";
    if (normalized.includes("lag_llama")) return "Lag-Llama";
    if (normalized.includes("moirai")) return "Moirai";
    if (normalized.includes("timesfm")) return "TimesFM";
    if (normalized === "run" || normalized === "inference") return "Inference";
    if (normalized === "train") return "Train";
    if (normalized === "pipeline") return "Pipeline";
    return "";
  }

  function normalizeJobTypeLabel(type) {
    const normalized = normalizeLabelToken(type);
    if (!normalized) return "";
    if (normalized === "run" || normalized === "inference") return "Inference";
    if (normalized === "train") return "Train";
    if (normalized === "pipeline") return "Pipeline";
    return capitalizedLabel(normalized.replace(/_/g, " "));
  }

  function pipelineJobModeLabel(job = null) {
    const meta = parseStoredJsonObject(job?.extra_args);
    const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
    const mode = normalizeLabelToken(conf?.mode || meta?.mode || job?.mode || "");
    if (mode === "inference" || mode === "run") return "Inference";
    if (mode === "train" || mode === "job" || mode === "pipeline" || mode === "") return "Train";
    return capitalizedLabel(mode.replace(/_/g, " "));
  }

  function pipelineJobModelName(job = null) {
    const meta = parseStoredJsonObject(job?.extra_args);
    const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
    const candidate = String(
      conf?.model_name ||
      conf?.modelName ||
      meta?.model_name ||
      meta?.modelName ||
      job?.model_name ||
      ""
    ).trim();
    if (!candidate) return "";
    const normalized = normalizeLabelToken(candidate);
    if (normalized === "launcher_pipeline" || normalized === "m5_pipeline_train" || normalized === "m5_inference") return "";
    return candidate;
  }

  function pipelineJobFallbackModelLabel(job = null) {
    const meta = parseStoredJsonObject(job?.extra_args);
    const conf = meta?.conf && typeof meta.conf === "object" ? meta.conf : meta || {};
    return friendlyModelTypeName(conf?.model_type || meta?.model_type || job?.model_type || "");
  }

  function isPipelineAliasName(value) {
    const normalized = normalizeLabelToken(value);
    return ["pipeline", "launcher_pipeline", "m5_pipeline_train", "m5_inference", "airflow_dag"].includes(normalized);
  }

  function findRegisteredModelForJob(job = null) {
    if (!job) return null;
    const clauses = [];
    const params = [];
    if (job.id !== undefined && job.id !== null) {
      clauses.push("source_job_id = ?");
      params.push(job.id);
      clauses.push("job_id = ?");
      params.push(job.id);
    }
    if (!clauses.length) return null;
    return dbGet(
      `SELECT * FROM models WHERE ${clauses.join(" OR ")} ORDER BY created_at DESC, id DESC LIMIT 1`,
      params
    );
  }

  function readSavedModelDisplayName(modelPath) {
    if (!modelPath || !fs.existsSync(modelPath) || !fs.statSync(modelPath).isDirectory()) return "";
    const metadata = readJsonObjectIfExists(path.join(modelPath, "metadata.json"));
    if (metadata?.name) return String(metadata.name).trim();
    const config = readJsonObjectIfExists(path.join(modelPath, "config.json"));
    if (config?.name) return String(config.name).trim();
    return "";
  }

  function resolveJobDisplayModelName(job = null) {
    if (!job) return "";
    const savedModelName = readSavedModelDisplayName(job.model_path);
    if (savedModelName) return savedModelName;

    const registeredModel = findRegisteredModelForJob(job);
    if (registeredModel?.name) return String(registeredModel.name).trim();

    const pipelineModelName = normalizeLabelToken(job.type) === "pipeline" ? pipelineJobModelName(job) : "";
    if (pipelineModelName) return pipelineModelName;

    if (normalizeLabelToken(job.type) === "pipeline") {
      const pipelineTypeLabel = pipelineJobFallbackModelLabel(job);
      if (pipelineTypeLabel) return pipelineTypeLabel;
    }

    const cfg = job.model_path ? loadModelConfig(job.model_path) : null;
    const typeLabel = friendlyModelTypeName(cfg?.model_type || cfg?.name || job.model_type || "");
    if (typeLabel) return normalizeLabelToken(job.type) === "pipeline" ? typeLabel : appendJobIdSuffix(typeLabel, job.id);

    if (normalizeLabelToken(job.type) === "pipeline") {
      return normalizeJobTypeLabel(job.type);
    }

    if (cfg?.name) {
      const resolvedCfgName = String(cfg.name).trim();
      if (resolvedCfgName) return appendJobIdSuffix(resolvedCfgName, job.id);
    }

    return appendJobIdSuffix(String(job.model_name || "").trim(), job.id);
  }

  function resolveJobDisplayId(job = null) {
    return job?.id ?? null;
  }

  function resolveJobDisplayType(job = null) {
    if (!job) return "";
    const type = String(job.type || "").trim().toLowerCase();
    if (type === "pipeline") return pipelineJobModeLabel(job);
    return normalizeJobTypeLabel(type);
  }

  function accuracyRowWantsInference(row = {}) {
    const token = normalizeLabelToken(row.model_name || row.display_model_name || row.job_type || "");
    return token === "m5_inference" || token === "inference" || token === "run";
  }

  function accuracyRowWantsTrain(row = {}) {
    const token = normalizeLabelToken(row.model_name || row.display_model_name || row.job_type || "");
    return token === "m5_pipeline_train" || token === "train" || token === "pipeline";
  }

  function accuracyMatchesJob(row = {}, job = null) {
    if (!job) return false;
    const rowDataset = String(row.dataset_name || "").trim();
    const jobDataset = String(job.dataset || "").trim();
    if (rowDataset && jobDataset && rowDataset !== jobDataset) return false;

    const rowModelToken = normalizeLabelToken(row.model_name || row.display_model_name || "");
    const jobModelTokens = new Set([
      normalizeLabelToken(job.model_name || ""),
      normalizeLabelToken(resolveJobDisplayModelName(job) || ""),
      normalizeLabelToken(resolveJobDisplayType(job) || ""),
    ].filter(Boolean));
    const meta = parseStoredJsonObject(job.extra_args);
    if (meta?.dag_id) jobModelTokens.add(normalizeLabelToken(meta.dag_id));
    if (meta?.conf?.model_name) jobModelTokens.add(normalizeLabelToken(meta.conf.model_name));
    if (meta?.conf?.modelName) jobModelTokens.add(normalizeLabelToken(meta.conf.modelName));

    if (rowModelToken) {
      if (jobModelTokens.has(rowModelToken)) return true;
      if (rowModelToken === "m5_inference") return normalizeLabelToken(resolveJobDisplayType(job)) === "inference";
      if (rowModelToken === "m5_pipeline_train") return normalizeLabelToken(resolveJobDisplayType(job)) === "train";
    }

    return !rowModelToken && (!rowDataset || rowDataset === jobDataset);
  }

  function findFallbackAccuracyJobs(row = {}) {
    const datasetName = String(row.dataset_name || "").trim();
    if (!datasetName) return { job: null, trainJob: null };

    const recordedAt = Number.isFinite(Number(row.recorded_at)) ? Number(row.recorded_at) : Date.now();
    const candidates = dbAll(
      `SELECT * FROM jobs WHERE dataset = ? ORDER BY started_at DESC LIMIT 100`,
      [datasetName]
    ).filter(job => accuracyMatchesJob(row, job));

    const rank = (job) => {
      const pivot = Number(job.ended_at || job.started_at || 0);
      return Math.abs(pivot - recordedAt);
    };
    const sorted = candidates.sort((a, b) => rank(a) - rank(b));

    let job = null;
    let trainJob = null;

    if (accuracyRowWantsInference(row)) {
      job = sorted.find(candidate => normalizeLabelToken(resolveJobDisplayType(candidate)) === "inference") || null;
      trainJob = sorted.find(candidate => normalizeLabelToken(resolveJobDisplayType(candidate)) === "train") || null;
    } else if (accuracyRowWantsTrain(row)) {
      trainJob = sorted.find(candidate => normalizeLabelToken(resolveJobDisplayType(candidate)) === "train") || null;
      job = sorted.find(candidate => normalizeLabelToken(resolveJobDisplayType(candidate)) === "inference") || null;
    } else {
      job = sorted.find(candidate => normalizeLabelToken(resolveJobDisplayType(candidate)) === "inference") || sorted[0] || null;
      trainJob = sorted.find(candidate => normalizeLabelToken(resolveJobDisplayType(candidate)) === "train") || null;
    }

    return { job, trainJob };
  }

  function resolveAccuracyDisplayRow(row = {}) {
    const directJob = row.job_id ? dbGet(`SELECT * FROM jobs WHERE id = ?`, [row.job_id]) : null;
    const directTrainJob = row.train_job_id ? dbGet(`SELECT * FROM jobs WHERE id = ?`, [row.train_job_id]) : null;
    const fallback = (!directJob || !directTrainJob) ? findFallbackAccuracyJobs(row) : { job: null, trainJob: null };
    const job = directJob || fallback.job || null;
    const trainJob = directTrainJob || fallback.trainJob || null;
    const displayJob = job || trainJob || null;
    const jobModelName = resolveJobDisplayModelName(job);
    const trainJobModelName = resolveJobDisplayModelName(trainJob);
    const rowModelName = String(row.display_model_name || row.model_name || "").trim();
    const rowModelToken = normalizeLabelToken(rowModelName);
    const rowTypeLabel = rowModelToken === "m5_inference"
      ? "Inference"
      : rowModelToken === "m5_pipeline_train"
        ? "Train"
        : rowModelToken === "pipeline"
          ? "Train"
          : "";
    const displayModelName =
      jobModelName ||
      trainJobModelName ||
      (displayJob?.type === "pipeline" ? pipelineJobModelName(displayJob) : "") ||
      pipelineJobFallbackModelLabel(displayJob) ||
      (isPipelineAliasName(rowModelName) ? rowTypeLabel : rowModelName);
    return {
      ...row,
      display_model_name: displayModelName,
      job_type: displayJob?.type === "pipeline"
        ? pipelineJobModeLabel(displayJob)
        : normalizeJobTypeLabel(displayJob?.type || job?.type || trainJob?.type || row.job_type || rowTypeLabel || ""),
      resolved_job_id: job?.id ?? null,
      resolved_train_job_id: trainJob?.id ?? null,
      job_display_id: resolveJobDisplayId(displayJob) ?? row.job_id ?? row.train_job_id ?? null,
    };
  }

  function enrichJob(j) {
    const running = procs.has(j.id);
    j.status = running ? "running" : j.status;
    j.duration_ms = running ? Date.now() - j.started_at : j.duration_ms;
    j.display_model_name = resolveJobDisplayModelName(j);
    j.display_type = resolveJobDisplayType(j);
    return j;
  }

  function parseProgress(text, jobId) {
    const p = progress.get(jobId);
    if (!p) return;
    const sm = text.match(/Series\s+(\d+)\/(\d+)\s+done\s+([\d.]+)%/);
    if (sm) { p.percent = Math.min(100, parseFloat(sm[3])); p.detail = `Series ${sm[1]} / ${sm[2]}`; }
    const em = text.match(/Epoch\s+(\d+):\s+\S+\s+(\d+)\/(\d+)/);
    if (em) {
      const ep = parseInt(em[1]), step = parseInt(em[2]), tot = parseInt(em[3]);
      p.percent = Math.min(99, Math.round(((ep + step / tot) / p.totalEpochs) * 100));
      p.detail = `Epoch ${ep + 1} / ${p.totalEpochs}`;
    }
    const me = text.match(/Max epochs:\s+(\d+)/);
    if (me) p.totalEpochs = parseInt(me[1]);
  }

  return {
    fmtMs,
    normalizeLabelToken,
    capitalizedLabel,
    friendlyModelTypeName,
    normalizeJobTypeLabel,
    pipelineJobModeLabel,
    pipelineJobModelName,
    pipelineJobFallbackModelLabel,
    isPipelineAliasName,
    findRegisteredModelForJob,
    readSavedModelDisplayName,
    resolveJobDisplayModelName,
    resolveJobDisplayId,
    resolveJobDisplayType,
    accuracyRowWantsInference,
    accuracyRowWantsTrain,
    accuracyMatchesJob,
    findFallbackAccuracyJobs,
    resolveAccuracyDisplayRow,
    enrichJob,
    parseProgress,
  };
}

module.exports = { createJobDisplayService };
