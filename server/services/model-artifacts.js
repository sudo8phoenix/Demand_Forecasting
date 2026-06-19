const fs = require("fs");
const path = require("path");
const config = require("../config");
const {
  argValue,
  csvHeaderColumns,
  hasArg,
  safeDatasetDirName,
  safeUploadName,
  splitArgs,
  collectFiles,
  resolveWritableModelsRoot,
} = require("../utils/fs-helpers");

const M5_REQUIRED_FILES = new Set(["calendar.csv", "sell_prices.csv", "sales_train_validation.csv"]);

function validateM5BundlePath(bundlePath) {
  if (!bundlePath) throw new Error("bundlePath required");
  const resolved = path.resolve(bundlePath);
  if (!fs.existsSync(resolved)) throw new Error(`M5 bundle path does not exist: ${resolved}`);
  if (!fs.statSync(resolved).isDirectory()) throw new Error(`M5 bundle path must be a directory: ${resolved}`);
  const files = fs.readdirSync(resolved, { withFileTypes: true }).filter((e) => e.isFile()).map((e) => e.name);
  const hasCalendar = files.some((f) => f.includes("calendar"));
  const hasSellPrices = files.some((f) => f.includes("sell_prices"));
  const hasSalesTrain = files.some((f) => f.includes("sales_train"));
  const missing = [];
  if (!hasCalendar) missing.push("calendar");
  if (!hasSellPrices) missing.push("sell_prices");
  if (!hasSalesTrain) missing.push("sales_train");
  if (missing.length) {
    throw new Error(`Invalid M5 V1 bundle; expected files containing: calendar, sell_prices, sales_train (missing: ${missing.join(", ")})`);
  }
  return { path: resolved, files };
}

function finetunedBundlePathForDataset(primaryModelPath, datasetName) {
  if (!primaryModelPath || !datasetName) return "";
  return path.join(path.dirname(primaryModelPath), "experiments", "finetuned", safeDatasetDirName(datasetName), "model.joblib");
}

function finetunedBundleLooksUsable(bundlePath) {
  return !!bundlePath && fs.existsSync(bundlePath) && fs.statSync(bundlePath).isFile();
}

function detectModelConfig(modelPath) {
  if (!modelPath) return null;
  if (String(modelPath).startsWith("airflow://")) return "pipeline";
  if (!fs.existsSync(modelPath)) return null;
  if (modelPath.endsWith(".pkl") || modelPath.endsWith(".joblib")) return "pkl";
  if (!fs.statSync(modelPath).isDirectory()) return null;
  if (fs.existsSync(path.join(modelPath, "model.json"))) return "model.json";
  if (fs.existsSync(path.join(modelPath, "config.json"))) return "config.json";
  const files = fs.readdirSync(modelPath);
  if (files.some((f) => f === "model.py" || f.startsWith("modeling_"))) return "model.py";
  if (files.some((f) => f.endsWith(".pkl") || f.endsWith(".joblib"))) return "pkl_folder";
  return null;
}

function ensureManagedPklModel(sourcePath, modelName) {
  const root = resolveWritableModelsRoot();
  const managedDir = path.join(root, safeUploadName(modelName || path.basename(sourcePath, path.extname(sourcePath))));
  fs.mkdirSync(managedDir, { recursive: true });

  const copyIfFile = (src) => {
    if (!src || !fs.existsSync(src) || !fs.statSync(src).isFile()) return null;
    const dest = path.join(managedDir, path.basename(src));
    if (path.resolve(src) !== path.resolve(dest)) fs.copyFileSync(src, dest);
    return dest;
  };

  const managedPkl = copyIfFile(sourcePath);
  const sourceDir = path.dirname(sourcePath);
  for (const name of [
    `${path.basename(sourcePath, path.extname(sourcePath))}_features.csv`,
    "features.csv",
    "feature_columns.csv",
  ]) {
    copyIfFile(path.join(sourceDir, name));
  }
  for (const file of fs.readdirSync(sourceDir).filter((f) => f.endsWith("features.csv"))) {
    copyIfFile(path.join(sourceDir, file));
  }

  return { managedDir, managedPkl: managedPkl || path.join(managedDir, path.basename(sourcePath)) };
}

function loadModelConfig(modelPath) {
  const kind = detectModelConfig(modelPath);
  if (!kind) return null;
  if (kind === "pipeline") {
    return {
      name: String(modelPath).replace("airflow://", ""),
      model_type: "pipeline",
      train_script: "N/A",
      run_script: "N/A",
    };
  }
  if (kind === "pkl") {
    const managed = ensureManagedPklModel(modelPath, path.basename(modelPath, path.extname(modelPath)));
    return {
      name: path.basename(modelPath, path.extname(modelPath)),
      model_type: "pkl",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
      _pklFile: managed.managedPkl,
      _folder: config.ROOT_DIR,
      _cwd: managed.managedDir,
    };
  }
  if (kind === "pkl_folder") {
    const pklFile = fs.readdirSync(modelPath).find((f) => f.endsWith(".pkl") || f.endsWith(".joblib"));
    const sourcePkl = path.join(modelPath, pklFile);
    const managed = ensureManagedPklModel(sourcePkl, path.basename(modelPath));
    return {
      name: path.basename(modelPath),
      model_type: "pkl",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
      _pklFile: managed.managedPkl,
      _folder: config.ROOT_DIR,
      _cwd: managed.managedDir,
    };
  }
  if (kind === "model.json") {
    const cfg = JSON.parse(fs.readFileSync(path.join(modelPath, "model.json"), "utf8"));
    cfg.model_type = cfg.model_type || "custom";
    const modelValue = String(cfg.model_value || cfg.bundle_file || cfg.model_bundle || "").trim();
    const inferredBundleNames = ["model.joblib", "model_bundle.joblib", "model.pkl", "model.pickle"];
    const candidateValue = modelValue || inferredBundleNames.find((name) => fs.existsSync(path.join(modelPath, name))) || "";
    if (candidateValue) {
      const resolvedValue = path.isAbsolute(candidateValue) ? candidateValue : path.join(modelPath, candidateValue);
      if (fs.existsSync(resolvedValue) && fs.statSync(resolvedValue).isFile()) {
        const bundleFileName = path.basename(resolvedValue);
        const bundleLivesInModelDir = path.resolve(path.dirname(resolvedValue)) === path.resolve(modelPath);
        cfg.model_type = "pkl";
        cfg.model_value = bundleLivesInModelDir ? bundleFileName : (modelValue || bundleFileName);
        cfg.bundle_file = cfg.model_value;
        cfg._runtimeModelValue = bundleLivesInModelDir ? cfg.model_value : resolvedValue;
        cfg._pklFile = resolvedValue;
        cfg._cwd = modelPath;
        if (
          cfg.train_script === "train_wrapper.py" &&
          cfg.run_script === "run_wrapper.py"
        ) {
          cfg.model_param = "--model";
        }
      }
    }
    if (
      !cfg.available_estimators &&
      cfg.train_script === "train_wrapper.py" &&
      cfg.run_script === "run_wrapper.py" &&
      cfg.model_param === "--model_path"
    ) {
      cfg.available_estimators = ["random_forest", "extra_trees", "hist_gradient_boosting", "lightgbm"];
    }
    if (cfg.model_value && !cfg._runtimeModelValue) cfg._runtimeModelValue = cfg.model_value;
    return cfg;
  }
  if (kind === "config.json") {
    const hfCfg = JSON.parse(fs.readFileSync(path.join(modelPath, "config.json"), "utf8"));
    const modelType = hfCfg.model_type || "unknown";
    const modelTypeKey = String(modelType).trim().toLowerCase().replace(/[\s-]+/g, "_");
    const wrapperMap = {
      chronos: { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      chronos_2: { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      chronos2: { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      chronos_bolt: { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      t5: { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      moirai: { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      timesfm: { train: "chronos2_train_wrapper.py", run: "chronos2_run_wrapper.py" },
      lag_llama: { train: "lag_llama_train_wrapper.py", run: "lag_llama_run_wrapper.py" },
    };
    const scripts = wrapperMap[modelTypeKey] || { train: "train_wrapper.py", run: "run_wrapper.py" };
    return {
      name: hfCfg.name || modelType,
      model_type: modelType,
      train_script: scripts.train,
      run_script: scripts.run,
      dataset_param: "--dataset",
      model_param: "--model_path",
      _folder: config.ROOT_DIR,
      _cwd: config.ROOT_DIR,
      _hf: hfCfg,
    };
  }
  if (kind === "model.py") {
    return {
      name: path.basename(modelPath),
      model_type: "research",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    };
  }
  return null;
}

function modelPrimaryPath(modelPath, cfg = null) {
  if (!modelPath) return "";
  const ext = path.extname(modelPath).toLowerCase();
  if (ext === ".pkl" || ext === ".joblib") return modelPath;
  if (cfg?._pklFile) return cfg._pklFile;
  if (cfg?.model_value && fs.existsSync(path.join(modelPath, cfg.model_value))) {
    return path.join(modelPath, cfg.model_value);
  }
  if (fs.existsSync(modelPath) && fs.statSync(modelPath).isDirectory()) {
    const preferred = ["model.joblib", "model_bundle.joblib", "model.pkl", "model.pickle"];
    for (const name of preferred) {
      const candidate = path.join(modelPath, name);
      if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
    }
    const files = fs.readdirSync(modelPath).filter((f) => [".pkl", ".joblib"].includes(path.extname(f).toLowerCase()));
    if (files.length) return path.join(modelPath, files[0]);
  }
  return modelPath;
}

function loadFeatureFileNames(filePath) {
  try {
    const ext = path.extname(filePath).toLowerCase();
    if (ext === ".json") {
      const data = JSON.parse(fs.readFileSync(filePath, "utf8"));
      if (Array.isArray(data)) return data.map(String).filter(Boolean);
      if (data && typeof data === "object") {
        for (const key of ["feature_cols", "features", "feature_names", "columns"]) {
          if (Array.isArray(data[key])) return data[key].map(String).filter(Boolean);
        }
      }
      return [];
    }
    const text = fs.readFileSync(filePath, "utf8").trim();
    if (!text) return [];
    let lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (lines.length === 1 && lines[0].includes(",")) {
      return lines[0].split(",").map((item) => item.trim()).filter(Boolean);
    }
    if (["feature", "features", "feature_name", "feature_names", "column", "columns"].includes(lines[0].toLowerCase())) {
      lines = lines.slice(1);
    }
    return lines.map((line) => line.split(",", 1)[0].trim()).filter(Boolean);
  } catch (_) {
    return [];
  }
}

function findSidecarFiles(modelPath) {
  if (!modelPath || !fs.existsSync(modelPath)) return [];
  const stat = fs.statSync(modelPath);
  const dir = stat.isDirectory() ? modelPath : path.dirname(modelPath);
  const stem = stat.isFile() ? path.basename(modelPath, path.extname(modelPath)) : "";
  const names = [
    "feature_columns.csv", "features.csv", "features.txt", "features.json", "schema.json",
    "model.json", "config.json", "tokenizer.json", "preprocessor.json", "preprocessing_report.json",
  ];
  if (stem) names.unshift(`${stem}_features.csv`, `${stem}_features.txt`, `${stem}_features.json`);
  const found = new Map();
  for (const name of names) {
    const fp = path.join(dir, name);
    if (fs.existsSync(fp) && fs.statSync(fp).isFile()) found.set(path.resolve(fp), fp);
  }
  try {
    for (const f of fs.readdirSync(dir)) {
      if (/features?\.(csv|txt|json)$/i.test(f) || /\.(schema|config)\.json$/i.test(f)) {
        const fp = path.join(dir, f);
        if (fs.statSync(fp).isFile()) found.set(path.resolve(fp), fp);
      }
    }
  } catch (_) {}
  return [...found.values()].sort();
}

function inspectPklRequirements(modelPath) {
  const localScript = path.join(path.dirname(modelPath), "_model_requirements.py");
  const rootScript = path.join(config.ROOT_DIR, "_model_requirements.py");
  const MODEL_REQUIREMENTS_SCRIPT = fs.existsSync(localScript) ? localScript : rootScript;
  if (!fs.existsSync(MODEL_REQUIREMENTS_SCRIPT)) {
    return { ok: false, artifact_type: "pkl", error: "_model_requirements.py missing" };
  }
  const { spawnSync } = require("child_process");
  const python = process.platform === "win32" ? "python" : "python3";
  const result = spawnSync(python, [MODEL_REQUIREMENTS_SCRIPT, "--model", modelPath], {
    cwd: config.ROOT_DIR,
    encoding: "utf8",
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
    maxBuffer: 1024 * 1024 * 20,
  });
  const raw = (result.stdout || "").trim();
  if (result.error) return { ok: false, artifact_type: "pkl", error: result.error.message };
  if (result.status !== 0 && !raw) {
    return { ok: false, artifact_type: "pkl", error: (result.stderr || `python exited ${result.status}`).trim() };
  }
  try {
    return JSON.parse(raw || "{}");
  } catch (e) {
    return { ok: false, artifact_type: "pkl", error: `Bad inspector output: ${e.message}`, raw: raw.slice(0, 500) };
  }
}

function folderModelRequirements(modelPath, cfg, kind) {
  const requiredFiles = [];
  const missingFiles = [];
  const scripts = [cfg?.train_script, cfg?.run_script].filter(Boolean);
  const configFile = kind === "model.json" ? "model.json" : kind === "config.json" ? "config.json" : null;
  if (configFile) requiredFiles.push(configFile);
  requiredFiles.push(...scripts);
  for (const file of requiredFiles) {
    if (!fs.existsSync(path.join(modelPath, file))) missingFiles.push(file);
  }
  const sidecars = findSidecarFiles(modelPath).map((fp) => ({
    path: fp,
    name: path.basename(fp),
    feature_count: /features?|schema/i.test(path.basename(fp)) ? loadFeatureFileNames(fp).length : 0,
  }));
  return {
    ok: true,
    artifact_type: "folder",
    model_type: cfg?.model_type || "custom",
    required_files: requiredFiles,
    missing_files: missingFiles,
    sidecar_files: sidecars,
  };
}

function buildModelRequirements({ modelPath, datasetPath = "", extraArgs = "", args = null }) {
  const cfg = loadModelConfig(modelPath);
  const kind = detectModelConfig(modelPath);
  if (!cfg || !kind) {
    return { valid: false, error: "No recognised model config found.", requirements: null };
  }

  args = Array.isArray(args) ? args : splitArgs(extraArgs);
  const primary = modelPrimaryPath(modelPath, cfg);
  const req = {
    valid: true,
    model_path: modelPath,
    primary_model_path: primary,
    config: cfg,
    requirements: null,
    dataset: null,
    preflight: { ok: true, errors: [], warnings: [], suggested_args: [] },
  };

  if (kind === "pipeline") {
    req.requirements = { artifact_type: "pipeline" };
    return req;
  }

  if (cfg.model_type === "pkl") {
    const pklReq = inspectPklRequirements(primary);
    const explicitFeatureCols = argValue(args, ["--feature-cols", "--feature_cols"]);
    const explicitFeatureFile = argValue(args, ["--feature-file", "--feature_file"]);
    if (explicitFeatureCols) {
      pklReq.features = explicitFeatureCols.split(",").map((v) => v.trim()).filter(Boolean);
      pklReq.feature_count = pklReq.features.length;
      pklReq.feature_source = "extraArgs.--feature-cols";
    } else if (explicitFeatureFile) {
      const featureFile = path.isAbsolute(explicitFeatureFile)
        ? explicitFeatureFile
        : path.join(path.dirname(primary), explicitFeatureFile);
      pklReq.features = loadFeatureFileNames(featureFile);
      pklReq.feature_count = pklReq.features.length;
      pklReq.feature_source = `extraArgs.--feature-file:${explicitFeatureFile}`;
    }
    req.requirements = pklReq;
    if (!pklReq.ok) {
      req.preflight.ok = false;
      req.preflight.errors.push(`Could not inspect model: ${pklReq.error}`);
    }
    let isM5Bundle = false;
    if (!datasetPath) {
      req.preflight.ok = false;
      req.preflight.errors.push("A CSV or Parquet dataset is required for .pkl/.joblib models.");
    } else {
      const datasetExt = path.extname(datasetPath).toLowerCase();
      if (fs.existsSync(datasetPath) && fs.statSync(datasetPath).isDirectory()) {
        try { validateM5BundlePath(datasetPath); isM5Bundle = true; } catch (_) {}
      }
      const cols = [".csv", ".parquet"].includes(datasetExt) ? csvHeaderColumns(datasetPath) : [];
      if (isM5Bundle) {
        req.preflight.ok = false;
        req.preflight.errors.push(
          "Raw M5 bundle folders must run through the M5 Pipeline, not generic .pkl/.joblib Train/Run."
        );
      } else if (![".csv", ".parquet"].includes(datasetExt)) {
        req.preflight.ok = false;
        req.preflight.errors.push("A CSV or Parquet dataset is required for .pkl/.joblib models.");
      }
      const missing = (pklReq.features || []).filter((col) => !cols.includes(col));
      req.dataset = {
        path: datasetPath,
        columns: cols,
        missing_feature_columns: missing,
        present_feature_count: (pklReq.features || []).length - missing.length,
      };
      if ((!pklReq.features || !pklReq.features.length) && pklReq.n_features_in && cols.length) {
        const inferred = cols.filter((col) => !["target", "sales", "date", "d", "id"].includes(col));
        if (inferred.length === Number(pklReq.n_features_in)) {
          pklReq.features = inferred;
          pklReq.feature_count = inferred.length;
          pklReq.feature_source = "dataset_columns_matching_n_features_in";
          req.dataset.missing_feature_columns = [];
          req.dataset.present_feature_count = inferred.length;
        }
      }
      const featureCount = (pklReq.features || []).length;
      const presentCount = req.dataset.present_feature_count;
      const coverage = featureCount ? presentCount / featureCount : 0;
      const datasetName = argValue(args, ["--dataset"]) || "";
      const finetunedBundle = finetunedBundlePathForDataset(primary, datasetName);
      const hasUsableFinetunedBundle = finetunedBundleLooksUsable(finetunedBundle);
      if (isM5Bundle) {
        // The error above is enough; skip feature checks against a folder.
      } else if (missing.length && coverage < 0.6 && !hasUsableFinetunedBundle) {
        req.preflight.ok = false;
        req.preflight.errors.push(
          `Dataset only provides ${presentCount}/${featureCount} required feature columns for this .pkl model. ` +
          `This model expects engineered features or a matching finetuned bundle, so auto-filling would produce misleading training or predictions.`
        );
      } else if (missing.length && coverage < 0.6 && hasUsableFinetunedBundle) {
        req.preflight.ok = false;
        req.preflight.errors.push(
          `Dataset only provides ${presentCount}/${featureCount} raw .pkl feature columns, but a usable finetuned bundle already exists for dataset '${datasetName}'. ` +
          `Use that finetuned bundle instead of retraining or scoring against mostly missing features.`
        );
      } else if (missing.length && !hasArg(args, ["--fill-missing-features", "--fill_missing_features"])) {
        req.preflight.warnings.push(`Dataset is missing ${missing.length} feature column(s): ${missing.join(", ")}. They will be auto-filled with defaults.`);
        req.preflight.suggested_args.push("--fill-missing-features");
      }
    }
    if (!isM5Bundle && pklReq.ok && (!pklReq.features || !pklReq.features.length)) {
      req.preflight.ok = false;
      req.preflight.errors.push("Could not infer required feature columns. Add a feature file, pass --feature-cols, or use a dataset whose non-target columns exactly match model.n_features_in_.");
      req.preflight.suggested_args.push("--feature-file /path/to/feature_columns.csv");
    }
  } else {
    req.requirements = folderModelRequirements(modelPath, cfg, kind);
    if (req.requirements.missing_files?.length) {
      req.preflight.ok = false;
      req.preflight.errors.push(`Model is missing required file(s): ${req.requirements.missing_files.join(", ")}`);
    }
  }

  return req;
}

function assertModelPreflight({ modelPath, datasetPath = "", extraArgs = "" }, argsArray = null) {
  const req = buildModelRequirements({ modelPath, datasetPath, extraArgs, args: argsArray });
  if (!req.valid) throw new Error(req.error || "Invalid model");
  if (!req.preflight.ok) {
    const msg = req.preflight.errors.join(" | ");
    const suggestion = req.preflight.suggested_args?.length ? ` Suggested args: ${req.preflight.suggested_args.join(" ")}` : "";
    throw new Error(`${msg}${suggestion}`);
  }
  for (const w of req.preflight.warnings || []) {
    console.warn(`[preflight] ${w}`);
  }
  if (argsArray && req.preflight.suggested_args?.length) {
    for (const arg of req.preflight.suggested_args) {
      if (!argsArray.includes(arg)) argsArray.push(arg);
    }
  }
  return req;
}

function assertGenericDatasetFile(datasetPath, action = "run") {
  if (!datasetPath) return;
  if (fs.existsSync(datasetPath) && fs.statSync(datasetPath).isDirectory()) {
    let isM5 = false;
    try { validateM5BundlePath(datasetPath); isM5 = true; } catch (_) {}
    if (isM5) {
      throw new Error(
        `Raw M5 bundle folders cannot be used with generic ${action}. ` +
        `Use the M5 Pipeline for '${path.basename(datasetPath)}', or select an engineered feature dataset like m5_features_sample for Train/Run.`
      );
    }
    throw new Error(`Generic ${action} requires a dataset file, not a directory: ${datasetPath}`);
  }
}

function validateModelArtifactDir(modelDir) {
  const resolved = path.resolve(String(modelDir || "").trim());
  if (!resolved || !fs.existsSync(resolved)) {
    throw new Error(`Selected model artifact folder does not exist: ${resolved}`);
  }
  if (!fs.statSync(resolved).isDirectory()) {
    throw new Error(`Selected model artifact folder must be a directory: ${resolved}`);
  }
  const candidates = [
    path.join(resolved, "model.joblib"),
    path.join(resolved, "model_bundle.joblib"),
    path.join(resolved, "model.json"),
    path.join(resolved, "config.json"),
  ];
  const modelPath = candidates.find((candidate) => fs.existsSync(candidate));
  if (!modelPath) {
    throw new Error(
      `Selected model artifact is missing a recognized model file: ${candidates.join(", ")}`
    );
  }
  return { artifactDir: resolved, modelPath };
}

function normalizeUploadedModelArtifact(modelDir) {
  const resolved = path.resolve(modelDir);
  const files = collectFiles(resolved).filter((filePath) => {
    const ext = path.extname(filePath).toLowerCase();
    return ext === ".joblib" || ext === ".pkl";
  });
  const rootModelJoblib = path.join(resolved, "model.joblib");
  if (fs.existsSync(rootModelJoblib)) return;
  if (files.length === 1) {
    const source = files[0];
    fs.mkdirSync(path.dirname(rootModelJoblib), { recursive: true });
    fs.copyFileSync(source, rootModelJoblib);
    if (path.resolve(source) !== path.resolve(rootModelJoblib)) {
      try { fs.unlinkSync(source); } catch (_) {}
    }
    return;
  }
  if (files.length > 1) {
    throw new Error("Multiple model binaries were uploaded but none is named model.joblib");
  }
}

function buildSavedModelConfig(job, modelName, bundleFileName = "model.joblib") {
  const parentConfig = loadModelConfig(job.model_path) || {};
  const inheritedTrainScript = parentConfig.train_script && parentConfig.train_script !== "N/A"
    ? parentConfig.train_script
    : "train_wrapper.py";
  const inheritedRunScript = parentConfig.run_script && parentConfig.run_script !== "N/A"
    ? parentConfig.run_script
    : "run_wrapper.py";
  return {
    name: modelName,
    model_type: "pkl",
    train_script: inheritedTrainScript,
    run_script: inheritedRunScript,
    dataset_param: parentConfig.dataset_param || "--dataset",
    model_param: "--model",
    model_value: bundleFileName,
    bundle_file: bundleFileName,
  };
}

module.exports = {
  assertGenericDatasetFile,
  assertModelPreflight,
  buildModelRequirements,
  buildSavedModelConfig,
  detectModelConfig,
  ensureManagedPklModel,
  findSidecarFiles,
  folderModelRequirements,
  inspectPklRequirements,
  loadFeatureFileNames,
  loadModelConfig,
  modelPrimaryPath,
  normalizeUploadedModelArtifact,
  validateModelArtifactDir,
  validateM5BundlePath,
  finetunedBundlePathForDataset,
  finetunedBundleLooksUsable,
  M5_REQUIRED_FILES,
};
