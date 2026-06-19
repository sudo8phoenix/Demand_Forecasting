const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");

const artifacts = require("../../server/services/model-artifacts");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test("detects and loads repo model artifacts", () => {
  assert.equal(artifacts.detectModelConfig(path.resolve("models/rf02")), "model.json");
  const cfg = artifacts.loadModelConfig(path.resolve("models/rf02"));
  assert.equal(cfg.name, "rf02");
  assert.equal(artifacts.modelPrimaryPath(path.resolve("models/rf02"), cfg).endsWith("model.joblib"), true);
});

test("loads config and file-based feature metadata", () => {
  const dir = tempDir("launcher_model_artifacts_");
  fs.writeFileSync(path.join(dir, "features.csv"), "a,b\n");
  fs.writeFileSync(path.join(dir, "features.txt"), "feature\nx\ny\n");
  fs.writeFileSync(path.join(dir, "features.json"), JSON.stringify({ feature_names: ["c", "d"] }));
  assert.deepEqual(artifacts.loadFeatureFileNames(path.join(dir, "features.csv")), ["a", "b"]);
  assert.deepEqual(artifacts.loadFeatureFileNames(path.join(dir, "features.txt")), ["x", "y"]);
  assert.deepEqual(artifacts.loadFeatureFileNames(path.join(dir, "features.json")), ["c", "d"]);
});

test("validates m5 bundles and derived paths", () => {
  const bundle = path.resolve("datasets/m5_bundle");
  const result = artifacts.validateM5BundlePath(bundle);
  assert.equal(result.path, bundle);
  const finetuned = artifacts.finetunedBundlePathForDataset(path.resolve("models/rf02/model.joblib"), "m5 bundle");
  assert.match(finetuned, /experiments\/finetuned\/m5-bundle\/model\.joblib$/);
  assert.equal(artifacts.finetunedBundleLooksUsable(finetuned), false);
});

test("builds and rejects requirements for mismatched datasets", () => {
  const csv = tempDir("launcher_requirements_");
  const datasetPath = path.join(csv, "data.csv");
  fs.writeFileSync(datasetPath, "target,feature_one\n1,2\n");
  const req = artifacts.buildModelRequirements({
    modelPath: path.resolve("models/rf02"),
    datasetPath,
    extraArgs: "--feature-cols feature_one,target",
  });
  assert.equal(req.valid, true);
  assert.equal(req.preflight.ok, true);
  assert.deepEqual(req.requirements.features, ["feature_one", "target"]);
  assert.equal(req.requirements.artifact_type, "pkl");

  fs.mkdirSync(path.join(csv, "folder"));
  assert.throws(() => artifacts.assertGenericDatasetFile(path.join(csv, "folder"), "run"), /requires a dataset file/);
});

test("normalizes uploaded model artifacts and builds saved configs", () => {
  const dir = tempDir("launcher_upload_");
  const bundle = path.join(dir, "subdir", "artifact.joblib");
  fs.mkdirSync(path.dirname(bundle), { recursive: true });
  fs.writeFileSync(bundle, "stub");
  artifacts.normalizeUploadedModelArtifact(dir);
  assert.equal(fs.existsSync(path.join(dir, "model.joblib")), true);

  const job = { model_path: path.resolve("models/rf02"), id: 9 };
  const saved = artifacts.buildSavedModelConfig(job, "saved-model");
  assert.equal(saved.name, "saved-model");
  assert.equal(saved.model_param, "--model");
});

test("covers model artifact detection, validation and preflight branches", () => {
  const root = tempDir("launcher_model_artifacts_branches_");

  assert.equal(artifacts.detectModelConfig("airflow://launcher_pipeline"), "pipeline");

  const pklFile = path.join(root, "bundle.joblib");
  fs.writeFileSync(pklFile, "stub");
  assert.equal(artifacts.detectModelConfig(pklFile), "pkl");

  const pklFolder = path.join(root, "pkl_folder");
  fs.mkdirSync(pklFolder, { recursive: true });
  fs.writeFileSync(path.join(pklFolder, "model.pkl"), "stub");
  assert.equal(artifacts.detectModelConfig(pklFolder), "pkl_folder");

  const modelJsonDir = path.join(root, "model-json");
  fs.mkdirSync(modelJsonDir, { recursive: true });
  fs.writeFileSync(path.join(modelJsonDir, "model.json"), JSON.stringify({
    name: "json-model",
    model_type: "chronos_2",
  }, null, 2));
  const modelJsonCfg = artifacts.loadModelConfig(modelJsonDir);
  assert.equal(modelJsonCfg.model_type, "chronos_2");

  const configJsonDir = path.join(root, "config-json");
  fs.mkdirSync(configJsonDir, { recursive: true });
  fs.writeFileSync(path.join(configJsonDir, "config.json"), JSON.stringify({
    name: "config-model",
    model_type: "lag_llama",
  }, null, 2));
  const configJsonCfg = artifacts.loadModelConfig(configJsonDir);
  assert.equal(configJsonCfg.train_script, "lag_llama_train_wrapper.py");
  assert.equal(configJsonCfg.run_script, "lag_llama_run_wrapper.py");

  const chronosConfigDir = path.join(root, "chronos-config");
  fs.mkdirSync(chronosConfigDir, { recursive: true });
  fs.writeFileSync(path.join(chronosConfigDir, "config.json"), JSON.stringify({
    name: "chronos-model",
    model_type: "chronos_2",
  }, null, 2));
  const chronosConfigCfg = artifacts.loadModelConfig(chronosConfigDir);
  assert.equal(chronosConfigCfg.train_script, "chronos2_train_wrapper.py");
  assert.equal(chronosConfigCfg.run_script, "chronos2_run_wrapper.py");

  const modelPyDir = path.join(root, "model-py");
  fs.mkdirSync(modelPyDir, { recursive: true });
  fs.writeFileSync(path.join(modelPyDir, "model.py"), "print('x')\n");
  const modelPyCfg = artifacts.loadModelConfig(modelPyDir);
  assert.equal(modelPyCfg.model_type, "research");

  assert.equal(artifacts.validateModelArtifactDir(modelJsonDir).artifactDir, modelJsonDir);
  assert.throws(() => artifacts.validateModelArtifactDir(path.join(root, "missing")), /does not exist/);
  assert.throws(() => artifacts.validateModelArtifactDir(pklFile), /must be a directory/);
  const emptyDir = path.join(root, "empty");
  fs.mkdirSync(emptyDir, { recursive: true });
  assert.throws(() => artifacts.validateModelArtifactDir(emptyDir), /missing a recognized model file/);

  const genericDir = path.join(root, "generic");
  fs.mkdirSync(genericDir, { recursive: true });
  assert.throws(() => artifacts.assertGenericDatasetFile(genericDir, "run"), /requires a dataset file/);
  const m5Dir = path.join(root, "m5");
  fs.mkdirSync(m5Dir, { recursive: true });
  fs.writeFileSync(path.join(m5Dir, "calendar.csv"), "date\n");
  fs.writeFileSync(path.join(m5Dir, "sell_prices.csv"), "id,price\n");
  fs.writeFileSync(path.join(m5Dir, "sales_train_validation.csv"), "id,value\n");
  assert.throws(() => artifacts.assertGenericDatasetFile(m5Dir, "run"), /Raw M5 bundle folders cannot be used/);

  const csvWarn = path.join(root, "features_warn.csv");
  fs.writeFileSync(csvWarn, "feature_one,feature_two,target\n1,2,3\n");
  const csvFinetuned = path.join(root, "features_finetuned.csv");
  fs.writeFileSync(csvFinetuned, "feature_one,target\n1,2\n");
  const featureFile = path.join(root, "feature_columns.csv");
  fs.writeFileSync(featureFile, "feature_one\nfeature_two\n");
  const branchPkl = path.join(root, "branch-model.joblib");
  fs.writeFileSync(branchPkl, "stub");

  const m5GenericReq = artifacts.buildModelRequirements({
    modelPath: branchPkl,
    datasetPath: m5Dir,
  });
  assert.equal(m5GenericReq.preflight.ok, false);
  assert.match(m5GenericReq.preflight.errors.join(" "), /M5 Pipeline/);

  const noDataset = artifacts.buildModelRequirements({ modelPath: branchPkl });
  assert.equal(noDataset.preflight.ok, false);

  const explicitCols = artifacts.buildModelRequirements({
    modelPath: branchPkl,
    datasetPath: csvWarn,
    extraArgs: "--feature-cols feature_one,feature_two",
  });
  assert.deepEqual(explicitCols.requirements.features, ["feature_one", "feature_two"]);

  const explicitFile = artifacts.buildModelRequirements({
    modelPath: branchPkl,
    datasetPath: csvWarn,
    extraArgs: `--feature-file ${path.basename(featureFile)}`,
  });
  assert.deepEqual(explicitFile.requirements.features, ["feature_one", "feature_two"]);

  const warnMissing = artifacts.buildModelRequirements({
    modelPath: branchPkl,
    datasetPath: csvWarn,
    extraArgs: "--feature-cols feature_one,feature_two,feature_three",
  });
  assert.equal(warnMissing.preflight.warnings.length > 0, true);
  assert.equal(warnMissing.preflight.suggested_args.includes("--fill-missing-features"), true);

  const managedBranchCfg = artifacts.loadModelConfig(branchPkl);
  const managedBranchDir = path.dirname(managedBranchCfg._pklFile);
  const managedFinetuned = path.join(managedBranchDir, "experiments", "finetuned", "demo-dataset");
  fs.mkdirSync(managedFinetuned, { recursive: true });
  fs.writeFileSync(path.join(managedFinetuned, "model.joblib"), "fine");

  const fillMissing = artifacts.buildModelRequirements({
    modelPath: branchPkl,
    datasetPath: csvWarn,
    extraArgs: "--feature-cols feature_one,feature_two,feature_three --fill-missing-features",
  });
  assert.equal(fillMissing.preflight.warnings.length, 0);

  const finetunedMissing = artifacts.buildModelRequirements({
    modelPath: branchPkl,
    datasetPath: csvFinetuned,
    extraArgs: "--feature-cols feature_one,feature_two,feature_three --dataset demo-dataset",
  });
  assert.equal(finetunedMissing.preflight.ok, false);

  const pipelineReq = artifacts.buildModelRequirements({ modelPath: "airflow://launcher_pipeline" });
  assert.equal(pipelineReq.requirements.artifact_type, "pipeline");

  const folderModel = path.join(root, "folder-model");
  fs.mkdirSync(folderModel, { recursive: true });
  fs.writeFileSync(path.join(folderModel, "model.json"), JSON.stringify({ model_type: "lightgbm", train_script: "train.py", run_script: "run.py" }));
  fs.writeFileSync(path.join(folderModel, "train.py"), "print('train')\n");
  const folderReq = artifacts.buildModelRequirements({ modelPath: folderModel });
  assert.equal(folderReq.requirements.artifact_type, "folder");
  assert.equal(folderReq.requirements.missing_files.includes("run.py"), true);
});
