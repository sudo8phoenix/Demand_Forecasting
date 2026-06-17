const fs = require("fs");
const path = require("path");

const TEST_ROOT = path.join(__dirname, "..", ".tmp");

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function safeName(value) {
  return String(value || "fixture").replace(/[^a-zA-Z0-9._-]+/g, "_");
}

function createTempDir(prefix = "fixture") {
  ensureDir(TEST_ROOT);
  return fs.mkdtempSync(path.join(TEST_ROOT, `${safeName(prefix)}_`));
}

function createCsvFixture(rows, name = "data.csv") {
  const dir = createTempDir("dataset");
  const file = path.join(dir, name);
  fs.writeFileSync(file, `${rows.join("\n")}\n`);
  return { dir, file };
}

function createModelFixture({ name = "fixture-model", modelType = "lightgbm", readme = "" } = {}) {
  const dir = createTempDir("model");
  fs.writeFileSync(
    path.join(dir, "model.json"),
    JSON.stringify({
      name,
      model_type: modelType,
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    }, null, 2),
  );
  fs.writeFileSync(path.join(dir, "train_wrapper.py"), "print('train fixture')\n");
  fs.writeFileSync(path.join(dir, "run_wrapper.py"), "print('run fixture')\n");
  if (readme) fs.writeFileSync(path.join(dir, "README.md"), readme);
  return dir;
}

function createPklBundleFixture(name = "bundle") {
  const dir = createTempDir("bundle");
  fs.writeFileSync(path.join(dir, `${name}.joblib`), "stub");
  fs.writeFileSync(path.join(dir, `${name}_features.csv`), "feature\none\ntwo\n");
  return dir;
}

module.exports = {
  createCsvFixture,
  createModelFixture,
  createPklBundleFixture,
  createTempDir,
};
