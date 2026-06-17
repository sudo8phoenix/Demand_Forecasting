const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const path = require("path");
const os = require("os");

const helpers = require("../../server/utils/fs-helpers");

test("safe path helpers normalize names and keep traversal out", () => {
  assert.equal(helpers.safeUploadName("  model name!! "), "model_name");
  assert.equal(helpers.safeDatasetDirName("M5 Bundle"), "m5-bundle");
  assert.equal(helpers.safeModelFolderName("Model__Name"), "model-name");
  assert.equal(helpers.safeRelativePath("../secret"), null);
  assert.equal(helpers.safeRelativePath("\\nested\\file.csv"), "nested/file.csv");
});

test("argument helpers parse values and strip pairs", () => {
  const args = helpers.splitArgs("--dataset data.csv --fill-missing-features --model_path=abc");
  assert.equal(helpers.hasArg(args, ["--dataset"]), true);
  assert.equal(helpers.argValue(args, ["--dataset"]), "data.csv");
  assert.equal(helpers.argValue(args, ["--model_path"]), "abc");
  assert.deepEqual(helpers.stripArgWithValue(args, ["--dataset"]), ["--fill-missing-features", "--model_path=abc"]);
});

test("root helpers detect files and writable models roots", () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_fs_"));
  const nested = path.join(root, "nested");
  fs.mkdirSync(nested);
  fs.writeFileSync(path.join(nested, "a.txt"), "a");
  assert.equal(helpers.isPathInsideRoot(root, nested), true);
  assert.equal(helpers.pathWithinAllowedRoots(nested, [root]), true);
  assert.deepEqual(helpers.collectFiles(root).map((p) => path.basename(p)).sort(), ["a.txt"]);
});

test("atomic write creates and replaces files", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_write_"));
  const file = path.join(dir, "value.txt");
  helpers.writeFileAtomic(file, "first");
  helpers.writeFileAtomic(file, "second");
  assert.equal(fs.readFileSync(file, "utf8"), "second");
});

test("dataset path normalization respects absolute and repo-local files", () => {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_dataset_path_"));
  const absolute = path.join(temp, "data.csv");
  fs.writeFileSync(absolute, "x,y\n1,2\n");
  assert.equal(helpers.normalizeDatasetPathForJob(absolute), absolute);
  assert.equal(helpers.normalizeResolvedPath("  ./foo  "), path.resolve("./foo"));
  assert.equal(helpers.normalizeModelName("  RF02 "), "rf02");
});
