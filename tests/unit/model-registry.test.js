const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");

const { createModelRegistryService } = require("../../server/services/model-registry");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

test("tracks deleted models and prunes managed files", () => {
  const root = tempDir("launcher_models_root_");
  const managed = path.join(root, "fixture-model");
  fs.mkdirSync(managed);
  fs.writeFileSync(path.join(managed, "model.joblib"), "stub");

  const rows = [{ id: 1, name: "fixture-model", path: managed }];
  const updates = [];
  const service = createModelRegistryService({
    dbAll: (sql) => {
      if (sql.includes("FROM deleted_models")) return [{ name: "removed", path: managed }];
      return rows;
    },
    dbRun: (sql, params) => updates.push({ sql, params }),
    detectModelConfig: (modelPath) => fs.existsSync(path.join(modelPath, "model.joblib")),
    loadModelConfig: () => ({ name: "fixture-model" }),
    modelRootCandidates: () => [root],
    normalizeModelName: (value) => String(value || "").trim().toLowerCase(),
    normalizeResolvedPath: (value) => path.resolve(String(value || "")),
    pathWithinAnyModelRoot: (candidate) => String(candidate).startsWith(root),
    safeUploadName: (value) => String(value || "").replace(/[^a-zA-Z0-9._-]+/g, "_"),
  });

  const lookup = service.deletedModelLookup();
  assert.equal(service.isDeletedModelCandidate({ name: "removed", path: managed }, lookup), true);
  assert.equal(service.deleteModelFilesIfManaged(managed), true);
  assert.equal(fs.existsSync(managed), false);
  assert.equal(service.deleteManagedPklCopy(path.join(root, "orphan.joblib")), false);
  service.upsertDeletedModelMarker("removed", managed);
  assert.equal(updates.length > 0, true);
});

test("repairs stale rows and discovers local models", () => {
  const root = tempDir("launcher_registry_");
  const modelDir = path.join(root, "rf02");
  fs.mkdirSync(modelDir);
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({ name: "rf02" }));
  const rows = [{ id: 1, name: "stale-name", path: path.join(root, "missing"), created_at: 1 }];
  const inserted = [];
  const service = createModelRegistryService({
    dbAll: (sql) => {
      if (sql.includes("FROM deleted_models")) return [];
      return rows;
    },
    dbRun: (sql, params) => inserted.push({ sql, params }),
    detectModelConfig: (modelPath) => fs.existsSync(path.join(modelPath, "model.json")),
    loadModelConfig: () => ({ name: "rf02" }),
    modelRootCandidates: () => [root],
    normalizeModelName: (value) => String(value || "").trim().toLowerCase(),
    normalizeResolvedPath: (value) => path.resolve(String(value || "")),
    pathWithinAnyModelRoot: (candidate) => String(candidate).startsWith(root),
    safeUploadName: (value) => String(value || "").replace(/[^a-zA-Z0-9._-]+/g, "_"),
  });

  service.repairStaleModelRows();
  service.discoverLocalModels();
  assert.equal(inserted.some((row) => row.sql.includes("UPDATE models SET path = ?")), false);
  assert.equal(inserted.some((row) => row.sql.includes("INSERT INTO models")), true);
  const candidates = service.candidateModelPathsForRow({ name: "rf02", path: "" });
  assert.equal(candidates.some((candidate) => candidate.includes("rf02")), true);
});
