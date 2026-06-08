const fs = require("fs");
const path = require("path");

function createModelRegistryService(deps) {
  const {
    dbAll,
    dbRun,
    detectModelConfig,
    fsExistsSync = fs.existsSync,
    loadModelConfig,
    modelRootCandidates,
    normalizeModelName,
    normalizeResolvedPath,
    pathWithinAnyModelRoot,
    safeUploadName,
  } = deps;

  function upsertDeletedModelMarker(name, modelPath) {
    const normalizedName = normalizeModelName(name);
    const normalizedPath = normalizeResolvedPath(modelPath);
    if (!normalizedName && !normalizedPath) return;
    dbRun(`DELETE FROM deleted_models WHERE name = ? OR path = ?`, [normalizedName, normalizedPath]);
    dbRun(`INSERT INTO deleted_models (name, path, created_at) VALUES (?, ?, ?)`, [
      normalizedName,
      normalizedPath,
      Date.now(),
    ]);
  }

  function clearDeletedModelMarker(name, modelPath) {
    const normalizedName = normalizeModelName(name);
    const normalizedPath = normalizeResolvedPath(modelPath);
    dbRun(`DELETE FROM deleted_models WHERE name = ? OR path = ?`, [normalizedName, normalizedPath]);
  }

  function deletedModelLookup() {
    const rows = dbAll(`SELECT name, path FROM deleted_models`);
    return {
      names: new Set(rows.map((row) => normalizeModelName(row.name)).filter(Boolean)),
      paths: new Set(rows.map((row) => normalizeResolvedPath(row.path)).filter(Boolean)),
    };
  }

  function isDeletedModelCandidate(candidate, deletedLookup = deletedModelLookup()) {
    return deletedLookup.names.has(normalizeModelName(candidate?.name))
      || deletedLookup.paths.has(normalizeResolvedPath(candidate?.path));
  }

  function deleteModelFilesIfManaged(modelPath) {
    const resolved = normalizeResolvedPath(modelPath);
    if (!resolved || !fsExistsSync(resolved) || !pathWithinAnyModelRoot(resolved)) return false;
    fs.rmSync(resolved, { recursive: true, force: true });
    return true;
  }

  function deleteManagedPklCopy(modelPath) {
    const resolved = normalizeResolvedPath(modelPath);
    if (!resolved) return false;
    const ext = path.extname(resolved).toLowerCase();
    if (![".pkl", ".joblib"].includes(ext)) return false;
    const managedDirName = safeUploadName(path.basename(resolved, ext));
    let deleted = false;
    for (const root of modelRootCandidates({ includeMissing: true })) {
      const candidateDir = path.join(root, managedDirName);
      const candidateFile = path.join(candidateDir, path.basename(resolved));
      if (!fsExistsSync(candidateDir) || !fs.statSync(candidateDir).isDirectory()) continue;
      if (!fsExistsSync(candidateFile)) continue;
      fs.rmSync(candidateDir, { recursive: true, force: true });
      deleted = true;
    }
    return deleted;
  }

  function candidateModelPathsForRow(row) {
    const candidates = [];
    const original = row.path || "";
    if (original) candidates.push(original);
    const baseNames = [
      safeUploadName(row.name),
      path.basename(original || ""),
      path.basename(original || "", path.extname(original || "")),
    ].filter(Boolean);
    for (const root of modelRootCandidates()) {
      for (const base of baseNames) {
        candidates.push(path.join(root, base));
        candidates.push(path.join(root, `${base}.pkl`));
        candidates.push(path.join(root, `${base}.joblib`));
      }
    }
    return [...new Set(candidates)];
  }

  function repairStaleModelRows() {
    const deleted = deletedModelLookup();
    for (const row of dbAll(`SELECT * FROM models`)) {
      if (isDeletedModelCandidate(row, deleted)) {
        dbRun(`DELETE FROM models WHERE id = ?`, [row.id]);
        continue;
      }
      if (row.path && fsExistsSync(row.path) && detectModelConfig(row.path)) continue;
      const replacement = candidateModelPathsForRow(row).find((candidate) => fsExistsSync(candidate) && detectModelConfig(candidate));
      if (replacement && replacement !== row.path) {
        console.log(`[models] repaired stale path for "${row.name}": ${replacement}`);
        dbRun(`UPDATE models SET path = ? WHERE id = ?`, [replacement, row.id]);
      }
      const cfg = row.path && fsExistsSync(row.path) ? loadModelConfig(row.path) : null;
      if (cfg?.name && cfg.name !== row.name) {
        dbRun(`UPDATE models SET name = ? WHERE id = ?`, [cfg.name, row.id]);
      }
    }
  }

  function discoverLocalModels() {
    repairStaleModelRows();
    const deleted = deletedModelLookup();
    const existing = dbAll(`SELECT * FROM models`);
    const existingNames = new Set(existing.map((row) => row.name));
    const candidates = [];
    for (const root of modelRootCandidates()) {
      try {
        for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
          const full = path.join(root, entry.name);
          if (entry.isFile() && [".pkl", ".joblib"].includes(path.extname(entry.name).toLowerCase())) {
            candidates.push({ name: path.basename(entry.name, path.extname(entry.name)), path: full });
          } else if (entry.isDirectory() && detectModelConfig(full)) {
            const cfg = loadModelConfig(full);
            candidates.push({ name: cfg?.name || entry.name, path: full });
          }
        }
      } catch (e) {
        console.warn(`[models] discovery skipped ${root}: ${e.message}`);
      }
    }

    for (const candidate of candidates) {
      if (isDeletedModelCandidate(candidate, deleted)) continue;
      if (existingNames.has(candidate.name)) continue;
      try {
        dbRun(`INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`, [
          candidate.name,
          candidate.path,
          Date.now(),
        ]);
        existingNames.add(candidate.name);
        console.log(`[models] discovered local model "${candidate.name}" -> ${candidate.path}`);
      } catch (_) {}
    }
  }

  return {
    candidateModelPathsForRow,
    clearDeletedModelMarker,
    deleteManagedPklCopy,
    deleteModelFilesIfManaged,
    deletedModelLookup,
    discoverLocalModels,
    isDeletedModelCandidate,
    repairStaleModelRows,
    upsertDeletedModelMarker,
  };
}

module.exports = { createModelRegistryService };
