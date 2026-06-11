const fs = require("fs");
const path = require("path");
const config = require("../config");

function writeFileAtomic(filePath, content) {
  const dir = path.dirname(filePath);
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  fs.writeFileSync(tmpPath, content, { encoding: "utf8" });
  try {
    const fd = fs.openSync(tmpPath, "r+");
    fs.fsyncSync(fd);
    fs.closeSync(fd);
  } catch (_) {}
  if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  fs.renameSync(tmpPath, filePath);
  const now = new Date();
  try { fs.utimesSync(filePath, now, now); } catch (_) {}
}

function safeUploadName(name) {
  return String(name || "")
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^[_-]+|[_-]+$/g, "")
    .slice(0, 120) || "upload";
}

function safeRelativePath(input) {
  const rel = String(input || "").replace(/\\/g, "/").replace(/^\/+/, "");
  if (!rel || rel.includes("..")) return null;
  return rel;
}

function safeDatasetDirName(dataset) {
  return safeUploadName(dataset).replace(/[._]+/g, "-").replace(/-+/g, "-").toLowerCase() || "dataset";
}

function safeModelFolderName(name) {
  return safeUploadName(name).replace(/[._]+/g, "-").replace(/-+/g, "-").toLowerCase() || "model";
}

function normalizeDatasetPathForJob(inputPath) {
  const raw = String(inputPath || "").trim();
  if (!raw) return "";

  const normalized = raw.replace(/\\/g, "/");
  const filename = path.basename(normalized);
  const dataDirCandidate = filename ? path.join(config.DATA_DIR, filename) : "";
  const dagsCandidate = filename ? path.join(config.DAGS_PATH, filename) : "";

  if (path.isAbsolute(normalized) && fs.existsSync(normalized)) return normalized;
  if (normalized.startsWith(`${config.DATA_DIR.replace(/\\/g, "/")}/`)) return normalized;
  if (normalized.startsWith("/opt/airflow/dags/")) return path.join(config.DATA_DIR, filename);
  if (normalized.startsWith("/app/dags/")) return normalized;
  if (normalized.startsWith("app/dags/")) return path.join(config.DATA_DIR, filename);
  if (normalized.startsWith("airflow-launcher/dags/")) return path.join(config.DATA_DIR, filename);

  if (dataDirCandidate && fs.existsSync(dataDirCandidate)) return dataDirCandidate;
  if (dagsCandidate && fs.existsSync(dagsCandidate)) return dagsCandidate;

  return normalized;
}

function normalizeResolvedPath(inputPath) {
  const raw = String(inputPath || "").trim();
  if (!raw) return "";
  try { return path.resolve(raw); } catch (_) { return raw; }
}

function normalizeModelName(name) {
  return String(name || "").trim().toLowerCase();
}

function isPathInsideRoot(rootPath, candidatePath) {
  const root = path.resolve(rootPath);
  const candidate = path.resolve(candidatePath);
  return candidate === root || candidate.startsWith(root + path.sep);
}

function assertWithinRoot(rootPath, candidatePath) {
  return isPathInsideRoot(rootPath, candidatePath);
}

function modelRootCandidates({ includeMissing = false } = {}) {
  const candidates = [];
  if (config.MODELS_ROOT) candidates.push(config.MODELS_ROOT);
  candidates.push(config.MODELS_ROOT_FALLBACK, config.MODELS_ROOT_DEFAULT);
  const unique = [...new Set(candidates.filter(Boolean))];
  return includeMissing ? unique : unique.filter((candidate) => fs.existsSync(candidate));
}

function pathWithinAnyModelRoot(candidatePath) {
  const resolved = normalizeResolvedPath(candidatePath);
  if (!resolved) return false;
  return modelRootCandidates({ includeMissing: true }).some((root) => assertWithinRoot(root, resolved));
}

function pathWithinAllowedRoots(candidatePath, roots = []) {
  const resolved = normalizeResolvedPath(candidatePath);
  if (!resolved) return false;
  return roots.filter(Boolean).some((root) => isPathInsideRoot(root, resolved));
}

function resolveWritableModelsRoot() {
  const candidates = modelRootCandidates({ includeMissing: true });
  for (const candidate of candidates) {
    try {
      fs.mkdirSync(candidate, { recursive: true });
      fs.accessSync(candidate, fs.constants.W_OK);
      return candidate;
    } catch (_) {}
  }
  throw new Error(`No writable models root. Tried: ${candidates.join(", ")}`);
}

function readJsonObjectIfExists(filePath) {
  const parsed = readJsonFileIfExists(filePath);
  return parsed || {};
}

function readJsonFileIfExists(filePath) {
  if (!filePath || !fs.existsSync(filePath)) return null;
  try {
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf8"));
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch (_) {
    return null;
  }
}

function parseStoredJsonObject(raw) {
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch (_) {
    return {};
  }
}

function copyDirectoryRecursive(src, dest) {
  fs.mkdirSync(dest, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const srcPath = path.join(src, entry.name);
    const destPath = path.join(dest, entry.name);
    if (entry.isDirectory()) copyDirectoryRecursive(srcPath, destPath);
    else fs.copyFileSync(srcPath, destPath);
  }
}

function collectFiles(dirOrFile) {
  if (!fs.existsSync(dirOrFile)) return [];
  const stat = fs.statSync(dirOrFile);
  if (stat.isFile()) return [dirOrFile];
  const results = [];
  for (const entry of fs.readdirSync(dirOrFile, { withFileTypes: true })) {
    const full = path.join(dirOrFile, entry.name);
    if (entry.isDirectory()) results.push(...collectFiles(full));
    else results.push(full);
  }
  return results;
}

function csvHeaderColumns(filePath) {
  const { spawnSync } = require("child_process");
  try {
    if (path.extname(filePath).toLowerCase() === ".parquet") {
      const result = spawnSync("python3", ["-c", [
        "import json, sys",
        "import pyarrow.parquet as pq",
        "print(json.dumps(pq.read_schema(sys.argv[1]).names))",
      ].join("; "), filePath], { encoding: "utf8", maxBuffer: 1024 * 1024 });
      if (result.status === 0 && result.stdout) return JSON.parse(result.stdout);
      return [];
    }
    const fd = fs.openSync(filePath, "r");
    const buffer = Buffer.alloc(8192);
    const bytes = fs.readSync(fd, buffer, 0, buffer.length, 0);
    fs.closeSync(fd);
    const firstLine = buffer.toString("utf8", 0, bytes).split(/\r?\n/, 1)[0] || "";
    return firstLine.split(",").map((col) => col.trim().replace(/^"|"$/g, "")).filter(Boolean);
  } catch (_) {
    return [];
  }
}

function hasArg(args, names) {
  return args.some((arg) => names.includes(arg) || names.some((name) => arg.startsWith(`${name}=`)));
}

function splitArgs(value) {
  return String(value || "").trim().split(/\s+/).filter(Boolean);
}

function stripArgWithValue(args, names) {
  const cleaned = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    const inlineName = names.find((name) => arg.startsWith(`${name}=`));
    if (names.includes(arg)) {
      i += 1;
      continue;
    }
    if (inlineName) continue;
    cleaned.push(arg);
  }
  return cleaned;
}

function argValue(args, names) {
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    for (const name of names) {
      if (arg === name) return args[i + 1] || "";
      if (arg.startsWith(`${name}=`)) return arg.slice(name.length + 1);
    }
  }
  return "";
}

module.exports = {
  argValue,
  assertWithinRoot,
  collectFiles,
  copyDirectoryRecursive,
  csvHeaderColumns,
  hasArg,
  isPathInsideRoot,
  modelRootCandidates,
  normalizeModelName,
  normalizeResolvedPath,
  normalizeDatasetPathForJob,
  parseStoredJsonObject,
  pathWithinAllowedRoots,
  pathWithinAnyModelRoot,
  readJsonFileIfExists,
  readJsonObjectIfExists,
  resolveWritableModelsRoot,
  safeDatasetDirName,
  safeModelFolderName,
  safeRelativePath,
  safeUploadName,
  splitArgs,
  stripArgWithValue,
  writeFileAtomic,
};
