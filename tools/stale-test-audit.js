const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const TEST_DIR = path.join(ROOT, "tests");
const ALLOWED_SKIP_FILES = new Set([
  path.join(TEST_DIR, "minio.spec.ts"),
  path.join(TEST_DIR, "minio", "publishing-minio.spec.ts"),
  path.join(TEST_DIR, "minio", "artifact-storage.spec.ts"),
]);
const FORBIDDEN_PATTERNS = [
  { name: "missing chronos fixture", regex: /amazon-chronos-2/i },
  { name: "missing australian demand fixture", regex: /australian_demand\.csv/i },
  { name: "hard-coded windows path", regex: /C:\\\\[^\s'"]+/i },
  { name: "hard-coded user path", regex: /\/Users\/[^\s'"]+/i },
  { name: "root temp write", regex: /write(File|FileSync)\(\s*path\.join\(__dirname,\s*["']\.\.["']/m },
  { name: "root temp mkdir", regex: /mkdtempSync\(\s*path\.join\(__dirname,\s*["']\.\.["']/m },
];

function walk(dir) {
  const entries = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) entries.push(...walk(full));
    else entries.push(full);
  }
  return entries;
}

const issues = [];
for (const file of walk(TEST_DIR)) {
  if (!/\.(spec|test)\.(ts|js)$/.test(file)) continue;
  const text = fs.readFileSync(file, "utf8");
  if ((text.includes("test.skip(") || text.includes("test.describe.skip(")) && !ALLOWED_SKIP_FILES.has(file)) {
    issues.push(`${path.relative(ROOT, file)}: unexpected test.skip usage`);
  }
  for (const pattern of FORBIDDEN_PATTERNS) {
    if (pattern.regex.test(text)) {
      issues.push(`${path.relative(ROOT, file)}: ${pattern.name}`);
    }
  }
  const stringPathMatches = text.matchAll(/["'`]((?:models|datasets|airflow-launcher)\/[^"'`]+)["'`]/g);
  for (const match of stringPathMatches) {
    const candidate = path.join(ROOT, match[1]);
    if (!fs.existsSync(candidate)) {
      issues.push(`${path.relative(ROOT, file)}: missing referenced path ${match[1]}`);
    }
  }
}

if (issues.length) {
  console.error("[stale-test-audit] issues found:");
  for (const issue of issues) console.error(`- ${issue}`);
  process.exit(1);
}

console.log("[stale-test-audit] passed");
