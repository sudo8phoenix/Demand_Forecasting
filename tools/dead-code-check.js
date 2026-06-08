const fs = require("fs");
const { spawnSync } = require("child_process");
const path = require("path");

const ROOT_DIR = path.resolve(__dirname, "..");
const allowedRootFiles = new Set([
  "server.js",
  "package.json",
  "playwright.config.ts",
  "README.md",
  ".gitignore",
  "_dataset_preview.py",
  "_model_requirements.py",
  "train_wrapper.py",
  "run_wrapper.py",
  "model_wrapper.py",
  "chronos2_train_wrapper.py",
  "chronos2_run_wrapper.py",
  "lag_llama_train_wrapper.py",
  "lag_llama_run_wrapper.py",
  "m5_etl.py",
  "shared_dataset_utils.py",
]);

function isGitIgnored(name) {
  const result = spawnSync("git", ["check-ignore", "--quiet", name], {
    cwd: ROOT_DIR,
    stdio: "ignore",
  });
  return result.status === 0;
}

const rootEntries = fs.readdirSync(ROOT_DIR, { withFileTypes: true });
const suspicious = rootEntries
  .filter((entry) => entry.isFile() && !allowedRootFiles.has(entry.name))
  .map((entry) => entry.name)
  .filter((name) => {
    if (isGitIgnored(name)) return false;
    return /\.(js|ts|py|mjs|cjs)$/i.test(name) || name === "jobs.db";
  });

if (suspicious.length) {
  console.log("[deadcode] root-level candidates:");
  for (const file of suspicious.sort()) console.log(`- ${file}`);
} else {
  console.log("[deadcode] no obvious root-level maintenance scripts found.");
}
