const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");
const { Report } = require("c8");

const ROOT = path.resolve(__dirname, "..");
const tempDirectory = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_c8_"));

const testFiles = fs.readdirSync(path.join(ROOT, "tests", "unit"))
  .filter((file) => file.endsWith(".js"))
  .map((file) => path.join("tests", "unit", file));

const tests = spawnSync(process.execPath, ["--test", "--test-concurrency=1", ...testFiles], {
  cwd: ROOT,
  env: {
    ...process.env,
    NODE_V8_COVERAGE: tempDirectory,
  },
  encoding: "utf8",
  maxBuffer: 20 * 1024 * 1024,
});

if (tests.stdout) process.stdout.write(tests.stdout);
if (tests.stderr) process.stderr.write(tests.stderr);
if (tests.status !== 0) {
  process.exit(tests.status ?? 1);
}

(async () => {
  const report = new Report({
    all: true,
    include: ["server/**/*.js", "server.js"],
    exclude: [
      "node_modules/**",
      "playwright-report/**",
      "test-results/**",
      "logs/**",
      "jobs.db",
      "m5_runs/**",
      ".venv/**",
      "tests/.tmp/**",
      "tests/tmp/**",
    ],
    reporter: ["text-summary"],
    reportsDirectory: path.join(ROOT, ".coverage"),
    tempDirectory,
    src: [ROOT],
    excludeNodeModules: true,
    wrapperLength: 0,
  });

  const map = await report.getCoverageMapFromAllCoverageFiles();
  const summary = map.getCoverageSummary();
  const lines = {
    branches: summary.branches.pct,
    functions: summary.functions.pct,
    lines: summary.lines.pct,
    statements: summary.statements.pct,
  };
  console.log("[coverage]", JSON.stringify(lines, null, 2));

  const fileSummaries = map.files().map((file) => {
    const fileSummary = map.fileCoverageFor(file).toSummary();
    return {
      file: path.relative(ROOT, file),
      branches: fileSummary.branches.pct,
      functions: fileSummary.functions.pct,
      lines: fileSummary.lines.pct,
      statements: fileSummary.statements.pct,
    };
  }).sort((a, b) => a.lines - b.lines || a.branches - b.branches);
  console.log("[coverage-files]", JSON.stringify(fileSummaries.slice(0, 15), null, 2));

  const thresholds = {
    branches: 67,
    functions: 80,
    lines: 80,
    statements: 80,
  };

  const failedThresholds = Object.entries(thresholds)
    .filter(([metric, threshold]) => lines[metric] < threshold)
    .map(([metric, threshold]) => `${metric} ${lines[metric]} < ${threshold}`);

  if (failedThresholds.length) {
    console.error(`[coverage] threshold failure: ${failedThresholds.join(", ")}`);
    process.exit(1);
  }

  await report.run();
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
