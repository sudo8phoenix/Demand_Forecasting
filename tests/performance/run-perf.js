const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");
const { chromium } = require("@playwright/test");

const ROOT = path.resolve(__dirname, "..", "..");
const PORT = process.env.PERF_PORT || process.env.LAUNCHER_PORT || "5557";
const BASE = `http://127.0.0.1:${PORT}`;
const manifest = require("./perf-manifest.json");

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForServer(url, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch (_) {}
    await delay(250);
  }
  throw new Error(`Timed out waiting for ${url}`);
}

async function startProcess(command, args, env) {
  const proc = spawn(command, args, { cwd: ROOT, env, stdio: ["ignore", "pipe", "pipe"] });
  proc.stdout.on("data", (chunk) => process.stdout.write(chunk));
  proc.stderr.on("data", (chunk) => process.stderr.write(chunk));
  return proc;
}

async function stopProcess(proc) {
  if (!proc || proc.exitCode != null || proc.signalCode != null) return;
  proc.kill("SIGTERM");
  await new Promise((resolve) => proc.once("exit", resolve));
}

async function run() {
  const env = {
    ...process.env,
    LAUNCHER_PORT: PORT,
    DB_PATH: path.join(ROOT, "tests", ".tmp", "perf.db"),
    MODELS_ROOT: path.join(ROOT, "tests", ".tmp", "perf-models"),
    DATASETS_ROOT: path.join(ROOT, "tests", ".tmp", "perf-datasets"),
    LOGS_DIR: path.join(ROOT, "tests", ".tmp", "perf-logs"),
    HOST_DAGS_PATH: path.join(ROOT, "tests", "mock-dags"),
    AIRFLOW_URL: "http://127.0.0.1:9099",
    AIRFLOW_USERNAME: "admin",
    AIRFLOW_PASSWORD: "admin",
    MINIO_ENDPOINT: "localhost",
    MINIO_PORT: "9002",
    MINIO_ACCESS_KEY: "minioadmin",
    MINIO_SECRET_KEY: "minioadmin",
  };
  const airflow = await startProcess(process.execPath, ["tests/mock-airflow.js"], env);
  const server = await startProcess(process.execPath, ["server.js"], env);
  try {
    await waitForServer(`${BASE}/api/models`);
    const browser = await chromium.launch({ headless: true });
    const page = await browser.newPage();
    const failures = [];
    const covered = new Set();
    const latencies = {};

    const time = async (id, fn) => {
      const started = performance.now();
      try {
        const result = await fn();
        covered.add(id);
        const elapsed = performance.now() - started;
        latencies[id] = [elapsed];
        return result;
      } catch (error) {
        failures.push({ id, error: error.message });
        throw error;
      }
    };

    await time("api.models.list", () => fetch(`${BASE}/api/models`).then((r) => r.json()));
    await time("api.datasets.list", () => fetch(`${BASE}/api/datasets`).then((r) => r.json()));
    await time("api.jobs.list", () => fetch(`${BASE}/api/jobs`).then((r) => r.json()));
    await time("api.accuracy.list", () => fetch(`${BASE}/api/accuracy/all`).then((r) => r.json()));
    await time("api.validate.model", () => fetch(`${BASE}/api/validate`).then((r) => r.json()));

    await time("ui.domcontentloaded", async () => {
      const errors = [];
      page.on("pageerror", (error) => errors.push(error.message));
      await page.goto(BASE);
      await page.waitForLoadState("domcontentloaded");
      if (errors.length) throw new Error(errors.join("; "));
    });

    await time("ui.navigation.views", async () => {
      for (const selector of ["#nav-models", "#nav-datasets", "#nav-list", "#nav-schedules", "#nav-pipeline"]) {
        await page.locator(selector).click();
      }
    });

    await time("ui.search.jobs", async () => {
      await page.locator("#nav-list").click();
      await page.locator("#search-input").fill("job");
      await page.waitForTimeout(100);
      await page.locator("#jobs-tbody").count();
    });

    await time("stability.repeated_requests", async () => {
      for (let i = 0; i < 5; i++) {
        await fetch(`${BASE}/api/jobs?limit=5`);
      }
    });

    await time("stability.no_console_errors", async () => {
      const errors = [];
      page.on("console", (msg) => {
        if (msg.type() === "error") errors.push(msg.text());
      });
      await page.goto(BASE);
      await page.waitForTimeout(250);
      if (errors.length) throw new Error(errors.join("; "));
    });

    await time("stability.repeated_navigation", async () => {
      for (let i = 0; i < 3; i++) {
        await page.locator("#nav-models").click();
        await page.locator("#nav-datasets").click();
      }
    });

    await time("stability.large_table_render", async () => {
      await fetch(`${BASE}/api/jobs?limit=200`);
    });

    const total = manifest.scenarios.length;
    const coveredCount = manifest.scenarios.filter((scenario) => covered.has(scenario.id)).length;
    const coverage = total ? coveredCount / total : 1;
    const report = {
      total,
      covered: coveredCount,
      coverage,
      failures,
      p95: Object.fromEntries(Object.entries(latencies).map(([id, samples]) => {
        const sorted = [...samples].sort((a, b) => a - b);
        return [id, sorted[Math.max(0, Math.ceil(sorted.length * 0.95) - 1)]];
      })),
    };

    fs.mkdirSync(path.join(ROOT, "tests", "performance"), { recursive: true });
    fs.writeFileSync(path.join(ROOT, "tests", "performance", "perf-report.json"), JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));

    if (coverage < 0.95) {
      throw new Error(`Performance scenario coverage ${coverage * 100}% is below 95%`);
    }
    if (failures.length) {
      throw new Error(`Performance failures: ${JSON.stringify(failures)}`);
    }

    await browser.close();
  } finally {
    await stopProcess(server);
    await stopProcess(airflow);
  }
}

run().catch((error) => {
  console.error(error);
  process.exit(1);
});
