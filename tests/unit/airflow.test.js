const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");
const childProcess = require("child_process");

function tempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function loadAirflowService(options = {}) {
  const root = tempDir("launcher_airflow_service_");
  const dagsPath = path.join(root, "dags");
  fs.mkdirSync(dagsPath, { recursive: true });
  fs.writeFileSync(path.join(dagsPath, "dag_template.py.txt"), "dag=<<<DAG_ID>>>\nmodel=<<<MODEL_NAME>>>\n");
  fs.writeFileSync(path.join(dagsPath, "dag_config.json"), "{}");

  const previous = {
    HOST_DAGS_PATH: process.env.HOST_DAGS_PATH,
    AIRFLOW_URL: process.env.AIRFLOW_URL,
    AIRFLOW_USERNAME: process.env.AIRFLOW_USERNAME,
    AIRFLOW_PASSWORD: process.env.AIRFLOW_PASSWORD,
    AIRFLOW_TRIGGER_RESCAN: process.env.AIRFLOW_TRIGGER_RESCAN,
    AIRFLOW_SCHEDULER_CONTAINER: process.env.AIRFLOW_SCHEDULER_CONTAINER,
    fetch: global.fetch,
    execFile: childProcess.execFile,
  };

  process.env.HOST_DAGS_PATH = dagsPath;
  process.env.AIRFLOW_URL = "http://127.0.0.1:9199";
  process.env.AIRFLOW_USERNAME = "admin";
  process.env.AIRFLOW_PASSWORD = "admin";
  process.env.AIRFLOW_TRIGGER_RESCAN = options.triggerRescan ?? "0";
  process.env.AIRFLOW_SCHEDULER_CONTAINER = options.schedulerContainer ?? "airflow-launcher-airflow-scheduler-1";
  global.fetch = options.fetchImpl || global.fetch;
  childProcess.execFile = options.execFileImpl || childProcess.execFile;

  for (const mod of ["../../server/config", "../../server/services/airflow"]) {
    delete require.cache[require.resolve(mod)];
  }
  const { createAirflowService } = require("../../server/services/airflow");
  const service = createAirflowService();

  return {
    service,
    root,
    dagsPath,
    restore() {
      global.fetch = previous.fetch;
      childProcess.execFile = previous.execFile;
      for (const [key, value] of Object.entries(previous)) {
        if (key === "fetch" || key === "execFile") continue;
        if (value === undefined) delete process.env[key];
        else process.env[key] = value;
      }
      for (const mod of ["../../server/config", "../../server/services/airflow"]) {
        delete require.cache[require.resolve(mod)];
      }
    },
  };
}

test("airflow service helpers cover cron, validation and file management branches", () => {
  const { service, dagsPath, restore } = loadAirflowService();
  try {
    fs.writeFileSync(path.join(dagsPath, "dag_config.json"), "{");
    assert.deepEqual(service.readDagConfig(), {});
    fs.writeFileSync(path.join(dagsPath, "dag_config.json"), JSON.stringify({ demo: { schedule: "0 8 * * *" } }));
    assert.equal(service.readDagConfig().demo.schedule, "0 8 * * *");
    assert.equal(service.safeDagSegment("My DAG 123!"), "mydag123");
    assert.equal(service.cronFieldMatches(5, "*"), true);
    assert.equal(service.cronFieldMatches(5, "1,5,9"), true);
    assert.equal(service.cronFieldMatches(5, "3-7"), true);
    assert.equal(service.cronFieldMatches(6, "*/3"), true);
    assert.equal(service.cronFieldMatches(6, "8"), false);
    assert.throws(() => service.nextCronUtcDate("bad cron"), /Invalid cron/);
    assert.equal(service.istToUtcCron(12, 0, "am", "1"), "30 18 * * 1");
    assert.equal(service.istWallTimeToUtcDate(2024, 1, 1, 10, 30).toISOString(), "2024-01-01T05:00:00.000Z");
    assert.equal(service.cronUtcToPendulum(new Date("2024-01-01T00:00:00Z")), 'pendulum.datetime(2024, 1, 1, 0, 0, tz="UTC")');
    assert.equal(service.isSystemDagId("launcher_pipeline"), true);
    assert.equal(service.isSystemDagId("custom"), false);
    assert.throws(() => service.assertSafeDockerName("bad name", "container"), /Invalid container/);
    assert.throws(() => service.assertSafeDagId("../bad"), /Invalid DAG id/);

    const dagFile = service.writeDagFile({
      dagId: "demo",
      modelName: "model",
      datasetName: "dataset",
      datasetPath: "/tmp/data.csv",
      cron: "0 8 * * *",
      createdAt: "2024-01-01T00:00:00Z",
    });
    assert.equal(fs.existsSync(dagFile), true);
    assert.equal(service.deleteDagFiles("demo"), true);
    assert.equal(service.removeDagConfigEntry("demo"), true);
  } finally {
    restore();
  }
});

test("airflow service fetch, trigger and delete branches work", async () => {
  const calls = [];
  const { service, restore } = loadAirflowService({
    triggerRescan: "1",
    schedulerContainer: "airflow-launcher-airflow-scheduler-1",
    fetchImpl: async (url, options = {}) => {
      calls.push({ url: String(url), method: String(options.method || "GET").toUpperCase() });
      const parsed = new URL(String(url));
      if (String(options.method || "GET").toUpperCase() === "DELETE") {
        return { ok: false, status: 500, text: async () => "boom", json: async () => ({}) };
      }
      const body = (() => {
        if (parsed.pathname.endsWith("/dagRuns")) return { dag_run_id: "run-1", dag_id: "demo" };
        if (parsed.pathname.endsWith("/empty")) return {};
        if (parsed.pathname.includes("/fail")) return { error: "fail" };
        return { dag_id: "demo", is_paused: parsed.pathname.endsWith("/demo") && !parsed.pathname.endsWith("/dagRuns") };
      })();
      if (parsed.pathname.endsWith("/empty")) {
        return { ok: true, status: 204, text: async () => "", json: async () => ({}) };
      }
      if (parsed.pathname.includes("/fail")) {
        return { ok: false, status: 500, text: async () => "boom", json: async () => body };
      }
      return { ok: true, status: 200, text: async () => JSON.stringify(body), json: async () => body };
    },
    execFileImpl: (command, args, opts, cb) => {
      calls.push({ command, args, timeout: opts.timeout });
      cb(null, "ok", "");
    },
  });

  try {
    assert.deepEqual(await service.airflowFetch("/empty"), {});
    await assert.rejects(() => service.airflowFetch("/fail"), /Airflow GET \/fail/);

    const triggerResult = await service.triggerAirflowDag("demo", { hello: "world" });
    assert.equal(triggerResult.dag_run_id, "run-1");
    assert.equal(calls.some((call) => call.method === "PATCH"), true);
    assert.equal(calls.some((call) => call.method === "POST" && call.url.includes("/dagRuns")), true);

    assert.equal(await service.triggerAirflowDagRescan("demo"), undefined);
    process.env.AIRFLOW_TRIGGER_RESCAN = "0";
    assert.equal(await service.triggerAirflowDagRescan("demo"), undefined);
    process.env.AIRFLOW_TRIGGER_RESCAN = "1";

    assert.throws(() => service.deleteDagFiles("../bad"), /Invalid DAG id/);
    await assert.rejects(() => service.deleteDagFromAirflow("../bad"), /Invalid DAG id/);
    assert.equal(await service.deleteDagFromAirflow("demo"), true);
    assert.equal(calls.some((call) => call.command === "docker"), true);
  } finally {
    restore();
  }
});
