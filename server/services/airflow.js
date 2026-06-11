const fs = require("fs");
const path = require("path");
const { execFile } = require("child_process");
const config = require("../config");
const { writeFileAtomic } = require("../utils/fs-helpers");

function createAirflowService() {
  const DAGS_PATH = config.DAGS_PATH;
  const DAG_TEMPLATE = path.join(DAGS_PATH, "dag_template.py.txt");
  const DAG_CONFIG = path.join(DAGS_PATH, "dag_config.json");

  function readDagConfig() {
    try { return JSON.parse(fs.readFileSync(DAG_CONFIG, "utf8")); } catch (_) { return {}; }
  }

  function writeDagConfig(cfg) {
    fs.writeFileSync(DAG_CONFIG, JSON.stringify(cfg, null, 2));
  }

  function safeDagSegment(str) {
    return String(str || "").toLowerCase().replace(/[^a-z0-9]+/g, "").replace(/^_+|_+$/g, "").slice(0, 40);
  }

  const SAFE_DOCKER_NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;
  const SAFE_DAG_ID = /^[A-Za-z0-9_.-]+$/;

  function assertSafeDockerName(value, label) {
    const normalized = String(value || "").trim();
    if (!SAFE_DOCKER_NAME.test(normalized)) throw new Error(`Invalid ${label}`);
    return normalized;
  }

  function assertSafeDagId(value) {
    const normalized = String(value || "").trim();
    if (!SAFE_DAG_ID.test(normalized)) throw new Error("Invalid DAG id");
    return normalized;
  }

  function cronFieldMatches(value, field) {
    const f = String(field).trim();
    if (f === "*") return true;
    if (f.includes(",")) return f.split(",").some((part) => cronFieldMatches(value, part.trim()));
    if (f.includes("-")) {
      const [a, b] = f.split("-").map((n) => parseInt(n, 10));
      return value >= a && value <= b;
    }
    if (f.startsWith("*/")) {
      const step = parseInt(f.slice(2), 10);
      return step > 0 && value % step === 0;
    }
    return value === parseInt(f, 10);
  }

  function nextCronUtcDate(cronExpr) {
    const parts = String(cronExpr || "").trim().split(/\s+/);
    if (parts.length !== 5) throw new Error(`Invalid cron: "${cronExpr}"`);
    const [minF, hourF, domF, monF, dowF] = parts;
    const start = new Date();
    start.setUTCSeconds(0, 0);
    start.setUTCMinutes(start.getUTCMinutes() + 1);
    for (let i = 0; i < 366 * 24 * 60; i++) {
      const d = new Date(start.getTime() + i * 60000);
      if (
        cronFieldMatches(d.getUTCMinutes(), minF) &&
        cronFieldMatches(d.getUTCHours(), hourF) &&
        cronFieldMatches(d.getUTCDate(), domF) &&
        cronFieldMatches(d.getUTCMonth() + 1, monF) &&
        cronFieldMatches(d.getUTCDay(), dowF)
      ) return d;
    }
    throw new Error(`Could not find next run for cron: ${cronExpr}`);
  }

  function istToUtcCron(hour12, minute, ampm, days) {
    let istHour = parseInt(hour12, 10);
    if (ampm === "pm" && istHour !== 12) istHour += 12;
    if (ampm === "am" && istHour === 12) istHour = 0;
    let utcMinute = (parseInt(minute, 10) || 0) - 30;
    let utcHour = istHour - 5;
    if (utcMinute < 0) { utcMinute += 60; utcHour -= 1; }
    if (utcHour < 0) utcHour += 24;
    return `${utcMinute} ${utcHour} * * ${days}`;
  }

  function istWallTimeToUtcDate(year, month, day, istHour, istMinute) {
    const istAsUtcMs = Date.UTC(year, month - 1, day, istHour, istMinute, 0);
    return new Date(istAsUtcMs - (5 * 60 + 30) * 60 * 1000);
  }

  function istCalendarParts(d = new Date()) {
    const parts = new Intl.DateTimeFormat("en-CA", {
      timeZone: "Asia/Kolkata",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).formatToParts(d);
    const get = (t) => parseInt(parts.find((p) => p.type === t).value, 10);
    return { year: get("year"), month: get("month"), day: get("day") };
  }

  function dagStartDateUtc() {
    return new Date(Date.now() - 24 * 60 * 60 * 1000);
  }

  function cronMatchesInstant(d, cronExpr) {
    const [minF, hourF, domF, monF, dowF] = String(cronExpr || "").trim().split(/\s+/);
    return (
      cronFieldMatches(d.getUTCMinutes(), minF) &&
      cronFieldMatches(d.getUTCHours(), hourF) &&
      cronFieldMatches(d.getUTCDate(), domF) &&
      cronFieldMatches(d.getUTCMonth() + 1, monF) &&
      cronFieldMatches(d.getUTCDay(), dowF)
    );
  }

  function firstRunUtcFromIst(hour12, minute, ampm, days) {
    const cron = istToUtcCron(hour12, minute, ampm, days);
    let istHour = parseInt(hour12, 10);
    if (ampm === "pm" && istHour !== 12) istHour += 12;
    if (ampm === "am" && istHour === 12) istHour = 0;
    const istMin = parseInt(minute, 10) || 0;
    const now = new Date();
    const { year, month, day } = istCalendarParts(now);
    const todayRun = istWallTimeToUtcDate(year, month, day, istHour, istMin);
    if (todayRun.getTime() > Date.now() + 15_000 && cronMatchesInstant(todayRun, cron)) {
      return todayRun;
    }
    return nextCronUtcDate(cron);
  }

  function cronUtcToPendulum(d) {
    return `pendulum.datetime(${d.getUTCFullYear()}, ${d.getUTCMonth() + 1}, ${d.getUTCDate()}, ${d.getUTCHours()}, ${d.getUTCMinutes()}, tz="UTC")`;
  }

  function writeDagFile({ dagId, modelName, datasetName, datasetPath, cron, createdAt }) {
    if (!fs.existsSync(DAG_TEMPLATE)) {
      throw new Error(`dag_template.py.txt not found at: ${DAG_TEMPLATE}`);
    }
    let tmpl = fs.readFileSync(DAG_TEMPLATE, "utf8");
    const replacements = {
      "<<<DAG_ID>>>": dagId,
      "<<<MODEL_NAME>>>": modelName,
      "<<<DATASET_NAME>>>": datasetName,
      "<<<DATASET_PATH>>>": (datasetPath || "").replace(/\\/g, "/"),
      "<<<CRON>>>": cron,
      "<<<START_DATE>>>": cronUtcToPendulum(dagStartDateUtc()),
      "<<<CREATED_AT>>>": createdAt || new Date().toISOString(),
    };
    for (const [key, val] of Object.entries(replacements)) {
      tmpl = tmpl.split(key).join(val);
    }
    const filePath = path.join(DAGS_PATH, `dag_${dagId}.py`);
    writeFileAtomic(filePath, tmpl);
    console.log(`[dag] wrote DAG file: ${filePath}`);
    return filePath;
  }

  function execFilePromise(command, args = [], timeout = 120000) {
    return new Promise((resolve, reject) => {
      execFile(command, args, { timeout }, (err, stdout, stderr) => {
        if (err) reject(Object.assign(new Error(err.message), { stdout, stderr }));
        else resolve({ stdout, stderr });
      });
    });
  }

  function triggerAirflowDagRescan(dagId) {
    if (process.env.AIRFLOW_TRIGGER_RESCAN === "0") return Promise.resolve();
    const container = assertSafeDockerName(
      process.env.AIRFLOW_SCHEDULER_CONTAINER || "airflow-launcher-airflow-scheduler-1",
      "Airflow scheduler container"
    );
    return execFilePromise("docker", ["exec", container, "airflow", "dags", "reserialize"], 120000)
      .then(() => { console.log(`[airflow] reserialize completed${dagId ? ` (${dagId})` : ""}`); })
      .catch((e) => {
        const detail = (e.stderr || e.stdout || e.message || "").trim();
        console.warn(`[airflow] reserialize failed${dagId ? ` (${dagId})` : ""}: ${detail}`);
        return false;
      });
  }

  function dagFilePaths(dagId) {
    return [
      path.join(DAGS_PATH, `dag_${dagId}.py`),
      path.join(DAGS_PATH, `${dagId}.py`),
    ];
  }

  function deleteDagFiles(dagId) {
    const safeDagId = assertSafeDagId(dagId);
    let deleted = false;
    for (const fp of dagFilePaths(safeDagId)) {
      if (fs.existsSync(fp)) {
        fs.unlinkSync(fp);
        deleted = true;
        console.log(`[dag] deleted file: ${fp}`);
      }
    }
    return deleted;
  }

  function removeDagConfigEntry(dagId) {
    const cfg = readDagConfig();
    if (!cfg[dagId]) return false;
    delete cfg[dagId];
    writeDagConfig(cfg);
    return true;
  }

  function isSystemDagId(dagId) {
    return dagId === "launcher_pipeline"
      || dagId === "m5_pipeline_train"
      || dagId === "m5_inference";
  }

  async function airflowFetch(urlPath, options = {}) {
    const auth = Buffer.from(`${config.AIRFLOW_USERNAME}:${config.AIRFLOW_PASSWORD}`).toString("base64");
    const url = `${config.AIRFLOW_URL}/api/v1${urlPath}`;
    const res = await fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Basic ${auth}`,
        ...(options.headers || {}),
      },
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`Airflow ${options.method || "GET"} ${urlPath} → ${res.status}: ${text}`);
    }
    if (res.status === 204) return {};
    return res.json();
  }

  async function deleteDagFromAirflow(dagId) {
    const safeDagId = assertSafeDagId(dagId);
    try {
      await airflowFetch(`/dags/${encodeURIComponent(safeDagId)}`, { method: "DELETE" });
      console.log(`[airflow] REST deleted DAG: ${safeDagId}`);
      return true;
    } catch (e) {
      console.warn(`[airflow] REST DELETE ${safeDagId}: ${e.message}`);
    }
    if (process.env.AIRFLOW_TRIGGER_RESCAN === "0") return false;
    const container = assertSafeDockerName(
      process.env.AIRFLOW_SCHEDULER_CONTAINER || "airflow-launcher-airflow-scheduler-1",
      "Airflow scheduler container"
    );
    try {
      await execFilePromise("docker", ["exec", container, "airflow", "dags", "delete", safeDagId, "--yes"], 25_000);
      console.log(`[airflow] CLI deleted DAG: ${safeDagId}`);
      return true;
    } catch (e) {
      const detail = (e.stderr || e.stdout || e.message || "").trim();
      console.warn(`[airflow] CLI delete ${safeDagId}: ${detail}`);
      return false;
    }
  }

  async function triggerAirflowDag(dagId, conf = {}) {
    const dag = await airflowFetch(`/dags/${encodeURIComponent(dagId)}`);
    if (dag.is_paused) {
      await airflowFetch(`/dags/${encodeURIComponent(dagId)}`, { method: "PATCH", body: JSON.stringify({ is_paused: false }) });
    }
    return airflowFetch(`/dags/${encodeURIComponent(dagId)}/dagRuns`, {
      method: "POST",
      body: JSON.stringify({ conf }),
    });
  }

  return {
    airflowFetch,
    cronFieldMatches,
    cronMatchesInstant,
    cronUtcToPendulum,
    dagFilePaths,
    dagStartDateUtc,
    deleteDagFiles,
    deleteDagFromAirflow,
    execFilePromise,
    firstRunUtcFromIst,
    istCalendarParts,
    istToUtcCron,
    istWallTimeToUtcDate,
    isSystemDagId,
    nextCronUtcDate,
    readDagConfig,
    removeDagConfigEntry,
    safeDagSegment,
    assertSafeDagId,
    assertSafeDockerName,
    triggerAirflowDag,
    triggerAirflowDagRescan,
    writeDagConfig,
    writeDagFile,
  };
}

module.exports = { createAirflowService };
