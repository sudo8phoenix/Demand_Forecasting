const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("fs");
const os = require("os");
const path = require("path");

const { createJobDisplayService } = require("../../server/services/job-display");

function tempModel(name) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_display_"));
  fs.writeFileSync(path.join(dir, "metadata.json"), JSON.stringify({ name }));
  return dir;
}

function makeService() {
  const jobs = [
    { id: 1, type: "train", model_name: "rf02", dataset: "m5_bundle", extra_args: "{}", started_at: 1000, ended_at: 2000, status: "done", model_path: tempModel("saved-train") },
    { id: 2, type: "run", model_name: "rf02", dataset: "m5_bundle", extra_args: "{}", started_at: 2000, ended_at: 3000, status: "done", model_path: tempModel("saved-run") },
    { id: 3, type: "pipeline", model_name: "launcher_pipeline", dataset: "m5_bundle", extra_args: JSON.stringify({ conf: { model_type: "lightgbm", mode: "train", model_name: "pipeline-name" } }), started_at: 4000, ended_at: 5000, status: "done", model_path: "airflow://launcher_pipeline" },
  ];
  const models = [{ id: 9, name: "registered-name", path: "/tmp/model-path", source_job_id: 2 }];
  return createJobDisplayService({
    dbAll: (sql, params) => {
      if (sql.includes("FROM jobs WHERE dataset = ?")) return jobs.filter((job) => job.dataset === params[0]);
      return jobs;
    },
    dbGet: (sql, params) => {
      if (sql.includes("FROM models WHERE source_job_id")) return models[0];
      if (sql.includes("FROM models WHERE job_id")) return null;
      if (sql.includes("FROM models WHERE name = ?")) return { path: "/tmp/model-path", name: "registered-name" };
      if (sql.includes("FROM jobs WHERE id = ?")) return jobs.find((job) => job.id === params[0]) || null;
      return null;
    },
    loadModelConfig: (modelPath) => (modelPath && modelPath.includes("model-path") ? { name: "config-name", model_type: "lightgbm" } : null),
    parseStoredJsonObject: (raw) => {
      try { return JSON.parse(raw); } catch (_) { return {}; }
    },
    procs: new Map([[99, {}]]),
    progress: new Map(),
    readJsonObjectIfExists: () => ({}),
  });
}

test("formats model names, types and progress", () => {
  const svc = makeService();
  assert.equal(svc.friendlyModelTypeName("chronos_2"), "Chronos");
  assert.equal(svc.normalizeJobTypeLabel("run"), "Inference");
  assert.equal(svc.pipelineJobModeLabel({ extra_args: JSON.stringify({ conf: { mode: "inference" } }) }), "Inference");
  assert.equal(svc.pipelineJobFallbackModelLabel({ extra_args: JSON.stringify({ conf: { model_type: "xgboost" } }) }), "XGBoost");

  const enriched = svc.resolveAccuracyDisplayRow({ model_name: "pipeline", dataset_name: "m5_bundle" });
  assert.equal(typeof enriched.display_model_name, "string");
  assert.equal(enriched.job_type, "Train");
  assert.equal(svc.resolveJobDisplayType({ type: "pipeline", extra_args: "{}" }), "Train");

  const job = svc.enrichJob({ id: 99, started_at: Date.now() - 1000, status: "done", model_path: tempModel("model"), model_name: "lightgbm" });
  assert.equal(job.status, "running");
  assert.match(job.display_model_name, /registered-name|lightgbm/i);

  const progress = new Map();
  progress.set(7, { percent: 0, detail: "", totalEpochs: 10 });
  const svc2 = createJobDisplayService({
    dbAll: () => [],
    dbGet: () => null,
    loadModelConfig: () => null,
    parseStoredJsonObject: () => ({}),
    procs: new Map(),
    progress,
    readJsonObjectIfExists: () => ({}),
  });
  svc2.parseProgress("Series 2/4 done 45.5%", 7);
  assert.equal(progress.get(7).percent, 45.5);
  assert.match(progress.get(7).detail, /Series 2 \/ 4/);
});

test("matches accuracy rows to jobs and finds fallbacks", () => {
  const svc = makeService();
  assert.equal(svc.accuracyMatchesJob({ model_name: "rf02", dataset_name: "m5_bundle" }, { model_name: "rf02", dataset: "m5_bundle", type: "run", extra_args: "{}" }), true);
  const fallback = svc.findFallbackAccuracyJobs({ dataset_name: "m5_bundle", recorded_at: 4500 });
  assert.equal(fallback.job?.id, 2);
  assert.equal(fallback.trainJob?.id, 3);
});
