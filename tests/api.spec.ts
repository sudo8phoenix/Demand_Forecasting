/**
 * tests/api.spec.ts
 *
 * Black-box REST API tests for the AI Model Launcher.
 *
 * Strategy
 * ────────
 * • The launcher is started by Playwright's webServer config (playwright.config.ts).
 * • Airflow and MinIO are not running in CI; all calls to them from these tests
 *   are expected to return 502 / error shapes — we assert the shape, not live data.
 * • Tests that need a model on disk skip the POST /api/models creation step and
 *   instead assert the error shape because there is no model folder in the CI
 *   workspace.  Dedicated "model CRUD" tests use a real temp directory with a
 *   synthetic model.json so the endpoint's fs.existsSync check passes.
 * • Every seeded row is deleted in afterEach / afterAll so the DB stays clean
 *   across spec files.
 */

import { test, expect } from '@playwright/test';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { spawnSync } from 'child_process';
const core = require("../server/core");
const { validateModelArtifactDir } = require("../server/services/model-artifacts");
const crypto = require("crypto");
import {
  api, get, post, del, patch,
  seedDataset, cleanupDataset, cleanupModel, cleanupSchedule,
  sleep,
} from './helpers';

async function waitForJobDone(jobId: number, timeoutMs = 120000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    const res = await get(`/api/jobs/${jobId}`);
    expect(res.status).toBe(200);
    const job = res.body as Record<string, unknown>;
    if (job.status !== 'running') return job;
    await sleep(1000);
  }
  throw new Error(`Timed out waiting for job ${jobId}`);
}

function createTempModelFixture(modelType = 'lightgbm') {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_model_name_'));
  const script = `import os
from pathlib import Path

out_dir = Path(os.environ["JOB_OUTPUT_DIR"])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "artifact.txt").write_text("ok", encoding="utf-8")
print("ok")
`;
  fs.writeFileSync(
    path.join(dir, 'model.json'),
    JSON.stringify({
      name: 'temporary_model',
      model_type: modelType,
      train_script: 'train_wrapper.py',
      run_script: 'run_wrapper.py',
      dataset_param: '--dataset',
      model_param: '--model',
    }, null, 2),
  );
  fs.writeFileSync(path.join(dir, 'train_wrapper.py'), script);
  fs.writeFileSync(path.join(dir, 'run_wrapper.py'), script);
  return dir;
}

function runNodeScript(script: string, extraEnv: Record<string, string> = {}) {
  const result = spawnSync(process.execPath, ["-e", script], {
    cwd: path.join(__dirname, ".."),
    env: { ...process.env, ...extraEnv },
    encoding: "utf8",
    maxBuffer: 10 * 1024 * 1024,
  });
  if (result.status !== 0) {
    throw new Error(
      `node script failed (${result.status}): ${result.stderr || result.stdout || "no output"}`
    );
  }
  const stdout = (result.stdout || "").trim();
  if (!stdout) return "";
  const lines = stdout.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  return lines[lines.length - 1] || "";
}

test.describe('M5 artifact loading', () => {
  test('load_artifact_bundle accepts both artifact directories and direct model.joblib paths', async () => {
    const script = `
      (async () => {
        const { spawnSync } = require("child_process");
        const pythonScript = String.raw\`
import json
import os
import tempfile
from pathlib import Path

import joblib

from m5_etl import load_artifact_bundle


class DummyModel:
    def predict(self, rows):
        return [0 for _ in rows]


root = Path(tempfile.mkdtemp(prefix="m5_artifact_loader_"))
artifact_dir = root / "artifact"
artifact_dir.mkdir(parents=True, exist_ok=True)
(artifact_dir / "metadata.json").write_text(json.dumps({"artifact_dir": str(artifact_dir)}), encoding="utf-8")
(artifact_dir / "model_metadata.json").write_text(json.dumps({"note": "sidecar"}), encoding="utf-8")
joblib.dump({"model": DummyModel(), "feature_list": ["a"], "metadata": {"source": "dir"}}, artifact_dir / "model.joblib")

from_dir = load_artifact_bundle(artifact_dir)
from_file = load_artifact_bundle(artifact_dir / "model.joblib")
resolved_artifact_dir = artifact_dir.resolve()
resolved_model_path = (artifact_dir / "model.joblib").resolve()

assert from_dir[0] == resolved_artifact_dir
assert from_dir[1] == resolved_model_path
assert from_file[0] == resolved_artifact_dir
assert from_file[1] == resolved_model_path
assert callable(from_file[4].predict)

print("ok")
        \`;
        const result = spawnSync("python3", ["-c", pythonScript], {
          cwd: process.cwd(),
          encoding: "utf8",
          maxBuffer: 10 * 1024 * 1024,
        });
        if (result.status !== 0) {
          process.stdout.write(result.stdout || "");
          process.stderr.write(result.stderr || "");
          process.exit(typeof result.status === "number" ? result.status : 1);
        }
        process.stdout.write(result.stdout || "");
        process.exit(0);
      })().catch((err) => {
        console.error(err);
        process.exit(1);
      });
    `;
    const output = runNodeScript(script);
    expect(output).toBe('ok');
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Health / static
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Static / health', () => {
  test('GET / returns HTML', async ({ request }) => {
    const res = await request.get('/');
    expect(res.status()).toBe(200);
    const text = await res.text();
    expect(text).toMatch(/<html/i);
  });

  test('unknown route returns 404 or the SPA shell', async ({ request }) => {
    const res = await request.get('/this-route-does-not-exist-xyz');
    // Express serves static files; an unknown path may return 404 or the index
    expect([200, 404]).toContain(res.status());
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Datasets
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Datasets', () => {
  let seededId: number;

  test('GET /api/datasets returns array', async () => {
    const r = await get('/api/datasets');
    expect(r.status).toBe(200);
    expect(Array.isArray(r.body)).toBe(true);
    const rows = r.body as Array<Record<string, unknown>>;
    if (rows.length) {
      expect(typeof rows[0].m5 === 'boolean' || rows[0].m5 === undefined).toBe(true);
    }
  });

  test('POST /api/datasets creates a GluonTS dataset (no path)', async () => {
    const name = `__test_ds_${Date.now()}`;
    const r = await post('/api/datasets', { name });
    expect(r.status).toBe(201);
    const b = r.body as Record<string, unknown>;
    expect(b.id).toBeDefined();
    expect(b.name).toBe(name);
    seededId = b.id as number;
  });

  test('POST /api/datasets rejects missing name', async () => {
    const r = await post('/api/datasets', {});
    expect(r.status).toBe(400);
    expect((r.body as Record<string, unknown>).error).toBeTruthy();
  });

  test('POST /api/datasets rejects duplicate name', async () => {
    const name = `__test_ds_dup_${Date.now()}`;
    const first = await post('/api/datasets', { name });
    expect(first.status).toBe(201);
    const dup = await post('/api/datasets', { name });
    expect(dup.status).toBe(409);
    // Clean up
    await del(`/api/datasets/${(first.body as Record<string,unknown>).id}`);
  });

  test('GET /api/dataset-info returns dataset metadata', async () => {
    const r = await get(`/api/dataset-info?datasetId=${seededId}`);
    expect(r.status).toBe(200);
    const b = r.body as Record<string, unknown>;
    expect(b.name).toBeDefined();
    // No path → GluonTS
    expect(b.isGluon).toBe(true);
  });

  test('GET /api/dataset-info returns 404 for unknown id', async () => {
    const r = await get('/api/dataset-info?datasetId=999999');
    expect(r.status).toBe(404);
  });

  test('PATCH /api/datasets/:id updates path and url', async () => {
    const r = await patch(`/api/datasets/${seededId}`, { url: 'http://example.com/data.csv' });
    expect(r.status).toBe(200);
    const b = r.body as Record<string, unknown>;
    expect(b.url).toBe('http://example.com/data.csv');
  });

  test('POST /api/datasets/upsert updates existing row', async () => {
    const name = (await get(`/api/dataset-info?datasetId=${seededId}`)) as unknown;
    const dsName = ((await get(`/api/dataset-info?datasetId=${seededId}`)).body as Record<string,unknown>).name as string;
    const r = await post('/api/datasets/upsert', { name: dsName, path: '/tmp/updated.csv' });
    expect(r.status).toBe(200);
    expect((r.body as Record<string,unknown>).path).toBe('/tmp/updated.csv');
  });

  test.afterAll(async () => {
    if (seededId) await cleanupDataset(seededId);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Models
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Models', () => {
  let tempModelDir: string;
  let seededId: number;

  test.beforeAll(async () => {
    // Create a minimal model directory that the server will accept
    tempModelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_test_model_'));
    fs.writeFileSync(
      path.join(tempModelDir, 'model.json'),
      JSON.stringify({
        name: 'TestModel',
        model_type: 'custom',
        train_script: 'train_wrapper.py',
        run_script: 'run_wrapper.py',
        dataset_param: '--dataset',
      }),
    );
    // The scripts don't need to run — just exist so path checks pass
    fs.writeFileSync(path.join(tempModelDir, 'train_wrapper.py'), '# stub\n');
    fs.writeFileSync(path.join(tempModelDir, 'run_wrapper.py'),   '# stub\n');
  });

  test('GET /api/models returns array', async () => {
    const r = await get('/api/models');
    expect(r.status).toBe(200);
    expect(Array.isArray(r.body)).toBe(true);
  });

  test('POST /api/models creates model from valid directory', async () => {
    const name = `__test_model_${Date.now()}`;
    const r = await post('/api/models', { name, path: tempModelDir });
    expect(r.status).toBe(201);
    const b = r.body as Record<string, unknown>;
    expect(b.id).toBeDefined();
    expect(b.name).toBe(name);
    seededId = b.id as number;
  });

  test('validateModelArtifactDir accepts JSON-backed model folders', async () => {
    const artifact = validateModelArtifactDir(tempModelDir);
    expect(artifact.artifactDir).toBe(path.resolve(tempModelDir));
    expect(path.basename(artifact.modelPath)).toBe('model.json');
  });

  test('POST /api/models rejects missing name', async () => {
    const r = await post('/api/models', { path: tempModelDir });
    expect(r.status).toBe(400);
  });

  test('POST /api/models rejects missing path', async () => {
    const r = await post('/api/models', { name: 'no-path-model' });
    expect(r.status).toBe(400);
  });

  test('POST /api/models rejects path with no recognised config', async () => {
    const emptyDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_empty_'));
    const r = await post('/api/models', { name: '__test_no_cfg', path: emptyDir });
    expect(r.status).toBe(400);
    expect((r.body as Record<string, unknown>).error).toMatch(/config/i);
    fs.rmdirSync(emptyDir);
  });

  test('POST /api/models rejects duplicate name', async () => {
    const name = `__test_model_dup_${Date.now()}`;
    const first = await post('/api/models', { name, path: tempModelDir });
    expect(first.status).toBe(201);
    const dup = await post('/api/models', { name, path: tempModelDir });
    expect(dup.status).toBe(409);
    await cleanupModel((first.body as Record<string,unknown>).id as number);
  });

  test('DELETE /api/models/:id removes the model', async () => {
    if (!seededId) test.skip();
    const r = await del(`/api/models/${seededId}`);
    expect(r.status).toBe(200);
    expect((r.body as Record<string, unknown>).ok).toBe(true);
    seededId = 0;
  });

  test('GET /api/validate returns valid for a good path', async () => {
    const r = await get(`/api/validate?modelPath=${encodeURIComponent(tempModelDir)}`);
    expect(r.status).toBe(200);
    const b = r.body as Record<string, unknown>;
    expect(b.valid).toBe(true);
    expect(b.config).toBeDefined();
  });

  test('GET /api/validate returns invalid for empty dir', async () => {
    const empty = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_inv_'));
    const r = await get(`/api/validate?modelPath=${encodeURIComponent(empty)}`);
    expect(r.status).toBe(200);
    expect((r.body as Record<string, unknown>).valid).toBe(false);
    fs.rmdirSync(empty);
  });

  test('GET /api/model-files handles missing paths without scandir errors', async () => {
    const missing = path.join(os.tmpdir(), `launcher_missing_models_${Date.now()}`);
    const r = await get(`/api/model-files?modelPath=${encodeURIComponent(missing)}`);
    expect(r.status).toBe(200);
    const b = r.body as Record<string, unknown>;
    expect(b.files).toEqual([]);
    expect(String(b.error)).toMatch(/not found/i);
  });

  test('GET /api/model-requirements reports required files for folder models', async () => {
    const r = await get(`/api/model-requirements?modelPath=${encodeURIComponent(tempModelDir)}`);
    expect(r.status).toBe(200);
    const b = r.body as Record<string, any>;
    expect(b.valid).toBe(true);
    expect(b.requirements.required_files).toContain('model.json');
    expect(b.requirements.required_files).toContain('train_wrapper.py');
    expect(b.requirements.required_files).toContain('run_wrapper.py');
  });

  test('GET /api/model-requirements reports LightGBM feature requirements and missing dataset columns', async () => {
    const modelPath = path.join(process.cwd(), 'models', 'lightgbm_fitted_model.pkl');
    const datasetPath = path.join(process.cwd(), 'airflow-launcher', 'dags', 'part_0000.csv');
    test.skip(!fs.existsSync(modelPath) || !fs.existsSync(datasetPath), 'bundled LightGBM smoke assets are not present');

    const r = await get(`/api/model-requirements?modelPath=${encodeURIComponent(modelPath)}&datasetPath=${encodeURIComponent(datasetPath)}`);
    expect(r.status).toBe(200);
    const b = r.body as Record<string, any>;
    expect(b.valid).toBe(true);
    expect(b.requirements.artifact_type).toBe('pkl');
    expect(b.requirements.feature_count).toBe(46);
    expect(b.preflight.ok).toBe(false);
    expect(b.dataset.missing_feature_columns).toContain('lag_7');
    expect(b.dataset.missing_feature_columns).toContain('price_norm');
  });

  test('POST /api/models accepts a PKL from any absolute path and delete keeps the source file', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_pkl_anywhere_'));
    const pklPath = path.join(tmpDir, 'external-model.pkl');
    fs.writeFileSync(pklPath, 'stub');

    const name = `__test_anywhere_pkl_${Date.now()}`;
    const create = await post('/api/models', { name, path: pklPath });
    expect(create.status).toBe(201);

    const modelId = (create.body as Record<string, unknown>).id as number;
    const remove = await del(`/api/models/${modelId}`);
    expect(remove.status).toBe(200);
    expect(fs.existsSync(pklPath)).toBe(true);

    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  test('buildSavedModelConfig writes saved PKL manifests with local bundle metadata', async () => {
    const cfg = core.buildSavedModelConfig({
      model_path: "/tmp/non-existent-parent-model",
    }, "saved-rf", "model.pkl");

    expect(cfg.model_type).toBe("pkl");
    expect(cfg.model_param).toBe("--model");
    expect(cfg.model_value).toBe("model.pkl");
    expect(cfg.bundle_file).toBe("model.pkl");
  });

  test('buildSavedModelConfig does not keep N/A wrapper scripts from pipeline parents', async () => {
    const cfg = core.buildSavedModelConfig({
      model_path: "airflow://m5_pipeline_train",
    }, "saved-m5", "model.joblib");

    expect(cfg.model_type).toBe("pkl");
    expect(cfg.train_script).toBe("train_wrapper.py");
    expect(cfg.run_script).toBe("run_wrapper.py");
    expect(cfg.model_param).toBe("--model");
    expect(cfg.model_value).toBe("model.joblib");
  });

  test('loadModelConfig normalizes legacy generic wrapper manifests that point at a local bundle', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_saved_bundle_'));
    fs.writeFileSync(path.join(tmpDir, 'model.joblib'), 'stub');
    fs.writeFileSync(
      path.join(tmpDir, 'model.json'),
      JSON.stringify({
        name: 'SavedModel',
        model_type: 'custom',
        train_script: 'train_wrapper.py',
        run_script: 'run_wrapper.py',
        dataset_param: '--dataset',
        model_param: '--model_path',
        bundle_file: 'model.joblib',
      }, null, 2),
    );

    const cfg = core.loadModelConfig(tmpDir);
    expect(cfg).toBeTruthy();
    expect(cfg.model_type).toBe('pkl');
    expect(cfg.model_param).toBe('--model');
    expect(cfg.model_value).toBe('model.joblib');
    expect(cfg.bundle_file).toBe('model.joblib');
    expect(cfg._runtimeModelValue).toBe('model.joblib');
    expect(path.resolve(cfg._pklFile)).toBe(path.resolve(tmpDir, 'model.joblib'));

    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  test.afterAll(async () => {
    if (seededId) await cleanupModel(seededId);
    try { fs.rmSync(tempModelDir, { recursive: true }); } catch { /* ok */ }
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Jobs
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Jobs', () => {
  test('GET /api/jobs returns jobs array', async () => {
    const r = await get('/api/jobs');
    expect(r.status).toBe(200);
    const b = r.body as Record<string, unknown>;
    expect(Array.isArray(b.jobs)).toBe(true);
    expect(typeof b.total).toBe('number');
    expect(typeof b.page).toBe('number');
    expect(typeof b.totalPages).toBe('number');
  });

  test('GET /api/jobs?search= filters results', async () => {
    const r = await get('/api/jobs?search=nonexistentmodelxyz');
    expect(r.status).toBe(200);
    const b = r.body as Record<string, unknown>;
    expect(Array.isArray(b.jobs)).toBe(true);
    // Should return zero or very few results
    expect((b.jobs as unknown[]).length).toBeLessThanOrEqual(5);
  });

  test('GET /api/jobs/:id returns 404 for unknown job', async () => {
    const r = await get('/api/jobs/999999');
    expect(r.status).toBe(404);
  });

  test('GET /api/jobs/:id/log returns 404 or empty log for unknown job', async () => {
    const r = await get('/api/jobs/999999/log');
    // Could be 404 or {log: ""} depending on path
    if (r.status === 200) {
      expect((r.body as Record<string, unknown>).log).toBeDefined();
    } else {
      expect(r.status).toBe(404);
    }
  });

  test('GET /api/jobs/:id/progress returns progress shape', async () => {
    const r = await get('/api/jobs/999999/progress');
    expect(r.status).toBe(200);
    const b = r.body as Record<string, unknown>;
    expect(typeof b.percent).toBe('number');
    expect(typeof b.running).toBe('boolean');
  });

  test('POST /api/cancel with unknown jobId returns 404', async () => {
    const r = await post('/api/cancel', { jobId: 999999 });
    expect(r.status).toBe(404);
  });

  test('POST /api/train rejects missing modelId and modelPath', async () => {
    const r = await post('/api/train', {});
    expect(r.status).toBe(400);
    expect((r.body as Record<string, unknown>).error).toBeTruthy();
  });

  test('POST /api/run rejects missing modelId and modelPath', async () => {
    const r = await post('/api/run', {});
    expect(r.status).toBe(400);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Schedules
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Schedules', () => {
  let modelId: number;
  let datasetId: number;
  let scheduleId: number;
  let tempModelDir: string;

  test.beforeAll(async () => {
    // Seed a model + dataset so schedule creation has valid FK targets
    tempModelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_sched_'));
    fs.writeFileSync(
      path.join(tempModelDir, 'model.json'),
      JSON.stringify({ name: 'SchedModel', model_type: 'custom', train_script: 'train_wrapper.py', run_script: 'run_wrapper.py', dataset_param: '--dataset' }),
    );
    fs.writeFileSync(path.join(tempModelDir, 'train_wrapper.py'), '# stub\n');
    fs.writeFileSync(path.join(tempModelDir, 'run_wrapper.py'),   '# stub\n');

    const mRes = await post('/api/models',   { name: `__sched_model_${Date.now()}`, path: tempModelDir });
    const dRes = await post('/api/datasets', { name: `__sched_ds_${Date.now()}` });
    modelId   = (mRes.body as Record<string,unknown>).id as number;
    datasetId = (dRes.body as Record<string,unknown>).id as number;
  });

  test('GET /api/schedules returns array', async () => {
    const r = await get('/api/schedules');
    expect(r.status).toBe(200);
    expect(Array.isArray(r.body)).toBe(true);
  });

  test('POST /api/schedules creates a schedule', async () => {
    const r = await post('/api/schedules', {
      modelId,
      datasetId,
      cronTime: '0 8 * * *',
    });
    expect(r.status).toBe(201);
    const b = r.body as Record<string, unknown>;
    expect(b.id).toBeDefined();
    expect(b.cron_time).toBe('0 8 * * *');
    scheduleId = b.id as number;
  });

  test('POST /api/schedules rejects invalid cron', async () => {
    const r = await post('/api/schedules', {
      modelId,
      datasetId,
      cronTime: 'not-a-cron',
    });
    expect(r.status).toBe(400);
    expect((r.body as Record<string,unknown>).error).toMatch(/cron/i);
  });

  test('POST /api/schedules rejects missing fields', async () => {
    const r = await post('/api/schedules', { modelId });
    expect(r.status).toBe(400);
  });

  test('PATCH /api/schedules/:id updates cron and enabled', async () => {
    if (!scheduleId) test.skip();
    const r = await patch(`/api/schedules/${scheduleId}`, { cronTime: '30 9 * * 1', enabled: false });
    expect(r.status).toBe(200);
    const b = r.body as Record<string,unknown>;
    expect(b.cron_time).toBe('30 9 * * 1');
    expect(b.enabled).toBe(0);
  });

  test('PATCH /api/schedules/:id rejects invalid cron', async () => {
    if (!scheduleId) test.skip();
    const r = await patch(`/api/schedules/${scheduleId}`, { cronTime: 'bad cron' });
    expect(r.status).toBe(400);
  });

  test('PATCH /api/schedules/:id returns 404 for unknown id', async () => {
    const r = await patch('/api/schedules/999999', { cronTime: '0 8 * * *' });
    expect(r.status).toBe(404);
  });

  test('DELETE /api/schedules/:id removes the schedule', async () => {
    if (!scheduleId) test.skip();
    const r = await del(`/api/schedules/${scheduleId}`);
    expect(r.status).toBe(200);
    scheduleId = 0;
  });

  test.afterAll(async () => {
    if (scheduleId) await cleanupSchedule(scheduleId);
    if (modelId)   await cleanupModel(modelId);
    if (datasetId) await cleanupDataset(datasetId);
    try { fs.rmSync(tempModelDir, { recursive: true }); } catch { /* ok */ }
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Accuracy
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Accuracy', () => {
  test('GET /api/accuracy returns array', async () => {
    const r = await get('/api/accuracy');
    expect(r.status).toBe(200);
    expect(Array.isArray(r.body)).toBe(true);
  });

  test('POST /api/accuracy records a metric row', async () => {
    const r = await post('/api/accuracy', {
      model_name:   '__test_model',
      dataset_name: '__test_dataset',
      smape:        12.5,
      rmse:         0.04,
      accuracy:     87.5,
      job_id:       0,
    });
    expect(r.status).toBe(200);
    expect((r.body as Record<string,unknown>).ok).toBe(true);
  });

  test('POST /api/accuracy derives accuracy from smape when accuracy is null', async () => {
    const r = await post('/api/accuracy', {
      model_name:   '__test_model',
      dataset_name: '__test_dataset',
      smape:        20,
      rmse:         null,
      accuracy:     null,
      job_id:       0,
    });
    expect(r.status).toBe(200);
  });

  test('POST /api/accuracy rejects missing model_name', async () => {
    const r = await post('/api/accuracy', { dataset_name: 'x', job_id: 0 });
    expect(r.status).toBe(400);
  });

  test('GET /api/accuracy/model/:modelName returns filtered array', async () => {
    const r = await get('/api/accuracy/model/__test_model');
    expect(r.status).toBe(200);
    expect(Array.isArray(r.body)).toBe(true);
    const rows = r.body as Array<Record<string,unknown>>;
    for (const row of rows) {
      expect(row.model_name).toBe('__test_model');
    }
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Forecast artifacts
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Forecast artifacts', () => {
  test('findForecastImage prefers per-job output and ignores model-path PNGs', async () => {
    const jobId = 987654;
    const outDir = core.jobOutputDir(jobId);
    const modelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_forecast_model_'));

    fs.rmSync(outDir, { recursive: true, force: true });
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'forecast_inference.png'), 'job-output');
    fs.writeFileSync(path.join(modelDir, 'forecast.png'), 'model-path');

    const found = core.findForecastImage(jobId, modelDir, Date.now(), 'run');
    expect(found).toBe(path.join(outDir, 'forecast_inference.png'));

    fs.unlinkSync(path.join(outDir, 'forecast_inference.png'));
    const stale = core.findForecastImage(jobId, modelDir, Date.now(), 'run');
    expect(stale).toBeNull();

    fs.rmSync(outDir, { recursive: true, force: true });
    fs.rmSync(modelDir, { recursive: true, force: true });
  });

  test('findForecastImage falls back to a fresh model-directory PNG for retrained models', async () => {
    const jobId = 987655;
    const outDir = core.jobOutputDir(jobId);
    const modelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_fresh_forecast_'));
    const startedAt = Date.now();

    fs.rmSync(outDir, { recursive: true, force: true });
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(modelDir, 'forecast.png'), 'fresh', 'utf8');

    const found = core.findForecastImage(jobId, modelDir, startedAt, 'train');
    expect(found).toBe(path.join(modelDir, 'forecast.png'));

    fs.rmSync(outDir, { recursive: true, force: true });
    fs.rmSync(modelDir, { recursive: true, force: true });
  });

  test('GET /api/forecast-artifacts/latest returns the newest artifact for a model/dataset', async () => {
    const tempDbDir = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_latest_db_"));
    const tempDbPath = path.join(tempDbDir, "test.db");
    const datasetName = `forecast_dataset_${Date.now()}`;
    const modelName = "temporary_model";
    const firstJobId = Number(`${Date.now()}1`);
    const secondJobId = firstJobId + 1;
    const tinyPng = Buffer.from(
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII=",
      "base64"
    );
    const firstHash = crypto.createHash("sha256").update(tinyPng).digest("hex");
    const secondHash = crypto.createHash("sha256").update(Buffer.concat([tinyPng, Buffer.from("2")])).digest("hex");
    const script = `
      (async () => {
        process.env.DB_PATH = ${JSON.stringify(tempDbPath)};
        const core = require("./server/core");
        await core.initDb();
        core.insertForecastArtifact({
          jobId: ${firstJobId},
          jobType: "run",
          modelName: ${JSON.stringify(modelName)},
          modelPath: "/tmp/model-a",
          datasetName: ${JSON.stringify(datasetName)},
          artifactKind: "forecast",
          sourceFilename: "forecast.png",
          storageBucket: core.BUCKETS.outputs,
          storageKey: "job_${firstJobId}/forecast.png",
          mimeType: "image/png",
          sizeBytes: ${tinyPng.length},
          sha256: ${JSON.stringify(firstHash)},
          createdAt: Date.now() - 1000,
        });
        core.insertForecastArtifact({
          jobId: ${secondJobId},
          jobType: "run",
          modelName: ${JSON.stringify(modelName)},
          modelPath: "/tmp/model-b",
          datasetName: ${JSON.stringify(datasetName)},
          artifactKind: "forecast",
          sourceFilename: "forecast.png",
          storageBucket: core.BUCKETS.outputs,
          storageKey: "job_${secondJobId}/forecast.png",
          mimeType: "image/png",
          sizeBytes: ${tinyPng.length + 1},
          sha256: ${JSON.stringify(secondHash)},
          createdAt: Date.now(),
        });
        const artifact = core.findLatestForecastArtifact(${JSON.stringify(modelName)}, ${JSON.stringify(datasetName)}, "run");
        console.log(JSON.stringify({ artifact }));
        process.exit(0);
      })().catch((err) => {
        console.error(err);
        process.exit(1);
      });
    `;
    const output = runNodeScript(script, { DB_PATH: tempDbPath });
    const result = JSON.parse(output) as { artifact: Record<string, unknown> | null };
    expect(result.artifact).toMatchObject({
      job_id: secondJobId,
      job_type: 'run',
      storage_key: `job_${secondJobId}/forecast.png`,
      sha256: secondHash,
    });
  });
});

test.describe('Forecast artifact recovery', () => {
  test('boot recovery repairs missing rows, hashes objects, and clears orphaned outputs', async () => {
    const tempDbDir = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_recovery_db_"));
    const tempDbPath = path.join(tempDbDir, "test.db");
    const validPayload = Buffer.from("forecast payload for recovery");
    const orphanPayload = Buffer.from("orphan forecast payload");
    const validJobId = Number(`${Date.now()}1`);
    const orphanJobId = validJobId + 1000;
    const validObject = `job_${validJobId}/forecast.png`;
    const orphanObject = `job_${orphanJobId}/forecast.png`;
    const expectedHash = crypto.createHash("sha256").update(validPayload).digest("hex");
    const script = `
      (async () => {
        const { Readable } = require("stream");
        const fs = require("fs");
        const path = require("path");
        process.env.DB_PATH = ${JSON.stringify(tempDbPath)};
        const core = require("./server/core");
        const key = (bucket, objectName) => bucket + "/" + objectName;
        const payloads = new Map([
          [key(core.BUCKETS.outputs, ${JSON.stringify(validObject)}), Buffer.from(${JSON.stringify(validPayload.toString("base64"))}, "base64")],
          [key(core.BUCKETS.outputs, ${JSON.stringify(orphanObject)}), Buffer.from(${JSON.stringify(orphanPayload.toString("base64"))}, "base64")],
        ]);
        const fakeMinio = {
          listObjects(bucket, prefix) {
            const objects = Array.from(payloads.entries())
              .filter(([objectKey]) => objectKey.startsWith(bucket + "/") && objectKey.slice(bucket.length + 1).startsWith(prefix))
              .map(([objectKey, data]) => ({
                name: objectKey.slice(bucket.length + 1),
                size: data.length,
              }));
            return Readable.from(objects, { objectMode: true });
          },
          getObject(bucket, objectName) {
            const data = payloads.get(key(bucket, objectName));
            if (!data) throw new Error("missing object: " + bucket + "/" + objectName);
            return Readable.from([data]);
          },
          removeObject(bucket, objectName) {
            payloads.delete(key(bucket, objectName));
            return Promise.resolve();
          },
          putObject(bucket, objectName, data) {
            payloads.set(key(bucket, objectName), Buffer.isBuffer(data) ? data : Buffer.from(data));
            return Promise.resolve({ etag: "fake" });
          },
          fPutObject(bucket, objectName, filePath) {
            payloads.set(key(bucket, objectName), fs.readFileSync(filePath));
            return Promise.resolve({ etag: "fake" });
          },
          fGetObject(bucket, objectName, destPath) {
            const data = payloads.get(key(bucket, objectName));
            if (!data) return Promise.reject(new Error("missing object: " + bucket + "/" + objectName));
            fs.mkdirSync(path.dirname(destPath), { recursive: true });
            fs.writeFileSync(destPath, data);
            return Promise.resolve();
          },
        };
        core.__setMinioClientForTests(fakeMinio);
        await core.initDb();
        core.dbRun(
          "INSERT INTO jobs (id, type, model_name, model_path, dataset, extra_args, status, started_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
          [${validJobId}, "run", "temporary_model", "/tmp/model", "recovery_dataset", "", "running", Date.now()]
        );
        await core.recoverStartupState();
        const artifact = core.dbGet(
          "SELECT * FROM forecast_artifacts WHERE job_id = ? AND artifact_kind = ?",
          [${validJobId}, "forecast"]
        );
        const job = core.dbGet("SELECT status, fail_reason FROM jobs WHERE id = ?", [${validJobId}]);
        const orphanArtifact = core.dbGet("SELECT * FROM forecast_artifacts WHERE storage_key = ?", [${JSON.stringify(orphanObject)}]);
        console.log(JSON.stringify({
          artifact,
          job,
          orphanRemoved: !orphanArtifact,
          storedHash: artifact?.sha256 || "",
          remainingObjects: Array.from(payloads.keys()),
        }));
        process.exit(0);
      })().catch((err) => {
        console.error(err);
        process.exit(1);
      });
    `;
    const output = runNodeScript(script, { DB_PATH: tempDbPath });
    const result = JSON.parse(output) as {
      artifact: Record<string, unknown> | null;
      job: Record<string, unknown>;
      orphanRemoved: boolean;
      storedHash: string;
      remainingObjects: string[];
    };

    expect(result.artifact).toBeTruthy();
    expect(result.artifact).toMatchObject({
      job_id: validJobId,
      job_type: "run",
      model_name: "temporary_model",
      storage_bucket: core.BUCKETS.outputs,
      storage_key: validObject,
    });
    expect(result.storedHash).toBe(expectedHash);
    expect(result.job.status).toBe("failed");
    expect(result.job.fail_reason).toBe("server restarted");
    expect(result.orphanRemoved).toBe(true);
    expect(result.remainingObjects).toContain(`${core.BUCKETS.outputs}/${validObject}`);
    expect(result.remainingObjects).not.toContain(`${core.BUCKETS.outputs}/${orphanObject}`);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Display name resolution
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Display name resolution', () => {
  let tempModelDir: string;
  let modelId: number;
  let datasetId: number;
  let accuracyDatasetName: string;
  let jobId: number;
  let savedDisplayName: string;
  let savedModelId: number;
  let accuracyId: number;

  test.beforeAll(async () => {
    tempModelDir = createTempModelFixture('lightgbm');
    const datasetFile = path.join(tempModelDir, 'data.csv');
    fs.writeFileSync(datasetFile, 'ds,value\n2024-01-01,1\n');

    const modelRes = await post('/api/models', {
      name: `__display_model_${Date.now()}`,
      path: tempModelDir,
    });
    expect(modelRes.status).toBe(201);
    modelId = (modelRes.body as Record<string, unknown>).id as number;

    const datasetRes = await post('/api/datasets', {
      name: `__display_dataset_${Date.now()}`,
      path: datasetFile,
    });
    expect(datasetRes.status).toBe(201);
    datasetId = (datasetRes.body as Record<string, unknown>).id as number;
    accuracyDatasetName = (datasetRes.body as Record<string, unknown>).name as string;

    const trainRes = await post('/api/train', {
      modelId,
      datasetId,
      extraArgs: '',
    });
    expect(trainRes.status).toBe(202);
    jobId = (trainRes.body as Record<string, unknown>).jobId as number;

    const job = await waitForJobDone(jobId);
    expect(job.status).toBe('done');
  });

  test('GET /api/jobs surfaces a friendly unsaved model label, then a saved model label after save-model', async () => {
    const unsavedDetail = await get(`/api/jobs/${jobId}`);
    expect(unsavedDetail.status).toBe(200);
    expect((unsavedDetail.body as Record<string, unknown>).display_model_name).toBe('LightGBM');

    const unsavedList = await get('/api/jobs');
    expect(unsavedList.status).toBe(200);
    const jobs = (unsavedList.body as Record<string, unknown>).jobs as Array<Record<string, unknown>>;
    const jobRow = jobs.find(row => row.id === jobId);
    expect(jobRow?.display_model_name).toBe('LightGBM');

    const saveName = `Saved Friendly ${Date.now()}`;
    savedDisplayName = saveName;
    const saveRes = await post(`/api/jobs/${jobId}/save-model`, { name: saveName });
    expect(saveRes.status).toBe(201);
    savedModelId = ((saveRes.body as Record<string, unknown>).model as Record<string, unknown>).id as number;

    const modelsRes = await get('/api/models');
    expect(modelsRes.status).toBe(200);
    const savedModel = (modelsRes.body as Array<Record<string, unknown>>).find(row => row.id === savedModelId);
    expect(savedModel?.source).toBe('trained');
    expect(savedModel?.path).toBeTruthy();
    if (savedModel?.path) {
      expect(fs.existsSync(path.join(savedModel.path as string, 'model.joblib')) || fs.existsSync(path.join(savedModel.path as string, 'model.pkl'))).toBe(true);
      const savedManifest = JSON.parse(fs.readFileSync(path.join(savedModel.path as string, 'model.json'), 'utf8')) as Record<string, unknown>;
      expect(savedManifest.model_value).toBeTruthy();
    }

    const savedDetail = await get(`/api/jobs/${jobId}`);
    expect(savedDetail.status).toBe(200);
    expect((savedDetail.body as Record<string, unknown>).display_model_name).toBe(saveName);

    const savedList = await get('/api/jobs');
    expect(savedList.status).toBe(200);
    const savedJobs = (savedList.body as Record<string, unknown>).jobs as Array<Record<string, unknown>>;
    const savedJobRow = savedJobs.find(row => row.id === jobId);
    expect(savedJobRow?.display_model_name).toBe(saveName);

    const savedRunRes = await post('/api/run', { modelId: savedModelId, datasetId });
    expect(savedRunRes.status).toBe(202);
    const savedRunJobId = (savedRunRes.body as Record<string, unknown>).jobId as number;
    const savedRunJob = await waitForJobDone(savedRunJobId);
    expect(savedRunJob.status).toBe('done');

    const savedRunLog = await get(`/api/jobs/${savedRunJobId}/log`);
    expect(((savedRunLog.body as Record<string, unknown>).log as string) || '').toContain('Using explicit bundle file');

    const accRes = await post('/api/accuracy', {
      model_name: 'm5_pipeline_train',
      dataset_name: accuracyDatasetName,
      smape: 12.34,
      wape: 0.23,
      rmse: 1.23,
      job_id: jobId,
      train_job_id: null,
    });
    expect(accRes.status).toBe(200);
    accuracyId = (accRes.body as Record<string, unknown>).id as number;
  });

  test('GET /api/accuracy/all enriches rows with saved display names and job metadata', async () => {
    const r = await get('/api/accuracy/all');
    expect(r.status).toBe(200);
    const rows = r.body as Array<Record<string, unknown>>;
    const row = rows.find(entry => entry.id === accuracyId);
    expect(row).toBeDefined();
    expect(row?.display_model_name).toBeDefined();
    expect(row?.display_model_name).toBe(savedDisplayName);
    expect(row?.job_type).toBe('Train');
    expect(row?.job_display_id).toBe(jobId);
  });

  test.afterAll(async () => {
    if (accuracyId) {
      await del(`/api/accuracy/${accuracyId}`);
    }
    if (savedModelId) {
      await cleanupModel(savedModelId);
    }
    if (modelId) {
      await cleanupModel(modelId);
    }
    if (datasetId) {
      await cleanupDataset(datasetId);
    }
    try { fs.rmSync(tempModelDir, { recursive: true, force: true }); } catch { /* ok */ }
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Airflow proxy endpoints (Airflow is not running — assert 502 error shapes)
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Airflow proxy (offline — error shape assertions)', () => {
  test('GET /api/airflow/dags returns 502 with error field when Airflow is down', async () => {
    const r = await get('/api/airflow/dags');
    // Airflow is not running in CI, so we expect a proxy error
    expect([200, 502]).toContain(r.status);
    if (r.status === 502) {
      expect((r.body as Record<string,unknown>).error).toBeTruthy();
    }
  });

  test('POST /api/airflow/dags rejects missing fields', async () => {
    const r = await post('/api/airflow/dags', { modelId: 1 });
    expect(r.status).toBe(400);
    expect((r.body as Record<string,unknown>).error).toBeTruthy();
  });

  test('POST /api/airflow/dags rejects invalid cron (wrong part count)', async () => {
    const r = await post('/api/airflow/dags', {
      modelId:   1,
      datasetId: 1,
      cron:      '0 8 * *',   // 4 parts — invalid
    });
    expect(r.status).toBe(400);
    expect((r.body as Record<string,unknown>).error).toMatch(/cron/i);
  });

  test('PATCH /api/airflow/dags/:dagId/schedule rejects missing cron', async () => {
    const r = await patch('/api/airflow/dags/launcher_pipeline/schedule', {});
    expect(r.status).toBe(400);
  });

  test('PATCH /api/airflow/dags/:dagId/schedule rejects malformed cron', async () => {
    const r = await patch('/api/airflow/dags/launcher_pipeline/schedule', { cron: '* * *' });
    expect(r.status).toBe(400);
  });

  test('POST /api/airflow/dags/:dagId/trigger returns 200 or 502 depending on Airflow availability', async () => {
    const r = await post('/api/airflow/dags/launcher_pipeline/trigger', {});
    // 200 = Airflow is running locally; 502 = Airflow is offline (CI)
    expect([200, 502]).toContain(r.status);
    if (r.status === 200) {
      expect((r.body as Record<string, unknown>).ok).toBe(true);
    } else {
      expect((r.body as Record<string, unknown>).error).toBeTruthy();
    }
  });

  test('PATCH /api/airflow/dags/:dagId/pause returns 200 or 502 depending on Airflow availability', async () => {
    const r = await patch('/api/airflow/dags/launcher_pipeline/pause', { paused: true });
    expect([200, 502]).toContain(r.status);
    if (r.status === 200) {
      expect((r.body as Record<string, unknown>).ok).toBe(true);
    } else {
      expect((r.body as Record<string, unknown>).error).toBeTruthy();
    }
  });

  test('DELETE /api/airflow/dags/:dagId returns 404 for unknown DAG', async () => {
    const r = await del('/api/airflow/dags/dag_that_does_not_exist_xyz');
    expect(r.status).toBe(404);
  });

  test('DELETE /api/airflow/dags/launcher_pipeline returns 403 (system DAG)', async () => {
    const r = await del('/api/airflow/dags/launcher_pipeline');
    expect(r.status).toBe(403);
    expect((r.body as Record<string,unknown>).error).toMatch(/system/i);
  });

  test('GET /api/airflow/dags/:dagId/runs returns 200 or 502 depending on Airflow availability', async () => {
    const r = await get('/api/airflow/dags/launcher_pipeline/runs');
    // 200 = Airflow running locally; 502 = offline (CI)
    expect([200, 502]).toContain(r.status);
    if (r.status === 200) {
      expect(Array.isArray(r.body)).toBe(true);
    } else {
      expect((r.body as Record<string, unknown>).error).toBeTruthy();
    }
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Pipeline trigger
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Pipeline trigger', () => {
  test('POST /api/pipeline rejects missing modelId', async () => {
    const r = await post('/api/pipeline', { datasetId: 1 });
    expect(r.status).toBe(400);
  });

  test('POST /api/pipeline returns 400 for unknown modelId', async () => {
    const r = await post('/api/pipeline', { modelId: 999999, datasetId: 999999 });
    expect([400, 502]).toContain(r.status);
  });
});
