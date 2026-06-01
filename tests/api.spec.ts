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
import {
  api, get, post, del, patch,
  seedDataset, cleanupDataset, cleanupModel, cleanupSchedule,
  sleep,
} from './helpers';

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

  test('DELETE /api/models keeps chronosh deleted instead of auto-rediscovering it', async () => {
    const modelsBefore = await get('/api/models');
    const chronosh = (modelsBefore.body as Array<Record<string, unknown>>).find((m) => m.name === 'chronosh');
    test.skip(!chronosh, 'chronosh model is not present in this workspace');

    const modelId = chronosh!.id as number;
    const modelPath = chronosh!.path as string;

    const remove = await del(`/api/models/${modelId}`);
    expect(remove.status).toBe(200);

    const modelsAfterDelete = await get('/api/models');
    expect((modelsAfterDelete.body as Array<Record<string, unknown>>).some((m) => m.name === 'chronosh')).toBe(false);

    const restore = await post('/api/models', { name: 'chronosh', path: modelPath });
    expect([200, 201, 409]).toContain(restore.status);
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

  test('POST /api/cancel with unknown jobId returns ok', async () => {
    const r = await post('/api/cancel', { jobId: 999999 });
    expect(r.status).toBe(200);
    expect((r.body as Record<string, unknown>).ok).toBe(true);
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
    const r = await patch('/api/airflow/dags/eia_ingest/schedule', {});
    expect(r.status).toBe(400);
  });

  test('PATCH /api/airflow/dags/:dagId/schedule rejects malformed cron', async () => {
    const r = await patch('/api/airflow/dags/eia_ingest/schedule', { cron: '* * *' });
    expect(r.status).toBe(400);
  });

  test('POST /api/airflow/dags/:dagId/trigger returns 200 or 502 depending on Airflow availability', async () => {
    const r = await post('/api/airflow/dags/eia_ingest/trigger', {});
    // 200 = Airflow is running locally; 502 = Airflow is offline (CI)
    expect([200, 502]).toContain(r.status);
    if (r.status === 200) {
      expect((r.body as Record<string, unknown>).ok).toBe(true);
    } else {
      expect((r.body as Record<string, unknown>).error).toBeTruthy();
    }
  });

  test('PATCH /api/airflow/dags/:dagId/pause returns 200 or 502 depending on Airflow availability', async () => {
    const r = await patch('/api/airflow/dags/eia_ingest/pause', { paused: true });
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

  test('DELETE /api/airflow/dags/eia_ingest returns 403 (system DAG)', async () => {
    const r = await del('/api/airflow/dags/eia_ingest');
    expect(r.status).toBe(403);
    expect((r.body as Record<string,unknown>).error).toMatch(/system/i);
  });

  test('GET /api/airflow/dags/:dagId/runs returns 200 or 502 depending on Airflow availability', async () => {
    const r = await get('/api/airflow/dags/eia_ingest/runs');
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
