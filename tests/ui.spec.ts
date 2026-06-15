/**
 * tests/ui.spec.ts
 *
 * Black-box Playwright UI tests for the AI Model Launcher frontend.
 * Selectors are derived from the actual index.html markup.
 *
 * Nav buttons:  #nav-models, #nav-datasets, #nav-list, #nav-schedules, #nav-pipeline
 * Views:        #view-models, #view-datasets, #view-list, #view-schedules, #view-pipeline, #view-job
 * Sidebar:      #sidebar, #btn-collapse
 */

import fs from 'fs';
import os from 'os';
import path from 'path';
import { test, expect, Page } from '@playwright/test';
import { get, post, del, sleep, cleanupDataset, cleanupModel, uploadForecastArtifact } from './helpers';

// ── Navigation helper ─────────────────────────────────────────────────────────

type NavKey = 'models' | 'datasets' | 'list' | 'schedules' | 'pipeline';

const NAV_BUTTON: Record<NavKey, string> = {
  models:    '#nav-models',
  datasets:  '#nav-datasets',
  list:      '#nav-list',
  schedules: '#nav-schedules',
  pipeline:  '#nav-pipeline',
};

const VIEW_ID: Record<NavKey, string> = {
  models:    '#view-models',
  datasets:  '#view-datasets',
  list:      '#view-list',
  schedules: '#view-schedules',
  pipeline:  '#view-pipeline',
};

async function goTo(page: Page, view: NavKey) {
  await page.click(NAV_BUTTON[view]);
  // showView() toggles the .active class synchronously via JS
  await page.waitForFunction(
    (id) => document.querySelector(id)?.classList.contains('active'),
    VIEW_ID[view],
    { timeout: 5000 },
  );
  await page.waitForLoadState('domcontentloaded');
}

function trackErrors(page: Page): () => string[] {
  const errors: string[] = [];
  page.on('pageerror', err => errors.push(err.message));
  return () => errors;
}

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
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_ui_model_name_'));
  const script = `import json
import os
from pathlib import Path
import joblib

out_dir = Path(os.environ["JOB_OUTPUT_DIR"])
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "artifact.txt").write_text("ok", encoding="utf-8")
(out_dir / "model_metadata.json").write_text(json.dumps({"source": "test-fixture"}), encoding="utf-8")
joblib.dump({"model": "stub-bundle"}, out_dir / "model.joblib")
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

// ─────────────────────────────────────────────────────────────────────────────
// Smoke suite
// ─────────────────────────────────────────────────────────────────────────────

test.describe('UI — smoke suite', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
  });

  // ── Page load ──────────────────────────────────────────────────────────

  test('app loads without JS errors', async ({ page }) => {
    const getErrors = trackErrors(page);
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.waitForTimeout(400);
    expect(getErrors()).toHaveLength(0);
  });

  test('page title is "Simultaneous Predictive AI Launcher"', async ({ page }) => {
    await expect(page).toHaveTitle('Simultaneous Predictive AI Launcher');
  });

  test('sidebar is visible on load', async ({ page }) => {
    await expect(page.locator('#sidebar')).toBeVisible();
  });

  test('all five nav buttons are present', async ({ page }) => {
    for (const id of Object.values(NAV_BUTTON)) {
      await expect(page.locator(id)).toBeAttached();
    }
  });

  // ── Models view ────────────────────────────────────────────────────────

  test.describe('Models view', () => {
    test.beforeEach(async ({ page }) => { await goTo(page, 'models'); });

    test('#view-models gets .active class', async ({ page }) => {
      await expect(page.locator('#view-models')).toHaveClass(/active/);
    });

    test('main title shows "Models"', async ({ page }) => {
      await expect(page.locator('#main-title')).toHaveText('Models');
    });

    test('Add Model name input is visible', async ({ page }) => {
      await expect(page.locator('#model-add-name')).toBeVisible();
    });

    test('Add Model path input is visible', async ({ page }) => {
      await expect(page.locator('#model-add-path')).toBeVisible();
    });

    test('"Add Model" button is visible', async ({ page }) => {
      const btn = page.getByRole('button', { name: 'Add Model' });
      await expect(btn).toBeVisible();
      await expect(btn).toHaveText('Add Model');
    });

    test('#models-grid container is in the DOM', async ({ page }) => {
      await expect(page.locator('#models-grid')).toBeAttached();
    });

    test('no JS errors', async ({ page }) => {
      const getErrors = trackErrors(page);
      await page.waitForTimeout(500);
      expect(getErrors()).toHaveLength(0);
    });
  });

  // ── Datasets view ──────────────────────────────────────────────────────

  test.describe('Datasets view', () => {
    test.beforeEach(async ({ page }) => { await goTo(page, 'datasets'); });

    test('#view-datasets gets .active class', async ({ page }) => {
      await expect(page.locator('#view-datasets')).toHaveClass(/active/);
    });

    test('main title shows "Datasets"', async ({ page }) => {
      await expect(page.locator('#main-title')).toHaveText('Datasets');
    });

    test('Add Dataset name input is visible', async ({ page }) => {
      await expect(page.locator('#dataset-add-name')).toBeVisible();
    });

    test('Add Dataset path input is visible', async ({ page }) => {
      await expect(page.locator('#dataset-add-path')).toBeVisible();
    });

    test('"Add Dataset" button is visible', async ({ page }) => {
      const btn = page.getByRole('button', { name: 'Add Dataset' });
      await expect(btn).toBeVisible();
      await expect(btn).toHaveText('Add Dataset');
    });

    test('#datasets-grid container is in the DOM', async ({ page }) => {
      await expect(page.locator('#datasets-grid')).toBeAttached();
    });

    test('no JS errors', async ({ page }) => {
      const getErrors = trackErrors(page);
      await page.waitForTimeout(500);
      expect(getErrors()).toHaveLength(0);
    });
  });

  // ── Job History view ───────────────────────────────────────────────────

  test.describe('Job History view', () => {
    test.beforeEach(async ({ page }) => { await goTo(page, 'list'); });

    test('#view-list gets .active class', async ({ page }) => {
      await expect(page.locator('#view-list')).toHaveClass(/active/);
    });

    test('main title shows "Job History"', async ({ page }) => {
      await expect(page.locator('#main-title')).toHaveText('Job History');
    });

    test('#search-input is visible', async ({ page }) => {
      await expect(page.locator('#search-input')).toBeVisible();
    });

    test('"+ New Job" button is visible', async ({ page }) => {
      await expect(page.locator('#view-list .btn-new')).toBeVisible();
    });

    test('#jobs-tbody is in the DOM', async ({ page }) => {
      await expect(page.locator('#jobs-tbody')).toBeAttached();
    });

    test('#jobs-count updates after load', async ({ page }) => {
      await page.waitForTimeout(600);
      const text = await page.locator('#jobs-count').innerText();
      // Should show a count like "0 jobs" or "5 jobs", not the default "—"
      expect(text).toMatch(/job/i);
    });

    test('no JS errors', async ({ page }) => {
      const getErrors = trackErrors(page);
      await page.waitForTimeout(500);
      expect(getErrors()).toHaveLength(0);
    });
  });

  // ── Schedules view ─────────────────────────────────────────────────────

  test.describe('Schedules view', () => {
    test.beforeEach(async ({ page }) => { await goTo(page, 'schedules'); });

    test('#view-schedules gets .active class', async ({ page }) => {
      await expect(page.locator('#view-schedules')).toHaveClass(/active/);
    });

    test('main title shows "Schedules"', async ({ page }) => {
      await expect(page.locator('#main-title')).toHaveText('Schedules');
    });

    test('Create DAG form selects are present', async ({ page }) => {
      await expect(page.locator('#sched-model-sel')).toBeAttached();
      await expect(page.locator('#sched-dataset-sel')).toBeAttached();
      await expect(page.locator('#sched-ist-hour')).toBeAttached();
      await expect(page.locator('#sched-ist-minute')).toBeAttached();
      await expect(page.locator('#sched-ist-ampm')).toBeAttached();
    });

    test('#dag-list renders content or error (never blank)', async ({ page }) => {
      // Wait for Airflow fetch to finish (success or timeout)
      await page.waitForTimeout(2000);
      const dagList = page.locator('#dag-list');
      await expect(dagList).toBeAttached();
      const text = await dagList.innerText();
      expect(text.trim().length).toBeGreaterThan(0);
    });

    test('Refresh button is visible', async ({ page }) => {
      await expect(page.locator('#view-schedules .btn-refresh-sm').first()).toBeVisible();
    });

    test('cron preview element is present', async ({ page }) => {
      await expect(page.locator('#sched-cron-preview')).toBeAttached();
    });

    test('no JS errors', async ({ page }) => {
      const getErrors = trackErrors(page);
      await page.waitForTimeout(1500);
      expect(getErrors()).toHaveLength(0);
    });
  });

  // ── Accuracy Records view ───────────────────────────────────────────────

  test.describe('Accuracy Records view', () => {
    test.beforeEach(async ({ page }) => { await goTo(page, 'pipeline'); });

    test('#view-pipeline gets .active class', async ({ page }) => {
      await expect(page.locator('#view-pipeline')).toHaveClass(/active/);
    });

    test('main title shows "Accuracy Records"', async ({ page }) => {
      await expect(page.locator('#main-title')).toHaveText('Accuracy Records');
    });

    test('subtitle mentions pipeline runs', async ({ page }) => {
      await expect(page.locator('#view-pipeline')).toContainText('All pipeline run results');
    });

    test('stat strip container is in the DOM', async ({ page }) => {
      await expect(page.locator('#ph-stat-strip')).toBeAttached();
    });

    test('run history table body is in the DOM', async ({ page }) => {
      await expect(page.locator('#ph-hist-tbody')).toBeAttached();
    });

    test('accuracy chart canvas is present', async ({ page }) => {
      await expect(page.locator('#ph-acc-chart')).toBeAttached();
    });

    test('history table has content after load (rows or empty-state)', async ({ page }) => {
      await page.waitForTimeout(1500);
      const text = await page.locator('#ph-hist-tbody').innerText();
      expect(text.trim().length).toBeGreaterThan(0);
    });

    test('no JS errors', async ({ page }) => {
      const getErrors = trackErrors(page);
      await page.waitForTimeout(1500);
      expect(getErrors()).toHaveLength(0);
    });
  });

  test.describe('Accuracy Records labels', () => {
    let tempModelDir: string;
    let modelId: number;
    let datasetId: number;
    let jobId: number;
    let savedName: string;
    let savedModelId: number;
    let accuracyId: number;

    test.beforeAll(async () => {
      tempModelDir = createTempModelFixture('lightgbm');
      const datasetFile = path.join(tempModelDir, 'data.csv');
      fs.writeFileSync(datasetFile, 'ds,value\n2024-01-01,1\n');

      const modelRes = await post('/api/models', {
        name: `__ui_display_model_${Date.now()}`,
        path: tempModelDir,
      });
      expect(modelRes.status).toBe(201);
      modelId = (modelRes.body as Record<string, unknown>).id as number;

      const datasetRes = await post('/api/datasets', {
        name: `__ui_display_dataset_${Date.now()}`,
        path: datasetFile,
      });
      expect(datasetRes.status).toBe(201);
      datasetId = (datasetRes.body as Record<string, unknown>).id as number;

      const trainRes = await post('/api/train', {
        modelId,
        datasetId,
        extraArgs: '',
      });
      expect(trainRes.status).toBe(202);
      jobId = (trainRes.body as Record<string, unknown>).jobId as number;

      const job = await waitForJobDone(jobId);
      expect(job.status).toBe('done');

      const requestedSaveName = `Saved UI ${Date.now()}`;
      savedName = requestedSaveName;
      const saveRes = await post(`/api/jobs/${jobId}/save-model`, { name: requestedSaveName });
      expect(saveRes.status).toBe(201);
      const savedModel = (saveRes.body as Record<string, unknown>).model as Record<string, unknown>;
      savedModelId = savedModel.id as number;
      savedName = savedModel.name as string;
      expect(savedName).toBe(`${requestedSaveName}_${jobId}`);

      const accRes = await post('/api/accuracy', {
        model_name: 'm5_pipeline_train',
        dataset_name: (datasetRes.body as Record<string, unknown>).name as string,
        smape: 9.87,
        wape: 0.12,
        rmse: 0.45,
        job_id: jobId,
        train_job_id: null,
      });
      expect(accRes.status).toBe(200);
      accuracyId = (accRes.body as Record<string, unknown>).id as number;
    });

    test('run history shows a Job header, hides Train job, and renders friendly labels', async ({ page }) => {
      await goTo(page, 'pipeline');
      await page.waitForTimeout(1000);

      const headers = await page.locator('.ph-hist-table th').allTextContents();
      expect(headers).toContain('Job');
      expect(headers).not.toContain('Train job');

      const row = page.locator('#ph-hist-tbody tr').filter({ hasText: savedName }).first();
      await expect(row).toBeVisible();
      await expect(row).toContainText(savedName);
      await expect(row).toContainText(new RegExp(`Train\\s+#${jobId}`));
      await expect(row).not.toContainText('m5_pipeline_train');
    });

    test.afterAll(async () => {
      if (accuracyId) await del(`/api/accuracy/${accuracyId}`);
      if (savedModelId) await cleanupModel(savedModelId);
      if (modelId) await cleanupModel(modelId);
      if (datasetId) await cleanupDataset(datasetId);
      try { fs.rmSync(tempModelDir, { recursive: true, force: true }); } catch { /* ok */ }
    });
  });

  // ── New Job view (via "+ New Job" button) ──────────────────────────────

  test.describe('New Job view', () => {
    test.beforeEach(async ({ page }) => {
      await goTo(page, 'list');
      await page.click('#view-list .btn-new');
      await page.waitForFunction(
        () => document.querySelector('#view-job')?.classList.contains('active'),
        { timeout: 5000 },
      );
      await page.waitForLoadState('domcontentloaded');
    });

    test('#view-job gets .active class', async ({ page }) => {
      await expect(page.locator('#view-job')).toHaveClass(/active/);
    });

    test('main title shows "New Job"', async ({ page }) => {
      await expect(page.locator('#main-title')).toHaveText('New Job');
    });

    test('model select trigger is visible', async ({ page }) => {
      await expect(page.locator('#model-trigger')).toBeVisible();
    });

    test('dataset select trigger is present', async ({ page }) => {
      await expect(page.locator('#dataset-trigger')).toBeAttached();
    });

    test('#btn-train is visible and labelled "Train"', async ({ page }) => {
      await expect(page.locator('#btn-train')).toBeVisible();
      await expect(page.locator('#btn-train')).toHaveText('Train');
    });

    test('#btn-run is visible and labelled "Run"', async ({ page }) => {
      await expect(page.locator('#btn-run')).toBeVisible();
      await expect(page.locator('#btn-run')).toHaveText('Run');
    });

    test('#btn-pipeline is visible', async ({ page }) => {
      await expect(page.locator('#btn-pipeline')).toBeVisible();
    });

    test('#extra-args input is visible', async ({ page }) => {
      await expect(page.locator('#extra-args')).toBeVisible();
    });

    test('#log-box is visible', async ({ page }) => {
      await expect(page.locator('#log-box')).toBeVisible();
    });

    test('Train and Run are disabled before a model is selected', async ({ page }) => {
      await expect(page.locator('#btn-train')).toBeDisabled();
      await expect(page.locator('#btn-run')).toBeDisabled();
    });

    test('no JS errors', async ({ page }) => {
      const getErrors = trackErrors(page);
      await page.waitForTimeout(500);
      expect(getErrors()).toHaveLength(0);
    });
  });
});

test.describe('Chronos zero-shot UI', () => {
  let datasetId: number;
  let datasetName: string;
  let jobId: number;

  test.beforeAll(async () => {
    datasetName = `__ui_chronos_bundle_${Date.now()}`;
    const res = await post('/api/datasets', {
      name: datasetName,
      path: path.join(process.cwd(), 'datasets', 'm5_bundle'),
    });
    expect(res.status).toBe(201);
    datasetId = (res.body as Record<string, unknown>).id as number;
  });

  test.afterAll(async () => {
    if (datasetId) await cleanupDataset(datasetId);
  });

  test('fresh Chronos selection shows the inference mode and hides tree hyperparameters', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.click('#view-list .btn-new');
    await page.waitForFunction(() => document.querySelector('#view-job')?.classList.contains('active'));

    await page.selectOption('#model-source-sel', 'fresh');
    await page.selectOption('#fresh-model-type', 'chronos_2');

    await expect(page.locator('#fresh-model-type')).toHaveValue('chronos_2');
    await expect(page.locator('#pipeline-mode')).toHaveValue('inference');
    await expect(page.locator('#m5-hyperparams-row')).toBeHidden();
    await expect(page.locator('#chronos-zero-shot-note')).toBeVisible();
    await expect(page.locator('#pipeline-mode option[value="train"]')).toBeHidden();
  });

  test('Chronos pipeline request sends zero-shot payload without tree hyperparameters', async ({ page }) => {
    let capturedBody: unknown = null;
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.click('#view-list .btn-new');
    await page.waitForFunction(() => document.querySelector('#view-job')?.classList.contains('active'));

    await page.selectOption('#model-source-sel', 'fresh');
    await page.selectOption('#fresh-model-type', 'chronos_2');
    await page.waitForFunction(() => !document.querySelector('#dataset-trigger')?.disabled);

    await page.route('**/api/m5/trigger', async (route) => {
      const body = JSON.parse(route.request().postData() || '{}');
      capturedBody = body;
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          ok: true,
          dag_id: 'm5_inference',
          dag_run_id: 'manual__chronos',
          conf: body.conf,
          jobId: 12345,
        }),
      });
    });

    await page.click('#dataset-trigger');
    await page.locator('#dataset-panel .cs-option', { hasText: datasetName }).click();
    await page.click('#btn-pipeline');

    const payload = capturedBody as Record<string, unknown>;
    expect(payload.modelType).toBe('chronos_2');
    expect(payload.modelId).toBeUndefined();
    expect((payload.conf as Record<string, unknown>).model_type).toBe('chronos_2');
    expect((payload.conf as Record<string, unknown>).learning_rate).toBeUndefined();
    expect((payload.conf as Record<string, unknown>).n_estimators).toBeUndefined();
    expect((payload.conf as Record<string, unknown>).num_leaves).toBeUndefined();
    expect((payload.conf as Record<string, unknown>).max_depth).toBeUndefined();
    expect((payload.conf as Record<string, unknown>).mode).toBe('inference');
  });

  test('completed Chronos jobs expose forecast and predictions artifact links', async ({ page }) => {
    const triggerRes = await post('/api/m5/trigger', {
      datasetId,
      modelType: 'chronos_2',
      modelName: 'Chronos-2 Zero-Shot',
      conf: {
        mode: 'train',
        model_type: 'chronos_2',
        chronos_model_path: 'amazon/chronos-2',
        chronos_context_days: 84,
        chronos_series_batch_size: 256,
        chronos_device: 'cpu',
      },
    });
    // This assertion only runs when the CI environment exposes a working
    // Chronos zero-shot trigger path.
    if (triggerRes.status !== 200) {
      test.skip(true, `Chronos zero-shot flow unavailable in this CI environment: ${(triggerRes.body as Record<string, unknown>)?.error || triggerRes.status}`);
    }
    expect(triggerRes.status).toBe(200);
    jobId = (triggerRes.body as Record<string, unknown>).jobId as number;

    const job = await waitForJobDone(jobId);
    expect(job.status).toBe('done');

    await uploadForecastArtifact(jobId, Buffer.from([
      0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
      0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
      0x08, 0x06, 0x00, 0x00, 0x00, 0x1f, 0x15, 0xc4,
      0x89, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41,
      0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
      0x02, 0x00, 0x01, 0xe5, 0x27, 0xd4, 0xa2, 0x00,
      0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
      0x42, 0x60, 0x82,
    ]));
    await fetch(`http://localhost:5557/api/jobs/${jobId}/predictions.csv`, {
      method: 'POST',
      headers: { 'Content-Type': 'text/csv' },
      body: 'id,date,d_int,actual,prediction,p10,p50,p90\nA,2024-03-20,80,10,11,9,11,13\n',
    });

    await page.goto(`/?job=${jobId}`);
    await page.waitForFunction(
      () => document.querySelector('#forecast-artifacts')?.textContent?.includes('Predictions CSV'),
      { timeout: 10000 },
    );

    await expect(page.locator('#forecast-artifacts')).toContainText('Forecast PNG');
    await expect(page.locator('#forecast-artifacts')).toContainText('Predictions CSV');
  });
});

// ── Sidebar collapse ──────────────────────────────────────────────────────────

  test.describe('Sidebar collapse', () => {
  test('#btn-collapse toggles .collapsed on #sidebar', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');

    const sidebar = page.locator('#sidebar');
    const btn     = page.locator('#btn-collapse');
    await expect(btn).toBeVisible();

    const before = await sidebar.evaluate(el => el.classList.contains('collapsed'));
    await btn.click();
    await page.waitForTimeout(250); // CSS transition
    const after = await sidebar.evaluate(el => el.classList.contains('collapsed'));

    expect(before).not.toBe(after);
  });

  test('nav labels get opacity:0 style when collapsed', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');

    // Ensure collapsed
    const sidebar = page.locator('#sidebar');
    const isCollapsed = await sidebar.evaluate(el => el.classList.contains('collapsed'));
    if (!isCollapsed) {
      await page.locator('#btn-collapse').click();
      await page.waitForTimeout(250);
    }
    await expect(sidebar).toHaveClass(/collapsed/);
    // CSS rule .sidebar.collapsed .nav-label { opacity:0 } — verify via computed style
    const opacity = await page.locator('#nav-models .nav-label').evaluate(
      el => getComputedStyle(el).opacity,
    );
    expect(parseFloat(opacity)).toBeLessThanOrEqual(0);
  });
});

// ── Dataset add interaction ───────────────────────────────────────────────────

test.describe('Dataset add flow', () => {
  test('name and path fields accept input', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.click('#nav-datasets');
    await page.waitForFunction(
      () => document.querySelector('#view-datasets')?.classList.contains('active'),
    );

    await page.fill('#dataset-add-name', '__playwright_ds');
    await expect(page.locator('#dataset-add-name')).toHaveValue('__playwright_ds');

    await page.fill('#dataset-add-path', '');
    await expect(page.locator('#dataset-add-path')).toHaveValue('');
  });

  test('submitting empty name shows error toast', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.click('#nav-datasets');
    await page.waitForFunction(
      () => document.querySelector('#view-datasets')?.classList.contains('active'),
    );

    // Make sure name is empty
    await page.fill('#dataset-add-name', '');
    await page.getByRole('button', { name: 'Add Dataset' }).click();
    await page.waitForTimeout(300);

    await expect(page.locator('#toast')).toHaveClass(/show/);
    await expect(page.locator('#toast')).toHaveClass(/error/);
  });
});

// ── Job history search ────────────────────────────────────────────────────────

test.describe('Job history search', () => {
  test('search returns empty state for nonsense query', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.click('#nav-list');
    await page.waitForFunction(
      () => document.querySelector('#view-list')?.classList.contains('active'),
    );

    await page.fill('#search-input', 'zzz_nonexistent_xyz');
    await page.waitForTimeout(600); // 300ms debounce + render

    const tbody     = page.locator('#jobs-tbody');
    const text      = await tbody.innerText();
    const clickable = await page.locator('#jobs-tbody tr[onclick]').count();
    expect(text.toLowerCase().includes('no jobs') || clickable === 0).toBe(true);
  });

  test('clearing search restores #jobs-count text', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.click('#nav-list');
    await page.waitForFunction(
      () => document.querySelector('#view-list')?.classList.contains('active'),
    );

    await page.fill('#search-input', 'zzz_nothing');
    await page.waitForTimeout(400);
    await page.fill('#search-input', '');
    await page.waitForTimeout(400);

    const text = await page.locator('#jobs-count').innerText();
    expect(text).toMatch(/job/i);
  });
});

// ── Clock and footer ──────────────────────────────────────────────────────────

test.describe('Clock and footer', () => {
  test('clock shows HH:MM:SS after 1.5s', async ({ page }) => {
    await page.goto('/');
    await page.waitForLoadState('domcontentloaded');
    await page.waitForTimeout(1500);
    await expect(page.locator('#clock')).toHaveText(/\d{2}:\d{2}:\d{2}/);
  });

  test('footer shows "port 5557"', async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('.main-footer')).toContainText('5557');
  });

  test('status pip and label are present', async ({ page }) => {
    await page.goto('/');
    await expect(page.locator('#pip')).toBeAttached();
    await expect(page.locator('#status-label')).toBeAttached();
  });
});
