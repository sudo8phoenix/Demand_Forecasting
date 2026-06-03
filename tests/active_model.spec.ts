import { test, expect } from '@playwright/test';
import fs from 'fs';
import path from 'path';
import os from 'os';
import {
  get, post,
  cleanupDataset, cleanupModel, cleanupSchedule,
  sleep
} from './helpers';

test.describe('Active Model Promotion', () => {
  let modelId: number;
  let datasetId: number;
  let tempModelDir: string;
  let tempDatasetPath: string;

  test.beforeAll(async () => {
    try {
      // 1. Create a dummy CSV dataset
      tempDatasetPath = path.join(process.cwd(), '__test_active_model_data.csv');
      let csvData = 'id,date,target,feature_1\n';
      for (let i = 1; i <= 50; i++) {
        const d = new Date(Date.UTC(2024, 0, i)).toISOString().split('T')[0];
        csvData += `1,${d},${10 + i * 0.1},${0.5 + i * 0.01}\n`;
      }
      fs.writeFileSync(tempDatasetPath, csvData);

      const dRes = await post('/api/datasets', { name: `__test_active_ds_${Date.now()}` });
      datasetId = (dRes.body as any).id;
      await post('/api/datasets/upsert', { name: (dRes.body as any).name, path: tempDatasetPath });

      // 2. Create a custom model referencing random_forest
      tempModelDir = path.join(process.cwd(), '__test_active_model_dir');
      if (fs.existsSync(tempModelDir)) fs.rmSync(tempModelDir, { recursive: true, force: true });
      fs.mkdirSync(tempModelDir);
      fs.writeFileSync(
        path.join(tempModelDir, 'model.json'),
        JSON.stringify({
          name: 'ActiveModelTest',
          model_type: 'custom',
          train_script: 'train_wrapper.py',
          run_script: 'run_wrapper.py',
          dataset_param: '--dataset',
        })
      );
      // Real wrappers
      fs.cpSync(path.join(process.cwd(), 'train_wrapper.py'), path.join(tempModelDir, 'train_wrapper.py'));
      fs.cpSync(path.join(process.cwd(), 'run_wrapper.py'), path.join(tempModelDir, 'run_wrapper.py'));
      fs.cpSync(path.join(process.cwd(), 'model_wrapper.py'), path.join(tempModelDir, 'model_wrapper.py'));

      const mRes = await post('/api/models', { name: `__test_active_model_${Date.now()}`, path: tempModelDir });
      if (mRes.status !== 201) console.error("Model creation failed:", mRes.body);
      modelId = (mRes.body as any).id;
    } catch (e) {
      console.error("beforeAll failed:", e);
      throw e;
    }
  });

  test('Successful training creates an updated artifact and promotes it', async () => {
    // Start training
    const trainRes = await post('/api/train', { modelId, datasetId, extraArgs: "--n-estimators 10" });
    if (trainRes.status !== 202) {
        console.error("Train failed:", trainRes.body);
    }
    expect(trainRes.status).toBe(202);
    const jobId = (trainRes.body as any).jobId;
    expect(jobId).toBeGreaterThan(0);

    // Wait for job to finish
    let isDone = false;
    for (let i = 0; i < 60; i++) {
      const pRes = await get(`/api/jobs/${jobId}/progress`);
      if (!(pRes.body as any).running) {
        isDone = true;
        break;
      }
      await sleep(1000);
    }
    expect(isDone).toBe(true);

    const jobRow = await get('/api/jobs');
    const job = (jobRow.body as any).jobs.find((j: any) => j.id === jobId);
    expect(job.status).toBe('done');

    // Verify GET /api/active-model returns the promoted model
    const model = (await get('/api/models')).body.find((m: any) => m.id === modelId);
    const dataset = (await get('/api/datasets')).body.find((d: any) => d.id === datasetId);
    
    const activeRes = await get(`/api/active-model?modelName=${encodeURIComponent(model.name)}&datasetName=${encodeURIComponent(dataset.name)}`);
    expect(activeRes.status).toBe(200);
    const activeData = activeRes.body as any;
    
    expect(activeData.newly_produced_by_latest_job).toBe(true);
    expect(activeData.source_train_job_id).toBe(jobId);
    expect(activeData.dataset_name).toBe(dataset.name);
    expect(activeData.artifact_hash_sha256).toBeTruthy();
    
    // Verify file exists and is recent
    expect(fs.existsSync(activeData.active_bundle_path)).toBe(true);
    const stat = fs.statSync(activeData.active_bundle_path);
    // Bundle should have been created around the time of the test
    expect(Date.now() - stat.mtimeMs).toBeLessThan(60000); // within last 60s
  });

  test('Failed training does NOT replace active weights', async () => {
    // Setup a failed train by pointing dataset to an invalid path temporarily
    const badPath = path.join(process.cwd(), '__bad_ds_missing.csv');
    
    const model = (await get('/api/models')).body.find((m: any) => m.id === modelId);
    const dataset = (await get('/api/datasets')).body.find((d: any) => d.id === datasetId);
    
    // Get current active model hash
    const activeResBefore = await get(`/api/active-model?modelName=${encodeURIComponent(model.name)}&datasetName=${encodeURIComponent(dataset.name)}`);
    const hashBefore = (activeResBefore.body as any).artifact_hash_sha256;

    // Run failed training
    const trainRes = await post('/api/train', { modelId, datasetPath: badPath });
    expect(trainRes.status).toBe(202);
    const failJobId = (trainRes.body as any).jobId;

    let isDone = false;
    for (let i = 0; i < 30; i++) {
      const pRes = await get(`/api/jobs/${failJobId}/progress`);
      if (!(pRes.body as any).running) {
        isDone = true;
        break;
      }
      await sleep(1000);
    }

    expect(isDone).toBe(true);
    const failJobRow = await get('/api/jobs');
    const failJob = (failJobRow.body as any).jobs.find((j: any) => j.id === failJobId);
    expect(failJob.status).toBe('failed');

    const activeResAfter = await get(`/api/active-model?modelName=${encodeURIComponent(model.name)}&datasetName=${encodeURIComponent(dataset.name)}`);
    expect(activeResAfter.status).toBe(200);
    expect((activeResAfter.body as any).artifact_hash_sha256).toBe(hashBefore);
  });

  test('The next /api/run uses the newly trained active weights', async () => {
    // Run inference
    const runRes = await post('/api/run', { modelId, datasetId });
    expect(runRes.status).toBe(202);
    const jobId = (runRes.body as any).jobId;

    // Wait for job to finish
    let isDone = false;
    for (let i = 0; i < 30; i++) {
      const pRes = await get(`/api/jobs/${jobId}/progress`);
      if (!(pRes.body as any).running) {
        isDone = true;
        break;
      }
      await sleep(1000);
    }
    expect(isDone).toBe(true);

    const logRes = await get(`/api/jobs/${jobId}/log`);
    const logText = (logRes.body as any).log || '';
    
    // The run is invoked with an explicit bundle path, so the log should
    // reflect that instead of falling back to active_model.json.
    expect(logText).toContain('Model resolved from explicit bundle path');
  });

  test.afterAll(async () => {
    if (modelId) await cleanupModel(modelId);
    if (datasetId) await cleanupDataset(datasetId);
    try { fs.rmSync(tempModelDir, { recursive: true, force: true }); } catch { }
    try { fs.rmSync(tempDatasetPath, { force: true }); } catch { }
  });
});
