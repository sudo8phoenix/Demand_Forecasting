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
import { spawn, spawnSync } from 'child_process';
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

function runPythonScript(script: string, extraEnv: Record<string, string> = {}) {
  const result = spawnSync("python3", ["-c", script], {
    cwd: path.join(__dirname, ".."),
    env: { ...process.env, ...extraEnv },
    encoding: "utf8",
    maxBuffer: 20 * 1024 * 1024,
  });
  if (result.status !== 0) {
    throw new Error(
      `python script failed (${result.status}): ${result.stderr || result.stdout || "no output"}`
    );
  }
  const stdout = (result.stdout || "").trim();
  if (!stdout) return "";
  const lines = stdout.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  return lines[lines.length - 1] || "";
}

async function freshCoreForDb(dbPath: string) {
  const corePath = require.resolve("../server/core");
  const previousDbPath = process.env.DB_PATH;
  delete require.cache[corePath];
  process.env.DB_PATH = dbPath;
  const freshCore = require("../server/core");
  await freshCore.initDb();
  if (previousDbPath === undefined) delete process.env.DB_PATH;
  else process.env.DB_PATH = previousDbPath;
  delete require.cache[corePath];
  return freshCore;
}

async function startIsolatedLauncherServer(options: {
  port: number;
  dbPath: string;
  jobRunTimeoutMs?: number;
}) {
  const env = {
    ...process.env,
    LAUNCHER_PORT: String(options.port),
    DB_PATH: options.dbPath,
    JOB_RUN_TIMEOUT_MS: String(options.jobRunTimeoutMs ?? 1800000),
    AIRFLOW_URL: "http://localhost:9099",
    AIRFLOW_USERNAME: "admin",
    AIRFLOW_PASSWORD: "admin",
    AIRFLOW_TRIGGER_RESCAN: "0",
    MINIO_ENDPOINT: "localhost",
    MINIO_PORT: "9002",
    MINIO_ACCESS_KEY: "minioadmin",
    MINIO_SECRET_KEY: "minioadmin",
    HOST_DAGS_PATH: path.join(__dirname, "mock-dags"),
    DEFAULT_MODEL_NAME: "Chronos-2",
  };
  const script = `
    (async () => {
      const fs = require("fs");
      const path = require("path");
      const { Readable } = require("stream");
      const { boot } = require("./server/boot");
      const core = require("./server/core");
      const buckets = new Map();
      const key = (bucket, objectName) => bucket + "/" + objectName;
      const toBuffer = (data) => Buffer.isBuffer(data) ? Buffer.from(data) : Buffer.from(data || "");
      const fakeMinio = {
        listBuckets: async () => [],
        fPutObject: async (bucket, objectName, filePath) => {
          buckets.set(key(bucket, objectName), fs.readFileSync(filePath));
          return { etag: "fake" };
        },
        putObject: async (bucket, objectName, data) => {
          const buf = toBuffer(data);
          buckets.set(key(bucket, objectName), buf);
          return { etag: "fake" };
        },
        getObject: (bucket, objectName, cb) => {
          const buf = buckets.get(key(bucket, objectName));
          if (!buf) {
            const err = new Error("missing object");
            if (cb) return cb(err);
            throw err;
          }
          const stream = Readable.from([buf]);
          if (cb) return cb(null, stream);
          return stream;
        },
        statObject: async (bucket, objectName) => {
          const buf = buckets.get(key(bucket, objectName));
          if (!buf) throw new Error("missing object");
          return { size: buf.length };
        },
        listObjects: (bucket, prefix) => {
          const items = [];
          for (const [objectKey, buf] of buckets.entries()) {
            if (!objectKey.startsWith(bucket + "/")) continue;
            const objectName = objectKey.slice(bucket.length + 1);
            if (prefix && !objectName.startsWith(prefix)) continue;
            items.push({ name: objectName, size: buf.length });
          }
          return Readable.from(items, { objectMode: true });
        },
        removeObject: async (bucket, objectName) => {
          buckets.delete(key(bucket, objectName));
        },
        fGetObject: async (bucket, objectName, destPath) => {
          const buf = buckets.get(key(bucket, objectName));
          if (!buf) throw new Error("missing object");
          fs.mkdirSync(path.dirname(destPath), { recursive: true });
          fs.writeFileSync(destPath, buf);
        },
      };
      core.__setMinioClientForTests(fakeMinio);
      await boot();
      process.stdout.write("READY\\n");
    })().catch((err) => {
      console.error(err);
      process.exit(1);
    });
  `;
  const proc = spawn(process.execPath, ["-e", script], {
    cwd: path.join(__dirname, ".."),
    env,
    stdio: ["ignore", "pipe", "pipe"],
  });

  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Timed out waiting for server on ${options.port}`)), 30000);
    const handleData = (chunk: Buffer) => {
      if (chunk.toString().includes("READY")) {
        clearTimeout(timer);
        proc.stdout.off("data", handleData);
        proc.stderr.off("data", handleErr);
        resolve();
      }
    };
    const handleErr = (chunk: Buffer) => {
      const text = chunk.toString();
      if (text.trim()) process.stderr.write(text);
    };
    proc.stdout.on("data", handleData);
    proc.stderr.on("data", handleErr);
    proc.once("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`Server exited before ready (${code ?? "unknown"})`));
    });
  });

  await waitForJson(`http://127.0.0.1:${options.port}`, "/api/models", 30000);

  return {
    proc,
    baseUrl: `http://127.0.0.1:${options.port}`,
    async stop() {
      if (proc.exitCode == null && proc.signalCode == null) {
        proc.kill("SIGTERM");
        await new Promise<void>((resolve) => proc.once("exit", () => resolve()));
      }
    },
  };
}

async function waitForJson(baseUrl: string, pathSuffix: string, timeoutMs = 30000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    try {
      const res = await fetch(`${baseUrl}${pathSuffix}`);
      if (res.ok || res.status >= 400) return res;
    } catch (_) {}
    await sleep(200);
  }
  throw new Error(`Timed out waiting for ${pathSuffix}`);
}

async function waitForJobToFinish(baseUrl: string, jobId: number, timeoutMs = 30000) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    const res = await fetch(`${baseUrl}/api/jobs/${jobId}`);
    if (res.ok) {
      const job = await res.json() as Record<string, unknown>;
      if (job.status !== "running") return job;
    }
    await sleep(200);
  }
  throw new Error(`Timed out waiting for job ${jobId}`);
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

from pipelines.m5.m5_etl import load_artifact_bundle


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

test.describe('Chronos zero-shot M5 flow', () => {
  let server: { baseUrl: string; stop: () => Promise<void> };
  let datasetId: number;
  let jobId: number;
  let triggerStatus = 0;
  let triggerBody: Record<string, unknown> = {};
  let dbDir: string;
  let dbPath: string;

  async function isoApi(method: string, suffix: string, body?: unknown) {
    const res = await fetch(`${server.baseUrl}${suffix}`, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    let parsed: unknown = null;
    try { parsed = await res.json(); } catch {}
    return { status: res.status, body: parsed };
  }

  test.beforeAll(async () => {
    dbDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_chronos_db_'));
    dbPath = path.join(dbDir, 'test.db');
    server = await startIsolatedLauncherServer({ port: 5563, dbPath });

    const datasetRes = await fetch(`${server.baseUrl}/api/datasets`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: `__chronos_m5_${Date.now()}`,
        path: path.join(process.cwd(), 'datasets', 'm5_bundle'),
      }),
    });
    expect(datasetRes.status).toBe(201);
    const datasetBody = await datasetRes.json();
    datasetId = datasetBody.id as number;

    // Zero-shot Chronos still needs a working Airflow trigger path. In CI we
    // skip this suite when that dependency is unavailable.
    const triggerRes = await isoApi('POST', `/api/m5/trigger`, {
      datasetId,
      modelType: 'chronos_2',
      conf: {
        mode: 'train',
        model_type: 'chronos_2',
        chronos_model_path: 'amazon/chronos-2',
        chronos_context_days: 84,
        chronos_series_batch_size: 256,
        chronos_device: 'cpu',
      },
      modelName: 'Chronos-2 Zero-Shot',
    });
    triggerStatus = triggerRes.status;
    triggerBody = (triggerRes.body as Record<string, unknown>) || {};
    if (triggerStatus !== 200) {
      test.skip(true, `Chronos zero-shot flow unavailable in this CI environment: ${String(triggerBody.error || triggerStatus)}`);
    }
    jobId = triggerBody.jobId as number;
  });

  test('Chronos zero-shot train and infer branches write prediction artifacts without model.joblib', async () => {
    const script = `
import argparse
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from pipelines.m5 import m5_etl

root = Path(tempfile.mkdtemp(prefix="chronos_zero_shot_"))
work_dir = root / "runs"
work_dir.mkdir(parents=True, exist_ok=True)
models_dir = root / "models"
models_dir.mkdir(parents=True, exist_ok=True)

rows = []
start = pd.Timestamp("2024-01-01")
for series_id in ["A", "B"]:
    for d_int in range(1, 113):
        row = {
            "id": series_id,
            "d": f"d_{d_int}",
            "date": start + pd.Timedelta(days=d_int - 1),
            "sales": float(d_int),
            "d_int": d_int,
        }
        for col in m5_etl.REQUIRED_FEATURES:
            row.setdefault(col, 0)
        rows.append(row)

metadata = {
    "feature_list": None,
    "target_column": "sales",
    "excluded_columns": ["sales", "date", "d", "id"],
    "categorical_columns": [],
}
def prepare_loaded(run_id):
    loaded = work_dir / run_id / "loaded"
    loaded.mkdir(parents=True, exist_ok=True)
    df.to_parquet(loaded / "canonical_m5_training.parquet", index=False)
    meta = dict(metadata)
    meta["feature_list"] = [col for col in df.columns if col not in meta["excluded_columns"]]
    meta["canonical_artifact"] = str(loaded / "canonical_m5_training.parquet")
    (loaded / "canonical_m5_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

df = pd.DataFrame(rows)
prepare_loaded("chronos_train")
prepare_loaded("chronos_infer")

calls = []

class FakePipeline:
    def predict_df(self, frame, prediction_length, quantile_levels, id_column, timestamp_column, target):
        calls.append({
            "columns": list(frame.columns),
            "rows": len(frame),
            "series_count": int(frame[id_column].nunique()),
        })
        out = []
        for series_id in pd.unique(frame[id_column]):
            for step in range(prediction_length):
                out.append({
                    "id": series_id,
                    "predictions": float(step + 1),
                    "0.1": float(step),
                    "0.9": float(step + 2),
                })
        return pd.DataFrame(out)

m5_etl.load_chronos_pipeline = lambda *args, **kwargs: FakePipeline()

def make_args(run_id):
    return argparse.Namespace(
        command="train",
        bundle_dir="",
        work_dir=str(work_dir),
        models_dir=str(models_dir),
        run_id=run_id,
        model_artifact="",
        model_type="chronos_2",
        max_train_rows=0,
        transform_chunk_series=500,
        random_state=42,
        prediction_length=28,
        chronos_model_path="amazon/chronos-2",
        chronos_context_days=84,
        chronos_series_batch_size=256,
        chronos_device="cpu",
        learning_rate=None,
        n_estimators=None,
        num_leaves=None,
        max_depth=None,
    )

m5_etl.train(make_args("chronos_train"))
infer_args = make_args("chronos_infer")
infer_args.command = "infer"
m5_etl.infer(infer_args)

train_artifact = work_dir / "chronos_train" / "artifact"
infer_dir = work_dir / "chronos_infer"
train_predictions = pd.read_csv(train_artifact / "predictions.csv")
infer_predictions = pd.read_csv(infer_dir / "predictions.csv")

result = {
    "context_columns": calls[0]["columns"],
    "context_rows": calls[0]["rows"],
    "context_series_count": calls[0]["series_count"],
    "train_rows": int(len(train_predictions)),
    "infer_rows": int(len(infer_predictions)),
    "train_actual_min": float(train_predictions["actual"].min()),
    "train_actual_max": float(train_predictions["actual"].max()),
    "train_no_model_joblib": not (train_artifact / "model.joblib").exists(),
    "infer_no_model_joblib": not (infer_dir / "model.joblib").exists(),
    "train_forecast_png": (train_artifact / "forecast.png").exists(),
    "infer_forecast_png": (infer_dir / "forecast_inference.png").exists(),
    "train_metadata": json.loads((train_artifact / "metadata.json").read_text(encoding="utf-8")),
}
print(json.dumps(result))
    `;
    const output = runPythonScript(script);
    const result = JSON.parse(output) as Record<string, unknown>;

    expect(result.context_columns).toEqual(['id', 'timestamp', 'target']);
    expect(result.context_rows).toBe(168);
    expect(result.context_series_count).toBe(2);
    expect(result.train_rows).toBe(56);
    expect(result.infer_rows).toBe(56);
    expect(result.train_actual_min).toBe(85);
    expect(result.train_actual_max).toBe(112);
    expect(result.train_no_model_joblib).toBe(true);
    expect(result.infer_no_model_joblib).toBe(true);
    expect(result.train_forecast_png).toBe(true);
    expect(result.infer_forecast_png).toBe(true);
    expect((result.train_metadata as Record<string, unknown>).zero_shot).toBe(true);
    expect((result.train_metadata as Record<string, unknown>).model_type).toBe('chronos_2');
  });

  test('fresh Chronos requests trigger m5_inference without modelId and block save-model', async () => {
    expect(triggerStatus).toBe(200);
    expect(triggerBody.dag_id).toBe('m5_inference');
    expect((triggerBody.conf as Record<string, unknown>).mode).toBe('inference');
    expect((triggerBody.conf as Record<string, unknown>).model_type).toBe('chronos_2');
    expect((triggerBody.conf as Record<string, unknown>).model_name).toBe('Chronos-2 Zero-Shot');

    const job = await waitForJobToFinish(server.baseUrl, jobId, 60000);
    expect(job.status).toBe('done');

    const saveRes = await isoApi('POST', `/api/jobs/${jobId}/save-model`, { name: `Chronos Save ${Date.now()}` });
    expect(saveRes.status).toBe(400);
    expect((saveRes.body as Record<string, unknown>).error).toMatch(/zero-shot/i);
  });

  test('unsupported M5 model types still return 400', async () => {
    const res = await isoApi('POST', `/api/m5/trigger`, {
      datasetId,
      modelType: 'unsupported_model',
      conf: { mode: 'train' },
    });
    expect(res.status).toBe(400);
    expect((res.body as Record<string, unknown>).error).toMatch(/unsupported/i);
  });

  test('predictions.csv artifacts store and serve through job endpoints', async () => {
    expect(jobId).toBeGreaterThan(0);
    const csv = 'id,date,d_int,actual,prediction,p10,p50,p90\nA,2024-03-20,80,10,11,9,11,13\n';
    const uploadRes = await fetch(`${server.baseUrl}/api/jobs/${jobId}/predictions.csv`, {
      method: 'POST',
      headers: { 'Content-Type': 'text/csv' },
      body: csv,
    });
    expect(uploadRes.status).toBe(200);

    const artifactRes = await isoApi('GET', `/api/jobs/${jobId}/forecast-artifacts`);
    expect(artifactRes.status).toBe(200);
    const artifacts = (artifactRes.body as Record<string, unknown>).artifacts as Array<Record<string, unknown>>;
    expect(artifacts.some((a) => a.artifact_kind === 'predictions')).toBe(true);

    const downloadRes = await fetch(`${server.baseUrl}/api/jobs/${jobId}/predictions.csv`);
    expect(downloadRes.status).toBe(200);
    expect(await downloadRes.text()).toContain('prediction');
  });

  test.afterAll(async () => {
    if (server) await server.stop();
    if (dbDir) {
      try { fs.rmSync(dbDir, { recursive: true, force: true }); } catch { /* ok */ }
    }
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

  test('loadModelConfig maps Chronos and Lag-Llama config.json variants to the dedicated wrappers', async () => {
    const cases = [
      {
        model_type: 'chronos_2',
        expectedTrain: 'chronos2_train_wrapper.py',
        expectedRun: 'chronos2_run_wrapper.py',
      },
      {
        model_type: 'lag_llama',
        expectedTrain: 'lag_llama_train_wrapper.py',
        expectedRun: 'lag_llama_run_wrapper.py',
      },
    ];

    for (const testCase of cases) {
      const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `launcher_${testCase.model_type}_`));
      fs.writeFileSync(
        path.join(tmpDir, 'config.json'),
        JSON.stringify({
          name: `Model-${testCase.model_type}`,
          model_type: testCase.model_type,
        }, null, 2),
      );

      const cfg = core.loadModelConfig(tmpDir);
      expect(cfg).toBeTruthy();
      expect(cfg.model_type).toBe(testCase.model_type);
      expect(cfg.train_script).toBe(testCase.expectedTrain);
      expect(cfg.run_script).toBe(testCase.expectedRun);

      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  test('buildSavedModelConfig preserves dedicated wrapper scripts from Chronos and Lag-Llama parents', async () => {
    const cases = [
      {
        modelPath: 'chronos-parent',
        parentCfg: {
          name: 'Chronos Parent',
          model_type: 'chronos_2',
          train_script: 'chronos2_train_wrapper.py',
          run_script: 'chronos2_run_wrapper.py',
          dataset_param: '--dataset',
          model_param: '--model_path',
        },
        expectedTrain: 'chronos2_train_wrapper.py',
        expectedRun: 'chronos2_run_wrapper.py',
      },
      {
        modelPath: 'lag-llama-parent',
        parentCfg: {
          name: 'Lag Llama Parent',
          model_type: 'lag_llama',
          train_script: 'lag_llama_train_wrapper.py',
          run_script: 'lag_llama_run_wrapper.py',
          dataset_param: '--dataset',
          model_param: '--model_path',
        },
        expectedTrain: 'lag_llama_train_wrapper.py',
        expectedRun: 'lag_llama_run_wrapper.py',
      },
    ];

    for (const testCase of cases) {
      const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `launcher_saved_${testCase.modelPath}_`));
      fs.writeFileSync(path.join(tmpDir, 'model.json'), JSON.stringify(testCase.parentCfg, null, 2));

      const cfg = core.buildSavedModelConfig(
        { model_path: tmpDir },
        `saved-${testCase.modelPath}`,
        'model.joblib',
      );

      expect(cfg.train_script).toBe(testCase.expectedTrain);
      expect(cfg.run_script).toBe(testCase.expectedRun);
      expect(cfg.model_param).toBe('--model');

      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  test.afterAll(async () => {
    if (seededId) await cleanupModel(seededId);
    try { fs.rmSync(tempModelDir, { recursive: true }); } catch { /* ok */ }
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// Targeted fixes
// ─────────────────────────────────────────────────────────────────────────────

test.describe('Targeted fixes', () => {
  test('job timeout preserves failed status and error log', async () => {
    const dbDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_timeout_db_'));
    const dbPath = path.join(dbDir, 'test.db');
    const modelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_timeout_model_'));
    const modelName = `timeout_model_${Date.now()}`;
    fs.writeFileSync(path.join(modelDir, 'model.json'), JSON.stringify({
      name: modelName,
      model_type: 'custom',
      train_script: 'train_wrapper.py',
      run_script: 'run_wrapper.py',
      dataset_param: '--dataset',
    }, null, 2));
    fs.writeFileSync(path.join(modelDir, 'train_wrapper.py'), '# stub\n');
    fs.writeFileSync(path.join(modelDir, 'run_wrapper.py'), [
      'import os',
      'import time',
      'from pathlib import Path',
      'out_dir = Path(os.environ["JOB_OUTPUT_DIR"])',
      'out_dir.mkdir(parents=True, exist_ok=True)',
      'print("sleeping", flush=True)',
      'time.sleep(2)',
      'print("done", flush=True)',
      '',
    ].join('\n'));

    const tempCore = await freshCoreForDb(dbPath);
    const modelId = tempCore.dbInsert(
      `INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`,
      [modelName, modelDir, Date.now()]
    );

    const server = await startIsolatedLauncherServer({ port: 5561, dbPath, jobRunTimeoutMs: 500 });
    try {
      const post = async (suffix: string, body: unknown) => {
        const res = await fetch(`${server.baseUrl}${suffix}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        let parsed: unknown = null;
        try { parsed = await res.json(); } catch {}
        return { status: res.status, body: parsed };
      };

      const runRes = await post('/api/run', { modelId });
      expect(runRes.status).toBe(202);
      const jobId = (runRes.body as Record<string, unknown>).jobId as number;
      expect(jobId).toBeTruthy();

      const job = await waitForJobToFinish(server.baseUrl, jobId, 30000);
      expect(job.status).toBe('failed');
      expect(job.fail_reason).toBe('Job timed out');
      expect(job.status).not.toBe('cancelled');

      const logRes = await fetch(`${server.baseUrl}/api/jobs/${jobId}/log`).then((r) => r.json());
      expect(String((logRes as Record<string, unknown>).log || '')).toContain('[ERROR] Job timed out');
    } finally {
      await server.stop();
      fs.rmSync(dbDir, { recursive: true, force: true });
      fs.rmSync(modelDir, { recursive: true, force: true });
    }
  });

  test('Airflow helpers reject unsafe ids and use argv-safe docker calls', async () => {
    const script = `
      (async () => {
        const childProcess = require("child_process");
        const calls = [];
        childProcess.execFile = (command, args, options, callback) => {
          calls.push({ command, args, timeout: options?.timeout });
          callback(null, "", "");
        };
        global.fetch = async (url, options = {}) => {
          calls.push({ fetchUrl: String(url), method: options.method || "GET" });
          return {
            ok: false,
            status: 404,
            text: async () => "not found",
          };
        };
        process.env.AIRFLOW_TRIGGER_RESCAN = "1";
        process.env.AIRFLOW_SCHEDULER_CONTAINER = "safe-container";
        const airflow = require("./server/services/airflow").createAirflowService();
        const validDagIds = ["launcher_pipeline", "m5_inference", "dag.foo-1"].map((id) => airflow.assertSafeDagId(id));
        await airflow.triggerAirflowDagRescan("launcher_pipeline");
        let unsafeContainerError = null;
        process.env.AIRFLOW_SCHEDULER_CONTAINER = "abc;touch /tmp/x";
        try {
          await airflow.triggerAirflowDagRescan("launcher_pipeline");
        } catch (err) {
          unsafeContainerError = err.message;
        }
        process.env.AIRFLOW_SCHEDULER_CONTAINER = "safe-container";
        let unsafeDagError = null;
        try {
          await airflow.deleteDagFromAirflow("abc;touch /tmp/x");
        } catch (err) {
          unsafeDagError = err.message;
        }
        await airflow.deleteDagFromAirflow("launcher_pipeline");
        console.log(JSON.stringify({ calls, validDagIds, unsafeContainerError, unsafeDagError }));
        process.exit(0);
      })().catch((err) => {
        console.error(err);
        process.exit(1);
      });
    `;
    const output = runNodeScript(script);
    const result = JSON.parse(output) as {
      calls: Array<Record<string, unknown>>;
      validDagIds: string[];
      unsafeContainerError: string | null;
      unsafeDagError: string | null;
    };

    expect(result.validDagIds).toEqual(['launcher_pipeline', 'm5_inference', 'dag.foo-1']);
    expect(result.unsafeContainerError).toMatch(/Invalid Airflow scheduler container/);
    expect(result.unsafeDagError).toMatch(/Invalid DAG id/);
    expect(result.calls.some((call) => (call.command as string) === 'docker' && JSON.stringify(call.args) === JSON.stringify(['exec', 'safe-container', 'airflow', 'dags', 'reserialize']))).toBe(true);
    expect(result.calls.some((call) => (call.command as string) === 'docker' && JSON.stringify(call.args) === JSON.stringify(['exec', 'safe-container', 'airflow', 'dags', 'delete', 'launcher_pipeline', '--yes']))).toBe(true);
    expect(result.calls.some((call) => String(call.fetchUrl || '').includes('/dags/launcher_pipeline'))).toBe(true);
    expect(result.calls.some((call) => String(call.fetchUrl || '').includes('abc;touch /tmp/x'))).toBe(false);
  });

  test('publish persists WAPE metrics and legacy accuracy', async () => {
    const dbDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_publish_db_'));
    const dbPath = path.join(dbDir, 'test.db');
    const modelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_publish_model_'));
    const legacyModelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'launcher_publish_legacy_'));
    const modelName = `publish_model_${Date.now()}`;
    const jobId = 424242;
    const legacyJobId = 424243;
    fs.writeFileSync(path.join(modelDir, 'model.json'), JSON.stringify({
      name: modelName,
      model_type: 'custom',
      train_script: 'train_wrapper.py',
      run_script: 'run_wrapper.py',
      dataset_param: '--dataset',
    }, null, 2));
    fs.writeFileSync(path.join(modelDir, 'README.md'), '# publish fixture\n');
    const legacyModelName = `${modelName}_legacy`;
    fs.writeFileSync(path.join(legacyModelDir, 'model.json'), JSON.stringify({
      name: legacyModelName,
      model_type: 'custom',
      train_script: 'train_wrapper.py',
      run_script: 'run_wrapper.py',
      dataset_param: '--dataset',
    }, null, 2));

    const tempCore = await freshCoreForDb(dbPath);
    const modelId = tempCore.dbInsert(
      `INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`,
      [modelName, modelDir, Date.now()]
    );
    tempCore.dbInsert(
      `INSERT INTO accuracy (model_name, dataset_name, smape, wape, rmse, accuracypercentage, job_id, train_job_id, recorded_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [modelName, 'dataset_a', 22.5, 0.1234, 9.1, null, jobId, null, Date.now()]
    );
    const legacyModelId = tempCore.dbInsert(
      `INSERT INTO models (name, path, created_at) VALUES (?, ?, ?)`,
      [legacyModelName, legacyModelDir, Date.now()]
    );
    tempCore.dbInsert(
      `INSERT INTO accuracy (model_name, dataset_name, smape, wape, rmse, accuracypercentage, job_id, train_job_id, recorded_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [legacyModelName, 'dataset_b', null, null, null, 77.7, legacyJobId, null, Date.now()]
    );

    const server = await startIsolatedLauncherServer({ port: 5562, dbPath });
    try {
      const post = async (suffix: string, body: unknown) => {
        const res = await fetch(`${server.baseUrl}${suffix}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        });
        let parsed: unknown = null;
        try { parsed = await res.json(); } catch {}
        return { status: res.status, body: parsed };
      };
      const getJson = async (suffix: string) => {
        const res = await fetch(`${server.baseUrl}${suffix}`);
        return { status: res.status, body: await res.json() };
      };

      const publish = await post(`/api/models/${modelId}/publish`, { jobId, notes: 'wape fixture' });
      expect(publish.status).toBe(200);
      expect(publish.body).toMatchObject({ ok: true, wape: 0.1234, smape: 22.5, rmse: 9.1, accuracy: null });

      const versions = await getJson(`/api/models/${modelId}/versions`);
      expect(versions.status).toBe(200);
      const versionRow = ((versions.body as Record<string, unknown>).versions as Array<Record<string, unknown>>)[0];
      expect(versionRow).toMatchObject({ wape: 0.1234, smape: 22.5, rmse: 9.1, accuracy: null });
      expect(Array.isArray(versionRow.files)).toBe(true);

      const legacyPublish = await post(`/api/models/${legacyModelId}/publish`, { jobId: legacyJobId, notes: 'legacy fixture' });
      expect(legacyPublish.status).toBe(200);
      expect(legacyPublish.body).toMatchObject({ ok: true, wape: null, accuracy: 77.7 });
      const legacyVersions = await getJson(`/api/models/${legacyModelId}/versions`);
      const legacyRow = ((legacyVersions.body as Record<string, unknown>).versions as Array<Record<string, unknown>>)[0];
      expect(legacyRow).toMatchObject({ wape: null, accuracy: 77.7 });
    } finally {
      await server.stop();
      fs.rmSync(dbDir, { recursive: true, force: true });
      fs.rmSync(modelDir, { recursive: true, force: true });
      fs.rmSync(legacyModelDir, { recursive: true, force: true });
    }
  });

  test('file inspection endpoints enforce allowed roots', async () => {
    const modelDir = fs.mkdtempSync(path.join(os.tmpdir(), 'model-safe-'));
    const siblingDir = `${modelDir}-sibling`;
    fs.mkdirSync(siblingDir, { recursive: true });
    fs.writeFileSync(path.join(modelDir, 'model.json'), JSON.stringify({
      name: 'safe_inspection_model',
      model_type: 'custom',
      train_script: 'train_wrapper.py',
      run_script: 'run_wrapper.py',
      dataset_param: '--dataset',
    }, null, 2));
    fs.writeFileSync(path.join(modelDir, 'train_wrapper.py'), '# stub\n');
    fs.writeFileSync(path.join(modelDir, 'run_wrapper.py'), '# stub\n');
    fs.writeFileSync(path.join(modelDir, 'README.md'), 'authorized model readme');
    fs.writeFileSync(path.join(modelDir, 'weights.bin'), 'x');
    fs.writeFileSync(path.join(siblingDir, 'README.md'), 'unauthorized model readme');
    fs.writeFileSync(path.join(siblingDir, 'other.txt'), 'x');

    const modelName = `safe_inspection_${Date.now()}`;
    const createModel = await post('/api/models', { name: modelName, path: modelDir });
    expect(createModel.status).toBe(201);
    const modelId = (createModel.body as Record<string, unknown>).id as number;

    const modelFiles = await get(`/api/model-files?modelPath=${encodeURIComponent(modelDir)}`);
    expect(modelFiles.status).toBe(200);
    expect((modelFiles.body as Record<string, unknown>).files).toEqual([
      'README.md',
      'model.json',
      'run_wrapper.py',
      'train_wrapper.py',
      'weights.bin',
    ]);

    const modelReadme = await get(`/api/model-readme?modelPath=${encodeURIComponent(modelDir)}`);
    expect(modelReadme.status).toBe(200);
    expect((modelReadme.body as Record<string, unknown>).readme).toContain('authorized model readme');

    const siblingReadme = await get(`/api/model-readme?modelPath=${encodeURIComponent(siblingDir)}`);
    expect(siblingReadme.status).toBe(403);

    const modelSibling = await get(`/api/model-files?modelPath=${encodeURIComponent(siblingDir)}`);
    expect(modelSibling.status).toBe(403);

    const modelEtc = await get('/api/model-files?modelPath=/etc');
    expect(modelEtc.status).toBe(403);

    const missingOutside = await get(`/api/model-files?modelPath=${encodeURIComponent(path.join(os.tmpdir(), `missing_${Date.now()}`))}`);
    expect(missingOutside.status).toBe(200);
    expect((missingOutside.body as Record<string, unknown>).error).toMatch(/Path not found/);

    const datasetDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dataset-safe-'));
    fs.writeFileSync(path.join(datasetDir, 'series.csv'), 'a,b\n1,2\n');
    fs.writeFileSync(path.join(datasetDir, 'notes.txt'), 'dataset note');
    const datasetName = `safe_dataset_${Date.now()}`;
    const createDataset = await post('/api/datasets', { name: datasetName, path: datasetDir });
    expect(createDataset.status).toBe(201);
    const datasetId = (createDataset.body as Record<string, unknown>).id as number;

    const datasetFiles = await get(`/api/dataset-files?path=${encodeURIComponent(datasetDir)}`);
    expect(datasetFiles.status).toBe(200);
    expect((datasetFiles.body as Record<string, unknown>).files).toEqual(['notes.txt', 'series.csv']);

    const outsideDataset = await get(`/api/dataset-files?path=${encodeURIComponent(siblingDir)}`);
    expect(outsideDataset.status).toBe(403);

    const missingDataset = await get(`/api/dataset-files?path=${encodeURIComponent(path.join(os.tmpdir(), `missing_dataset_${Date.now()}`))}`);
    expect(missingDataset.status).toBe(200);
    expect((missingDataset.body as Record<string, unknown>).error).toMatch(/Path not found/);

    await del(`/api/models/${modelId}`);
    await del(`/api/datasets/${datasetId}`);
    fs.rmSync(modelDir, { recursive: true, force: true });
    fs.rmSync(siblingDir, { recursive: true, force: true });
    fs.rmSync(datasetDir, { recursive: true, force: true });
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
    expect((unsavedDetail.body as Record<string, unknown>).display_model_name).toBe(`LightGBM_${jobId}`);

    const unsavedList = await get('/api/jobs');
    expect(unsavedList.status).toBe(200);
    const jobs = (unsavedList.body as Record<string, unknown>).jobs as Array<Record<string, unknown>>;
    const jobRow = jobs.find(row => row.id === jobId);
    expect(jobRow?.display_model_name).toBe(`LightGBM_${jobId}`);

    const saveName = `Saved Friendly ${Date.now()}`;
    const saveRes = await post(`/api/jobs/${jobId}/save-model`, { name: saveName });
    expect(saveRes.status).toBe(201);
    const savedModelFromSave = (saveRes.body as Record<string, unknown>).model as Record<string, unknown>;
    savedModelId = savedModelFromSave.id as number;
    savedDisplayName = savedModelFromSave.name as string;
    expect(savedDisplayName).toBe(`${saveName}_${jobId}`);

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
    expect((savedDetail.body as Record<string, unknown>).display_model_name).toBe(savedDisplayName);

    const savedList = await get('/api/jobs');
    expect(savedList.status).toBe(200);
    const savedJobs = (savedList.body as Record<string, unknown>).jobs as Array<Record<string, unknown>>;
    const savedJobRow = savedJobs.find(row => row.id === jobId);
    expect(savedJobRow?.display_model_name).toBe(savedDisplayName);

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
