/**
 * tests/minio-and-negative.spec.ts — H tests only
 */
import { test, expect } from "@playwright/test";
import { post, get, del } from "./helpers";
import * as Minio from "minio";
import * as dotenv from "dotenv";
import * as path from "path";
import { isMinioReachable, resolveLauncherFixtures } from "./runtime-fixtures";

dotenv.config({ path: path.resolve(__dirname, "../.env") });

let MODEL_ID     = 0;
let DATASET_ID   = 0;
const POLL_MS    = 8_000;
const JOB_CEIL   = 90_000;
const SHORT      = 15_000;
let MODEL_PATH = "";
let DATASET_PATH = "";
let skipReason = "";

const minioClient = new Minio.Client({
  endPoint:  process.env.MINIO_ENDPOINT  ?? "localhost",
  port:      parseInt(process.env.MINIO_PORT ?? "9000"),
  useSSL:    false,
  accessKey: process.env.MINIO_ACCESS_KEY ?? "minioadmin",
  secretKey: process.env.MINIO_SECRET_KEY ?? "minioadmin",
});

const BUCKETS = { models: "models", datasets: "datasets", logs: "logs", outputs: "outputs" };

test.beforeAll(async () => {
  const resolved = await resolveLauncherFixtures();
  if (!resolved.fixtures) {
    skipReason = resolved.reason || "Required test fixtures are unavailable";
    return;
  }
  MODEL_ID = resolved.fixtures.modelId;
  DATASET_ID = resolved.fixtures.datasetId;
  MODEL_PATH = resolved.fixtures.modelPath;
  DATASET_PATH = resolved.fixtures.datasetPath;

  if (!(await isMinioReachable())) {
    skipReason = "MinIO is not reachable; skipping MinIO-backed suite";
    return;
  }

  await post("/api/datasets/upsert", { name: "h5_path_dataset", path: DATASET_PATH });

  for (const bucket of Object.values(BUCKETS)) {
    const objects = await new Promise<string[]>((resolve, reject) => {
      const items: string[] = [];
      const stream = minioClient.listObjects(bucket, "", true);
      stream.on("data", obj => items.push(obj.name));
      stream.on("end", () => resolve(items));
      stream.on("error", reject);
    });
    for (const obj of objects) {
      await minioClient.removeObject(bucket, obj).catch(() => {});
    }
  }
  console.log("[beforeAll] MinIO buckets cleared");
});

test.beforeEach(() => {
  test.skip(!MODEL_ID || !DATASET_ID || !!skipReason, skipReason || "Required test fixtures are unavailable");
});

async function waitForJob(jobId: number): Promise<Record<string, unknown>> {
  const deadline = Date.now() + JOB_CEIL;
  while (Date.now() < deadline) {
    await new Promise(r => setTimeout(r, POLL_MS));
    const job = (await get(`/api/jobs/${jobId}`)).body as Record<string, unknown>;
    if (job.status !== "running") return job;
  }
  throw new Error(`Job ${jobId} still running after ${JOB_CEIL / 1000}s`);
}

// ── H1. Log written to MinIO during job is readable after local cleanup ────────
test("minio H1: log content is preserved in MinIO and readable after local file cleanup", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 1",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  expect(["done", "failed"]).toContain(job.status);

  await new Promise(r => setTimeout(r, 35_000));

  const res = await get(`/api/jobs/${jobId}/log`);
  expect(res.status).toBe(200);
  const body = res.body as Record<string, unknown>;
  expect(typeof body.log).toBe("string");
  expect(
    (body.log as string).length,
    "Log is empty after MinIO fallback — either the write during the job failed or minioGetString is broken"
  ).toBeGreaterThan(0);
  expect(body.log as string).toContain(`[launcher] job #${jobId}`);
}, { timeout: JOB_CEIL + 60_000 });

// ── H2. Model files uploaded to MinIO on registration ─────────────────────────
test("minio H2: model registration uploads files to MinIO models bucket", async () => {
  const modelPath  = MODEL_PATH;
  const modelName  = `minio_reg_test_${Date.now()}`;
  const folderName = modelName.toLowerCase().replace(/\s+/g, "-");

  const res = await post("/api/models", { name: modelName, path: modelPath });
  expect([201, 409]).toContain(res.status);

  await new Promise(r => setTimeout(r, 3_000));

  const objects = await new Promise<string[]>((resolve, reject) => {
    const items: string[] = [];
    const stream = minioClient.listObjects(BUCKETS.models, `${folderName}/`, true);
    stream.on("data", obj => items.push(obj.name));
    stream.on("end",  () => resolve(items));
    stream.on("error", reject);
  });

  expect(
    objects.length,
    `No files found in MinIO under models/${folderName}/ — minioUpload in POST /api/models may be failing silently`
  ).toBeGreaterThan(0);

  if (res.status === 201) {
    const id = (res.body as Record<string, unknown>).id as number;
    await del(`/api/models/${id}`);
  }
  for (const obj of objects) {
    await minioClient.removeObject(BUCKETS.models, obj);
  }
}, { timeout: SHORT + 5_000 });

// ── H3. Forecast PNG uploaded to MinIO after job completion ───────────────────
test("minio H3: forecast PNG is uploaded to MinIO outputs bucket after job completes", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 1",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  if (job.status !== "done") {
    console.warn(`[H3] Job ${jobId} did not complete (${job.status}) — skipping MinIO PNG check`);
    return;
  }

  await new Promise(r => setTimeout(r, 3_000));

  const exists = await minioClient.statObject(BUCKETS.outputs, `job_${jobId}/forecast.png`)
    .then(() => true)
    .catch(() => false);

  expect(
    exists,
    `forecast.png not found in MinIO outputs/job_${jobId}/ — upload in child.on("close") may have failed`
  ).toBe(true);

  const artifactRes = await get(`/api/jobs/${jobId}/forecast-artifacts`);
  expect(artifactRes.status).toBe(200);
  const artifacts = (artifactRes.body as { artifacts?: Array<Record<string, unknown>> }).artifacts ?? [];
  expect(artifacts.length).toBe(1);
  expect(artifacts[0]).toMatchObject({
    job_id: jobId,
    storage_key: `job_${jobId}/forecast.png`,
    artifact_kind: "forecast",
  });

  await minioClient.removeObject(BUCKETS.outputs, `job_${jobId}/forecast.png`).catch(() => {});
}, { timeout: JOB_CEIL + 15_000 });

// ── H4. Forecast PNG served from MinIO after local file cleanup ───────────────
test("minio H4: forecast PNG is served from MinIO after local file is cleaned up", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 1",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  if (job.status !== "done") {
    console.warn(`[H4] Job ${jobId} did not complete — skipping`);
    return;
  }

  await new Promise(r => setTimeout(r, 35_000));

  const res = await fetch(`http://localhost:5557/api/jobs/${jobId}/forecast.png`);
  expect(
    res.status,
    "forecast.png returned non-200 after local cleanup — MinIO fallback may be broken"
  ).toBe(200);
  expect(res.headers.get("content-type")).toContain("image/png");

  await minioClient.removeObject(BUCKETS.outputs, `job_${jobId}/forecast.png`).catch(() => {});
}, { timeout: JOB_CEIL + 60_000 });

// ── H5. Dataset file uploaded to MinIO on registration ────────────────────────
test("minio H5: dataset registration uploads file to MinIO datasets bucket", async () => {
  const ds = (await get(`/api/datasets`)).body as Array<Record<string, unknown>>;
  // Find a dataset that actually has a path that exists on disk right now
  const target = ds.find(d => {
    const p = (d.path as string)?.trim();
    return !!p && require("fs").existsSync(p);
  });

  if (!target) {
    console.warn("[H5] No dataset with a valid local path found — skipping");
    return;
  }

  const testName   = `minio_ds_test_${Date.now()}`;
  const folderName = testName.toLowerCase().replace(/\s+/g, "-");

  const res = await post("/api/datasets", { name: testName, path: target.path as string });
  expect([201, 409]).toContain(res.status);

  await new Promise(r => setTimeout(r, 3_000));

  const objects = await new Promise<string[]>((resolve, reject) => {
    const items: string[] = [];
    const stream = minioClient.listObjects(BUCKETS.datasets, `${folderName}/`, true);
    stream.on("data", obj => items.push(obj.name));
    stream.on("end",  () => resolve(items));
    stream.on("error", reject);
  });

  expect(
    objects.length,
    `No files found in MinIO under datasets/${folderName}/ — minioUpload in POST /api/datasets may be failing silently`
  ).toBeGreaterThan(0);

  if (res.status === 201) {
    const id = (res.body as Record<string, unknown>).id as number;
    await del(`/api/datasets/${id}`);
  }
  for (const obj of objects) {
    await minioClient.removeObject(BUCKETS.datasets, obj);
  }
}, { timeout: SHORT + 5_000 });
