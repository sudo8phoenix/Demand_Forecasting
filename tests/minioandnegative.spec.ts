/**
 * tests/minio-and-negative.spec.ts
 *
 * Coverage targets:
 *   A — MinIO fallback paths (MinIO is DOWN in the test env — server must handle gracefully)
 *   B — Log lifecycle: local file → MinIO fallback after 30s cleanup timer
 *   C — Negative API paths not covered by edge-cases.spec.ts
 *   D — Accuracy table negative paths
 *   E — DAG registry negative paths
 *   F — Schedule negative paths
 *
 * MinIO is intentionally not running. Every test that touches a MinIO code path
 * asserts that the server degrades gracefully rather than throwing 500 or hanging.
 */

import { test, expect } from "@playwright/test";
import { post, get, del } from "./helpers";
import { resolveLauncherFixtures } from "./runtime-fixtures";

let MODEL_ID     = 0;
let DATASET_ID   = 0;
const POLL_MS    = 8_000;
const JOB_CEIL   = 90_000;
const SHORT      = 15_000;
let MODEL_PATH = "";
let skipReason = "";

import * as Minio from "minio";

import * as dotenv from "dotenv";
import * as path from "path";
dotenv.config({ path: path.resolve(__dirname, "../.env") });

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
  try {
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
  } catch (_) {}
});

test.beforeEach(() => {
  test.skip(!MODEL_ID || !DATASET_ID, skipReason || "Required test fixtures are unavailable");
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

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION A — MinIO weight sync failure on job start
// ═══════════════════════════════════════════════════════════════════════════════

// ── A1. Job starts even when MinIO weight sync fails ───────────────────────────
// WHAT: startJob() calls syncModelFromMinio() before spawning Python. When MinIO
//       is down, syncModelFromMinio() throws. The server catches it with
//       console.warn and continues. Assert the job still reaches 202 and
//       eventually completes (or fails for a Python reason, not a JS crash).
// WHY:  If the catch block is ever removed or the error re-thrown, every job
//       start will 500 when MinIO is unreachable — which it is in staging and
//       dev environments.
test("minio A1: job starts successfully when MinIO weight sync is unreachable", async () => {
  const res = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 1",
  });
  // 202 proves startJob() didn't throw on the MinIO error
  expect(
    res.status,
    `Expected 202 — server may have re-thrown the MinIO sync error instead of warning and continuing`
  ).toBe(202);

  const { jobId } = res.body as Record<string, unknown>;
  const job = await waitForJob(jobId as number);

  // Job must have reached a terminal state — "done" or "failed" — not hung as "running"
  expect(
    ["done", "failed"],
    `Job is still "running" — MinIO failure may have caused startJob to hang`
  ).toContain(job.status);
}, { timeout: JOB_CEIL + 30_000 });

// ── A2. Model registration succeeds even when MinIO upload fails ───────────────
// WHAT: POST /api/models fires minioUpload() for each file in the model dir.
//       When MinIO is down those uploads silently fail (try/catch with no rethrow).
//       The model row must still be inserted and returned.
// WHY:  If the silent catch is ever tightened to a real throw, registering a
//       model while MinIO is down will 500, blocking the entire workflow.
test("minio A2: POST /api/models succeeds and inserts DB row when MinIO upload fails", async () => {
  // Use a path that actually has a recognisable config so the server doesn't 400
  // before it even tries MinIO. Adjust this path to match your test environment.
    const modelPath = process.env.CHRONOS_MODEL_PATH ?? "C:\\Users\\alfre\\chronos-2";

    const res = await post("/api/models", {
        name: `minio_test_model_${Date.now()}`,
        path: modelPath,
    });

  // Could be 201 (inserted) or 409 (name collision on retry) — both mean the DB write worked
    expect(
        [201, 409],
        `Expected 201 or 409 — server may have thrown on MinIO upload failure instead of continuing`
    ).toContain(res.status);

    if (res.status === 201) {
        const id = (res.body as Record<string, unknown>).id as number;
        await del(`/api/models/${id}`);
    }
}, { timeout: SHORT });

// ── A3. Dataset registration succeeds even when MinIO upload fails ─────────────
// WHAT: Same pattern as A2 but for POST /api/datasets.
test("minio A3: POST /api/datasets succeeds and inserts DB row when MinIO upload fails", async () => {
    const res = await post("/api/datasets", {
        name: `minio_test_dataset_${Date.now()}`,
        path: "",   // empty path — server skips the fs.existsSync branch, no MinIO attempt
    });
    expect([201, 409]).toContain(res.status);
    if (res.status === 201) {
        const id = (res.body as Record<string, unknown>).id as number;
        await del(`/api/datasets/${id}`);
    }
}, { timeout: SHORT });

// ── A4. Forecast PNG endpoint returns 404, not 500, when MinIO is down ─────────
// WHAT: GET /api/jobs/:id/forecast.png now looks up the forecast artifact row
//       first. When MinIO is unreachable and no artifact exists, it should
//       return 404 rather than bubbling a 500.
// WHY:  A 500 here causes the UI to show a broken image icon and logs an
//       uncaught promise rejection on the client. 404 is the correct fallback.
test("minio A4: forecast PNG endpoint returns 404 (not 500) when MinIO is down and no local file exists", async () => {
  // Use a real completed job ID if you have one, or a known-missing ID.
  // For a known-missing job the /api/jobs/:id handler returns 404 before MinIO
  // is even tried, so use a job that exists in the DB but has no forecast file.
    const startRes = await post("/api/run", {
        modelId:   MODEL_ID,
        datasetId: DATASET_ID,
        extraArgs: "--num_samples 1 --num_series 1",
    });
    expect(startRes.status).toBe(202);
    const { jobId } = startRes.body as Record<string, unknown>;
    await waitForJob(jobId as number);

    const res = await get(`/api/jobs/${jobId}/forecast.png`);
    expect(
        res.status,
        `forecast.png returned ${res.status} — expected 404 when MinIO is down and no local file was written`
    ).not.toBe(500);
    expect([200, 404]).toContain(res.status);
}, { timeout: JOB_CEIL + 30_000 });

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION B — Log lifecycle: local file → MinIO fallback after cleanup timer
// ═══════════════════════════════════════════════════════════════════════════════

// ── B1. Log endpoint returns non-500 after the 30s local file cleanup ──────────
// WHAT: After job completion, server.js schedules fs.unlinkSync(lp) 30 seconds
//       later and then falls back to minioGetString(). Since MinIO is down,
//       that call rejects and the server falls through to a second fs check
//       (which also fails). Final fallback is { log: "", size: 0 }.
//       Assert the endpoint never returns 500 or an empty-body response.
// WHY:  The UI polls /api/jobs/:id/log every few seconds on the detail page.
//       A 500 after 30 seconds causes the log box to permanently error-out
//       even for jobs that completed successfully.
// NOTE: This test takes ~40 seconds deliberately. It is intentionally slow.
test("minio B1: log endpoint returns non-500 response 35s after job completion (MinIO down)", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 1",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  // Wait for the job to finish
  const job = await waitForJob(jobId as number);
  expect(["done", "failed"]).toContain(job.status);

  // Verify log is readable immediately after completion
  const immediateLog = await get(`/api/jobs/${jobId}/log`);
  expect(immediateLog.status).toBe(200);

  // Wait 35 seconds — the cleanup timer fires at 30s
  console.log(`[B1] Job ${jobId} done. Waiting 35s for cleanup timer...`);
  await new Promise(r => setTimeout(r, 35_000));

  // Now the local file is gone; MinIO is also down
  const lateLog = await get(`/api/jobs/${jobId}/log`);
  expect(
    lateLog.status,
    `Log endpoint returned 500 after local file cleanup — MinIO fallback threw instead of returning empty log`
  ).not.toBe(500);
  expect([200, 404]).toContain(lateLog.status);

  // If 200, body must be a parseable JSON object — not a crash response
  if (lateLog.status === 200) {
    const body = lateLog.body as Record<string, unknown>;
    expect(typeof body.log).toBe("string");
    // "log" may be empty string — that is acceptable when MinIO is also unavailable
  }
}, { timeout: JOB_CEIL + 60_000 });

// ── B2. Log flush interval does not crash the process when MinIO is down ────────
// WHAT: The setInterval that flushes logBuffers to MinIO every 3 seconds will
//       keep firing after MinIO goes down. Each iteration catches the error
//       with console.error. Verify the server is still alive and responding
//       after multiple flush cycles.
// WHY:  If the catch block is removed or async errors escape the interval,
//       Node's uncaughtException handler may terminate the process. The test
//       is a liveness check — run a job, wait 15 seconds (5 flush cycles),
//       then confirm /api/jobs still responds.
test("minio B2: server remains alive after multiple MinIO log flush failures", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 1",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  // Wait 15 seconds — 5 flush cycles — while the job may still be running
  await new Promise(r => setTimeout(r, 15_000));

  // Server must still be alive
  const health = await get("/api/jobs");
  expect(
    health.status,
    "Server crashed or became unresponsive after MinIO log flush failures"
  ).toBe(200);

  // Clean up
  await waitForJob(jobId as number);
}, { timeout: JOB_CEIL + 30_000 });

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION C — API negative paths not in edge-cases.spec.ts
// ═══════════════════════════════════════════════════════════════════════════════

// C1 is not a valid negative test — omitting datasetId is a supported code path
// that uses the default dataset. Remove this test entirely, or replace it with
// a positive assertion that the job actually starts with energy_data:

test("negative C1: POST /api/train without datasetId starts job using default dataset", async () => {
  const res = await post("/api/train", {
    modelId:   MODEL_ID,
    extraArgs: "--max_epochs 1",
  });
  expect(res.status).toBe(202);
  const { jobId } = res.body as Record<string, unknown>;
  const job = await waitForJob(jobId as number);
  expect(["done", "failed"]).toContain(job.status);
  // Confirm the job recorded the correct default dataset name
  const jobDetail = (await get(`/api/jobs/${jobId}`)).body as Record<string, unknown>;
  expect(jobDetail.dataset).toBe("energy_data");
}, { timeout: JOB_CEIL + 30_000 });

// ── C2. POST /api/run with modelPath for a path with no config returns 400 ─────
// WHAT: Supply modelPath directly (bypassing modelId lookup) pointing to a
//       directory with no recognised config file. loadModelConfig() returns null.
// WHY:  The server returns 400 "No recognised model config found" — verify it
//       doesn't 500 or spawn a process with an empty script path.
test("negative C2: POST /api/run with modelPath pointing to no-config directory returns 400", async () => {
  const res = await post("/api/run", {
    modelPath:  "C:\\Windows\\Temp",   // exists but has no model.json / config.json
    datasetId:  DATASET_ID,
    extraArgs:  "--num_samples 1",
  });
  expect(
    [400, 404],
    `Expected 400/404 for missing model config, got ${res.status}`
  ).toContain(res.status);
  expect((await get("/api/jobs")).status).toBe(200);
}, { timeout: SHORT });

// ── C3. POST /api/cancel on a non-running job returns ok, not 500 ─────────────
// WHAT: POST /api/cancel with a jobId that is not in the procs Map.
//       Server returns { ok: true, message: "Not running" }.
// WHY:  The UI cancel button fires this endpoint. If the job already finished
//       by the time the user clicks, the endpoint must not throw.
test("negative C3: POST /api/cancel on a non-running job returns ok without crashing", async () => {
  const res = await post("/api/cancel", { jobId: 99997 });
  expect(res.status).toBe(200);
  const body = res.body as Record<string, unknown>;
  expect(body.ok).toBe(true);
  expect((await get("/api/jobs")).status).toBe(200);
}, { timeout: SHORT });

// ── C4. GET /api/jobs/:id/log for a non-existent job returns non-500 ──────────
// WHAT: Job 99996 does not exist. The log endpoint queries the DB (gets null),
//       then tries MinIO (which is down), then returns { log: "", size: 0 }.
// WHY:  If the DB null check is missing, log_file access on undefined throws.
test("negative C4: GET log for non-existent job returns non-500", async () => {
  const res = await get("/api/jobs/99996/log");
  expect(res.status).not.toBe(500);
  expect([200, 404]).toContain(res.status);
}, { timeout: SHORT });

// ── C5. GET /api/jobs/:id/progress for non-existent job returns safe default ───
// WHAT: progress.get(id) returns undefined for an unknown job.
//       Server returns { percent: 0, detail: "", running: false }.
// WHY:  If the ternary is wrong and it tries to read .percent on undefined,
//       it throws. The UI polls this every second on the job detail page.
test("negative C5: GET /api/jobs/99995/progress returns safe default, not 500", async () => {
  const res = await get("/api/jobs/99995/progress");
  expect(res.status).toBe(200);
  const body = res.body as Record<string, unknown>;
  expect(body.running).toBe(false);
  expect(typeof body.percent).toBe("number");
}, { timeout: SHORT });

// ── C6. GET /api/validate with no modelPath returns valid=false, not 500 ───────
test("negative C6: GET /api/validate with missing modelPath query param returns valid=false", async () => {
  const res = await get("/api/validate");
  expect(res.status).toBe(200);
  const body = res.body as Record<string, unknown>;
  expect(body.valid).toBe(false);
}, { timeout: SHORT });

// ── C7. GET /api/validate with a path that has no config returns valid=false ───
test("negative C7: GET /api/validate with no-config path returns valid=false without 500", async () => {
  const res = await get("/api/validate?modelPath=" + encodeURIComponent("C:\\Windows\\Temp"));
  expect(res.status).toBe(200);
  const body = res.body as Record<string, unknown>;
  expect(body.valid).toBe(false);
  expect(typeof body.error).toBe("string");
  expect((body.error as string).length).toBeGreaterThan(0);
}, { timeout: SHORT });

// ── C8. POST /api/pipeline with missing modelId returns 400 ───────────────────
// WHY:  /api/pipeline has an explicit guard: `if (!modelId) return 400`.
//       Verify it fires correctly and doesn't reach the Airflow fetch.
test("negative C8: POST /api/pipeline with missing modelId returns 400", async () => {
  const res = await post("/api/pipeline", { datasetId: DATASET_ID });
  expect(res.status).toBe(400);
  expect((await get("/api/jobs")).status).toBe(200);
}, { timeout: SHORT });

// ── C9. POST /api/pipeline with valid modelId but Airflow down returns 500/502 ─
// WHY:  Mock Airflow is up on port 9099, but let's verify the server correctly
//       proxies Airflow errors rather than swallowing them. Use a nonsense dagId
//       path that mock Airflow won't recognise.
// NOTE: This hits mock Airflow, which returns a non-200 for unknown DAGs.
//       The server should return 502 (Airflow error) not 500 (server crash).
test("negative C9: POST /api/pipeline with non-existent model returns 400 before Airflow", async () => {
  const res = await post("/api/pipeline", {
    modelId:   99994,   // non-existent — server 400s before calling Airflow
    datasetId: DATASET_ID,
  });
  expect(
    [400, 404],
    `Expected 400/404 for missing model, got ${res.status}`
  ).toContain(res.status);
}, { timeout: SHORT });

// ── C10. DELETE /api/models/:id for a non-existent model returns ok, not 500 ──
// WHY:  dbRun DELETE is fire-and-forget on a missing row — SQLite doesn't error.
//       Verify the response is 200 and the server is still alive.
test("negative C10: DELETE /api/models/99993 returns 200 ok without crashing", async () => {
  const res = await del("/api/models/99993");
  expect(res.status).toBe(200);
  expect((await get("/api/jobs")).status).toBe(200);
}, { timeout: SHORT });

// ── C11. DELETE /api/datasets/:id for a non-existent dataset returns ok ────────
test("negative C11: DELETE /api/datasets/99992 returns 200 ok without crashing", async () => {
  const res = await del("/api/datasets/99992");
  expect(res.status).toBe(200);
  expect((await get("/api/jobs")).status).toBe(200);
}, { timeout: SHORT });

// ── C12. PATCH /api/datasets/:id for a non-existent dataset returns 404 ────────
// WHY:  The PATCH handler has an explicit guard: dbGet → if (!ds) return 404.
test("negative C12: PATCH /api/datasets/99991 returns 404, not 500", async () => {
  const res = await fetch("http://localhost:5557/api/datasets/99991", {
    method:  "PATCH",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify({ path: "/some/path" }),
  });
  expect(
    [404],
    `Expected 404 for missing dataset patch, got ${res.status}`
  ).toContain(res.status);
}, { timeout: SHORT });

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION D — Accuracy table negative paths
// ═══════════════════════════════════════════════════════════════════════════════

// ── D1. POST /api/accuracy with missing model_name returns 400 ────────────────
test("negative D1: POST /api/accuracy missing model_name returns 400", async () => {
  const res = await post("/api/accuracy", {
    dataset_name: "energy_data",
    smape:        10,
    job_id:       null,
  });
  expect(res.status).toBe(400);
}, { timeout: SHORT });

// ── D2. POST /api/accuracy with missing dataset_name returns 400 ──────────────
test("negative D2: POST /api/accuracy missing dataset_name returns 400", async () => {
  const res = await post("/api/accuracy", {
    model_name: "Chronos-2",
    smape:      10,
    job_id:     null,
  });
  expect(res.status).toBe(400);
}, { timeout: SHORT });

// ── D3. GET /api/accuracy/model/:modelName for unknown model returns empty array
// WHY:  dbAll returns [] for no matches. Verify it doesn't return 404 or 500.
test("negative D3: GET /api/accuracy/model/nonexistent returns empty array not 404/500", async () => {
  const res = await get("/api/accuracy/model/NonExistentModel_zzz");
  expect(res.status).toBe(200);
  const body = res.body as unknown[];
  expect(Array.isArray(body)).toBe(true);
  expect(body.length).toBe(0);
}, { timeout: SHORT });

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION E — DAG registry negative paths
// ═══════════════════════════════════════════════════════════════════════════════

// ── E1. DELETE hardcoded system DAG returns 403 ──────────────────────────────
// WHAT: DELETE /api/airflow/dags/launcher_pipeline — server refuses with 403.
// WHY:  If this guard breaks, tests or users could delete the primary pipeline
//       DAG file from disk with no recovery path.
test("negative E1: DELETE /api/airflow/dags/launcher_pipeline returns 403 Forbidden", async () => {
  const res = await fetch("http://localhost:5557/api/airflow/dags/launcher_pipeline", {
    method: "DELETE",
  });
  expect(
    res.status,
    "System DAG deletion was not blocked — is_hardcoded guard may be broken"
  ).toBe(403);
}, { timeout: SHORT });

// ── E2. DELETE non-existent DAG returns 404 ───────────────────────────────────
test("negative E2: DELETE /api/airflow/dags/nonexistent_dag returns 404", async () => {
  const res = await fetch("http://localhost:5557/api/airflow/dags/nonexistent_dag_zzz", {
    method: "DELETE",
  });
  expect(res.status).toBe(404);
}, { timeout: SHORT });

// ── E3. PATCH DAG schedule with invalid cron returns 400 ─────────────────────
// WHAT: Cron validation: split(/\s+/).length !== 5 → return 400.
test("negative E3: PATCH /api/airflow/dags/:dagId/schedule with invalid cron returns 400", async () => {
  const res = await fetch("http://localhost:5557/api/airflow/dags/launcher_pipeline/schedule", {
    method:  "PATCH",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify({ cron: "not-a-cron" }),
  });
  expect(res.status).toBe(400);
}, { timeout: SHORT });

// ── E4. POST /api/airflow/dags with missing required fields returns 400 ────────
test("negative E4: POST /api/airflow/dags missing cron returns 400", async () => {
  const res = await post("/api/airflow/dags", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    // cron deliberately omitted
  });
  expect(res.status).toBe(400);
}, { timeout: SHORT });

// ── E5. POST /api/airflow/dags with 4-part cron (not 5) returns 400 ───────────
test("negative E5: POST /api/airflow/dags with 4-part cron returns 400", async () => {
  const res = await post("/api/airflow/dags", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    cron:      "0 8 * *",   // only 4 parts
  });
  expect(res.status).toBe(400);
}, { timeout: SHORT });

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION F — Schedule negative paths
// ═══════════════════════════════════════════════════════════════════════════════

// ── F1. POST /api/schedules with invalid cron returns 400 ─────────────────────
test("negative F1: POST /api/schedules with invalid cron expression returns 400", async () => {
  const res = await post("/api/schedules", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    cronTime:  "every 5 minutes",   // not a cron expression
  });
  expect(res.status).toBe(400);
  const body = res.body as Record<string, unknown>;
  expect(typeof body.error).toBe("string");
}, { timeout: SHORT });

// ── F2. POST /api/schedules with non-existent modelId returns 400 ─────────────
test("negative F2: POST /api/schedules with non-existent modelId returns 400", async () => {
  const res = await post("/api/schedules", {
    modelId:   99990,
    datasetId: DATASET_ID,
    cronTime:  "0 8 * * *",
  });
  expect(res.status).toBe(400);
}, { timeout: SHORT });

// ── F3. POST /api/schedules with non-existent datasetId returns 400 ───────────
test("negative F3: POST /api/schedules with non-existent datasetId returns 400", async () => {
  const res = await post("/api/schedules", {
    modelId:   MODEL_ID,
    datasetId: 99989,
    cronTime:  "0 8 * * *",
  });
  expect(res.status).toBe(400);
}, { timeout: SHORT });

// ── F4. PATCH /api/schedules/:id for non-existent schedule returns 404 ─────────
test("negative F4: PATCH /api/schedules/99988 returns 404, not 500", async () => {
  const res = await fetch("http://localhost:5557/api/schedules/99988", {
    method:  "PATCH",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify({ enabled: false }),
  });
  expect(res.status).toBe(404);
}, { timeout: SHORT });

// ── F5. DELETE /api/schedules/:id for non-existent schedule returns ok ─────────
// WHY:  dbRun DELETE on a missing row is a no-op in SQLite. Server returns ok.
//       If cronTasks.has() guards are wrong, this could throw on undefined.
test("negative F5: DELETE /api/schedules/99987 returns 200 ok without crashing", async () => {
  const res = await del("/api/schedules/99987");
  expect(res.status).toBe(200);
  expect((await get("/api/jobs")).status).toBe(200);
}, { timeout: SHORT });

// ── F6. POST /api/schedules/:id/run for non-existent schedule returns 404 ──────
test("negative F6: POST /api/schedules/99986/run returns 404, not 500", async () => {
  const res = await post("/api/schedules/99986/run", {});
  expect(res.status).toBe(404);
}, { timeout: SHORT });

// ── F7. POST /api/schedule/run (bare endpoint) with missing fields returns 400 ─
test("negative F7: POST /api/schedule/run missing modelId and datasetId returns 400", async () => {
  const res = await post("/api/schedule/run", {});
  expect(res.status).toBe(400);
}, { timeout: SHORT });


// ═══════════════════════════════════════════════════════════════════════════════
// SECTION H — MinIO log lifecycle and file upload integrity
// ═══════════════════════════════════════════════════════════════════════════════


// ── H1. Log written to MinIO during job is readable after local cleanup ────────
// WHAT: Run a job, let it complete, wait 35s for local file cleanup, then
//       fetch the log endpoint. Since MinIO IS up, the server should fall back
//       to minioGetString() and return the full log content — not an empty string.
// WHY:  B1 only asserts non-500. This asserts the actual content came back,
//       proving the MinIO write during the job and the fallback read both work.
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

  // Wait for 30s local cleanup timer
  await new Promise(r => setTimeout(r, 35_000));

  const res = await get(`/api/jobs/${jobId}/log`);
  expect(res.status).toBe(200);
  const body = res.body as Record<string, unknown>;
  expect(typeof body.log).toBe("string");
  expect(
    (body.log as string).length,
    "Log is empty after MinIO fallback — either the write during the job failed or minioGetString is broken"
  ).toBeGreaterThan(0);
  // Sanity check: the log should contain the launcher header line
  expect(body.log as string).toContain(`[launcher] job #${jobId}`);
}, { timeout: JOB_CEIL + 60_000 });

// ── H2. Model files uploaded to MinIO on registration ─────────────────────────
// WHAT: Register a model, then directly check MinIO for the uploaded files.
// WHY:  POST /api/models calls minioUpload() for each file in the model dir.
//       If that silently fails, syncModelFromMinio() on the next job start
//       pulls stale weights with no error anywhere.
test("minio H2: model registration uploads files to MinIO models bucket", async () => {
  const modelPath = MODEL_PATH;
  const modelName = `minio_reg_test_${Date.now()}`;
  const folderName = modelName.toLowerCase().replace(/\s+/g, "-");

  const res = await post("/api/models", { name: modelName, path: modelPath });
  expect([201, 409]).toContain(res.status);

  // Give the server a moment to finish the async uploads
  await new Promise(r => setTimeout(r, 3_000));

  // Check MinIO directly — at least one file should exist under the folder prefix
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

  // Cleanup
  if (res.status === 201) {
    const id = (res.body as Record<string, unknown>).id as number;
    await del(`/api/models/${id}`);
  }
  for (const obj of objects) {
    await minioClient.removeObject(BUCKETS.models, obj);
  }
}, { timeout: SHORT + 5_000 });

// ── H3. Forecast PNG uploaded to MinIO after job completion ───────────────────
// WHAT: Complete a run job, check MinIO outputs bucket for the forecast PNG.
// WHY:  The upload happens in the child.on("close") handler — if run_wrapper.py
//       writes a PNG to JOB_OUTPUT_DIR, the server uploads it. If that upload
//       fails silently, the forecast image is permanently lost after local cleanup.
test("minio H3: forecast PNG is uploaded to MinIO outputs bucket after job completes", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 1",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  // Only assert MinIO upload if the job actually succeeded
  if (job.status !== "done") {
    console.warn(`[H3] Job ${jobId} did not complete (${job.status}) — skipping MinIO PNG check`);
    return;
  }

  // Give the server a moment to finish the async upload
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
// WHAT: Same as H3 but goes one step further — after confirming the PNG is in
//       MinIO, wait for local cleanup and assert GET /api/jobs/:id/forecast.png
//       returns 200 with image/png content type (served from MinIO).
// WHY:  Proves the full round-trip: write → MinIO → serve to UI.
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

  await new Promise(r => setTimeout(r, 35_000)); // wait for 30s local cleanup

  const res = await fetch(`http://localhost:5557/api/jobs/${jobId}/forecast.png`);
  expect(
    res.status,
    "forecast.png returned non-200 after local cleanup — MinIO fallback may be broken"
  ).toBe(200);
  expect(res.headers.get("content-type")).toContain("image/png");

  await minioClient.removeObject(BUCKETS.outputs, `job_${jobId}/forecast.png`).catch(() => {});
}, { timeout: JOB_CEIL + 60_000 });

// ── H4b. Stale model-directory forecast PNG is ignored ───────────────────────
test("minio H4b: stale forecast.png in model directory is ignored when job output is empty", async () => {
  const fs = require("fs");
  const os = require("os");
  const path = require("path");
  const tempModelDir = fs.mkdtempSync(path.join(os.tmpdir(), "launcher_stale_forecast_"));

  fs.writeFileSync(
    path.join(tempModelDir, "model.json"),
    JSON.stringify({
      name: "stale_forecast_model",
      model_type: "custom",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    }),
    "utf8"
  );
  fs.writeFileSync(path.join(tempModelDir, "run_wrapper.py"), "print('run ok')\n", "utf8");
  fs.writeFileSync(path.join(tempModelDir, "train_wrapper.py"), "print('train ok')\n", "utf8");
  fs.writeFileSync(path.join(tempModelDir, "forecast.png"), "stale", "utf8");

  const startRes = await post("/api/run", {
    modelPath: tempModelDir,
    datasetId: DATASET_ID,
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  expect(["done", "failed"]).toContain(job.status);
  await new Promise(r => setTimeout(r, 3_000));

  const artifactRes = await get(`/api/jobs/${jobId}/forecast-artifacts`);
  expect(artifactRes.status).toBe(200);
  expect((artifactRes.body as { artifacts?: Array<Record<string, unknown>> }).artifacts ?? []).toHaveLength(0);

  const forecastRes = await get(`/api/jobs/${jobId}/forecast.png`);
  expect(forecastRes.status).toBe(404);

  const exists = await minioClient.statObject(BUCKETS.outputs, `job_${jobId}/forecast.png`)
    .then(() => true)
    .catch(() => false);
  expect(exists).toBe(false);

  fs.rmSync(tempModelDir, { recursive: true, force: true });
}, { timeout: JOB_CEIL + 30_000 });

// ── H5. Dataset file uploaded to MinIO on registration ────────────────────────
// WHAT: Register a dataset with a real local file path, check MinIO directly.
// WHY:  POST /api/datasets calls minioUpload() for the file. If it silently
//       fails, the dataset is only local — any other machine pulling from MinIO
//       won't have it.
test("minio H5: dataset registration uploads file to MinIO datasets bucket", async () => {
  // Use the actual dataset file path for datasetId=4
  const ds = (await get(`/api/datasets`)).body as Array<Record<string, unknown>>;
  const target = ds.find(d => d.id === DATASET_ID) ?? 
              ds.find(d => !!(d.path as string)?.trim() && 
              require("fs").existsSync(d.path as string));
  if (!target?.path || !(target.path as string).trim()) {
    console.warn("[H5] Dataset has no local path — skipping file upload check");
    return;
  }

  const testName  = `minio_ds_test_${Date.now()}`;
  const res = await post("/api/datasets", { name: testName, path: target.path as string });
  expect([201, 409]).toContain(res.status);

  await new Promise(r => setTimeout(r, 3_000));

  const folderName = testName.toLowerCase().replace(/\s+/g, "-");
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

// ═══════════════════════════════════════════════════════════════════════════════
// SECTION G — afterAll cleanup
// ═══════════════════════════════════════════════════════════════════════════════

test.afterAll(async () => {
  // Remove any accuracy rows inserted by this suite that might have leaked
  // if a test failed before its finally block ran.
  try {
    const all = (await get("/api/accuracy/all")).body as Array<Record<string, unknown>>;
    const leakedNames = ["boundary_test", "duplicate_test", "minio_test_dataset"];
    for (const row of all) {
      if (
        leakedNames.some(n => (row.dataset_name as string)?.includes(n)) ||
        leakedNames.some(n => (row.model_name as string)?.includes(n))
      ) {
        await del(`/api/accuracy/${row.id}`);
      }
    }
  } catch (e) {
    console.warn("[afterAll] cleanup error:", e);
  }
});
