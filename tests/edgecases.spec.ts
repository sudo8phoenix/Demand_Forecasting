/**
 * tests/edge-cases.spec.ts
 *
 * Extended QA coverage for the AI Model Launcher.
 * These tests target edge cases, boundary conditions, and failure paths
 * that the core integration suite does not cover.
 *
 * Runtime fixtures are resolved from repo-local defaults or TEST_MODEL_PATH /
 * TEST_DATASET_PATH overrides before the suite runs.
 */

import { test, expect } from "@playwright/test";
import * as fs from "fs";
import * as path from "path";
import { post, get, del } from "./helpers";
import { resolveLauncherFixtures } from "./runtime-fixtures";

let MODEL_ID        = 0;
let DATASET_ID      = 0;
const POLL_MS       = 8_000;
const JOB_CEIL      = 90_000;
const SHORT_TIMEOUT = 15_000; // for tests that don't run real jobs
let MODEL_PATH = "";
let skipReason = "";

test.beforeAll(async () => {
  const resolved = await resolveLauncherFixtures();
  if (!resolved.fixtures) {
    skipReason = resolved.reason || "Required test fixtures are unavailable";
    return;
  }
  MODEL_ID = resolved.fixtures.modelId;
  DATASET_ID = resolved.fixtures.datasetId;
  MODEL_PATH = resolved.fixtures.modelPath;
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


// ══════════════════════════════════════════════════════════════════════════════
// SECTION 1 — JOB LIFECYCLE EDGE CASES
// ══════════════════════════════════════════════════════════════════════════════

// ── 1a. Duplicate job prevention ────────────────────────────────────────────
// WHAT: Two POST /api/run calls fired back-to-back with identical parameters.
// WHY:  If both spawn, two Python processes compete for the same GPU/model
//       path. Best case: one crashes. Worst case: both complete with corrupted
//       output and neither reports an error.
test("job lifecycle: duplicate run requests do not spawn two concurrent jobs", async () => {
  const payload = {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 2",
  };

  const [res1, res2] = await Promise.all([
    post("/api/run", payload),
    post("/api/run", payload),
  ]);

  // At least one must succeed
  const statuses = [res1.status, res2.status];
  expect(statuses).toContain(202);

  // If both returned 202 they must have different jobIds — server spawned two
  // jobs, which is the bug. Assert they're either the same job or one was rejected.
  if (res1.status === 202 && res2.status === 202) {
    const id1 = (res1.body as Record<string, unknown>).jobId;
    const id2 = (res2.body as Record<string, unknown>).jobId;
    expect(id1, "Server spawned two concurrent jobs for the same model/dataset — race condition risk").toBe(id2);
  } else {
    // One was rejected — confirm rejection was deliberate (409 Conflict or 429)
    const rejectedStatus = res1.status !== 202 ? res1.status : res2.status;
    expect([409, 429]).toContain(rejectedStatus);
  }

  // Clean up whichever job(s) started
  for (const res of [res1, res2]) {
    if (res.status === 202) {
      const { jobId } = res.body as Record<string, unknown>;
      await waitForJob(jobId as number);
    }
  }
}, { timeout: JOB_CEIL + 30_000 });


// ── 1b. Job that genuinely fails ─────────────────────────────────────────────
// WHAT: Pass an invalid extraArgs value that will cause run_wrapper.py to exit
//       with a non-zero code. Assert the job lands in "failed" with a non-empty
//       fail_reason.
// WHY:  Every existing test expects "done". If the failure path is broken,
//       a real production failure will leave the job stuck as "running" forever
//       or silently show status="failed" with fail_reason=null, giving the user
//       no actionable information.
test("job lifecycle: failed job records status=failed with a non-empty fail_reason", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples INVALID_VALUE",  // will cause argparse/type error
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  expect(job.status, "Job should have failed but reported done — invalid args were silently ignored").toBe("failed");
  expect(job.fail_reason, "fail_reason is null — users will see no explanation for the failure").toBeTruthy();
  expect((job.fail_reason as string).length, "fail_reason is an empty string").toBeGreaterThan(0);
}, { timeout: JOB_CEIL + 30_000 });


// ── 1c. Polling a non-existent job ───────────────────────────────────────────
// WHAT: GET /api/jobs/99999 where 99999 does not exist.
// WHY:  A missing guard here causes an unhandled exception in enrichJob() that
//       can crash the server. The UI also calls this endpoint when navigating
//       directly to a job URL — a 500 response renders a blank screen.
test("job lifecycle: GET non-existent job returns 404 without crashing the server", async () => {
  const res = await get("/api/jobs/99999");
  expect(res.status, "Expected 404 for missing job, got a different status").toBe(404);

  // Confirm server is still alive
  const health = await get("/api/jobs");
  expect(health.status, "Server appears to have crashed after 404 request").toBe(200);
}, { timeout: SHORT_TIMEOUT });


// ── 1d. Log retrieval for a running job ──────────────────────────────────────
// WHAT: Fetch the log while the job is still in "running" state.
// WHY:  The UI shows a live log box that polls during execution. If the endpoint
//       returns 404 or throws while the process is running, the log box goes
//       blank mid-run with no error shown to the user.
test("job lifecycle: log endpoint returns partial content while job is running", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 2",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  // Wait a moment then fetch log before job completes
  await new Promise(r => setTimeout(r, 5_000));
  const logRes = await get(`/api/jobs/${jobId}/log`);

  // Must not error — 200 with either partial content or empty string is acceptable
  expect(logRes.status, "Log endpoint failed while job was running").toBe(200);
  const log = (logRes.body as Record<string, unknown>).log;
  expect(typeof log, "Log field missing from response while job running").toBe("string");

  // Wait for completion so we don't leave a dangling job
  await waitForJob(jobId as number);
}, { timeout: JOB_CEIL + 30_000 });


// ── 1e. Train job produces a model checkpoint on disk ────────────────────────
// WHAT: Run a real train job and verify a checkpoint file was written to the
//       model path, not just that the job exited with status "done".
// WHY:  run_wrapper.py loads the checkpoint from the model path. If training
//       exits cleanly but writes nothing (e.g. --max_epochs 0 edge case, disk
//       full, wrong output path), the next inference job silently loads the
//       previous checkpoint with no error.
test("job lifecycle: train job writes a checkpoint file to the model directory", async () => {
  const modelDir = MODEL_PATH;

  const startRes = await post("/api/train", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--max_epochs 1 --batch_size 4",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  expect(job.status, `Train job failed: ${job.fail_reason ?? ""}`).toBe("done");

  // Check that at least one checkpoint file exists in the model directory
  const checkpointExists = fs.readdirSync(modelDir).some(f =>
    f.endsWith(".ckpt") || f.endsWith(".pt") || f.endsWith(".bin") || f === "config.json"
  );
  expect(checkpointExists, `No checkpoint found in ${modelDir} — train job may have exited cleanly without saving`).toBe(true);
}, { timeout: JOB_CEIL + 30_000 });


// ── 1f. Run without a prior train checkpoint ─────────────────────────────────
// WHAT: Attempt inference with a modelId that points to an empty/missing path.
// WHY:  If there's no checkpoint and no guard, run_wrapper.py will either hang
//       waiting for a file that never appears, throw an unhandled Python
//       exception, or load random weights silently and produce garbage metrics.
//       All three are worse than a clean error.
// NOTE: This test uses a fake modelId — adjust if your server validates modelId
//       against the DB before spawning (in which case expect 400/404 from POST).
test("job lifecycle: run with missing model checkpoint fails with a clear error", async () => {
  const startRes = await post("/api/run", {
    modelId:   99998,   // non-existent model — no checkpoint at its path
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 2",
  });

  if (startRes.status !== 202) {
    // Server validated the modelId before spawning — acceptable behaviour
    expect([400, 404]).toContain(startRes.status);
    return;
  }

  const { jobId } = startRes.body as Record<string, unknown>;
  const job = await waitForJob(jobId as number);
  expect(job.status, "Run job with missing model should have failed").toBe("failed");
  expect(job.fail_reason, "fail_reason should explain the missing checkpoint").toBeTruthy();
}, { timeout: JOB_CEIL + 30_000 });


// ══════════════════════════════════════════════════════════════════════════════
// SECTION 2 — ACCURACY TABLE INTEGRITY
// ══════════════════════════════════════════════════════════════════════════════

// ── 2a. sMAPE boundary: smape=0 → accuracy=100 ───────────────────────────────
test("accuracy boundary: smape=0 derives accuracypercentage=100", async () => {
  const writeRes = await post("/api/accuracy", {
    model_name:   "Chronos-2",
    dataset_name: "boundary_test",
    smape:        0,
    rmse:         null,
    accuracy:     null,
    job_id:       null,
    train_job_id: null,
  });
  expect(writeRes.status).toBe(200);
  const rowId = (writeRes.body as Record<string, unknown>).id as number;

  try {
    const allRows = (await get("/api/accuracy/all")).body as Array<Record<string, unknown>>;
    const row = allRows.find(r => r.id === rowId);
    expect(row, `Row id=${rowId} not found`).toBeDefined();
    expect(row!.accuracypercentage as number).toBeCloseTo(100, 1);
  } finally {
    await del(`/api/accuracy/${rowId}`);
  }
}, { timeout: SHORT_TIMEOUT });


// ── 2b. sMAPE boundary: smape=100 → accuracy=0 ───────────────────────────────
test("accuracy boundary: smape=100 derives accuracypercentage=0", async () => {
  const writeRes = await post("/api/accuracy", {
    model_name:   "Chronos-2",
    dataset_name: "boundary_test",
    smape:        100,
    rmse:         null,
    accuracy:     null,
    job_id:       null,
    train_job_id: null,
  });
  expect(writeRes.status).toBe(200);
  const rowId = (writeRes.body as Record<string, unknown>).id as number;

  try {
    const allRows = (await get("/api/accuracy/all")).body as Array<Record<string, unknown>>;
    const row = allRows.find(r => r.id === rowId);
    expect(row, `Row id=${rowId} not found`).toBeDefined();
    expect(row!.accuracypercentage as number).toBeCloseTo(0, 1);
  } finally {
    await del(`/api/accuracy/${rowId}`);
  }
}, { timeout: SHORT_TIMEOUT });


// ── 2c. sMAPE boundary: smape=150 → accuracy clamps to 0, not negative ───────
test("accuracy boundary: smape=150 clamps accuracypercentage to 0, not negative", async () => {
  const writeRes = await post("/api/accuracy", {
    model_name:   "Chronos-2",
    dataset_name: "boundary_test",
    smape:        150,
    rmse:         null,
    accuracy:     null,
    job_id:       null,
    train_job_id: null,
  });
  expect(writeRes.status).toBe(200);
  const rowId = (writeRes.body as Record<string, unknown>).id as number;

  try {
    const allRows = (await get("/api/accuracy/all")).body as Array<Record<string, unknown>>;
    const row = allRows.find(r => r.id === rowId);
    expect(row, `Row id=${rowId} not found`).toBeDefined();
    expect(
      row!.accuracypercentage as number,
      `Got ${row!.accuracypercentage} — clamp failed, negative accuracy would break the UI bar width`
    ).toBeGreaterThanOrEqual(0);
    expect(row!.accuracypercentage as number).toBeCloseTo(0, 1);
  } finally {
    await del(`/api/accuracy/${rowId}`);
  }
}, { timeout: SHORT_TIMEOUT });


// ── 2d. Duplicate accuracy row for same job_id ───────────────────────────────
// WHAT: POST /api/accuracy twice with the same job_id.
// WHY:  If the server inserts both, the Schedule Log shows the same run twice
//       and the "best accuracy" stat card counts duplicates, skewing the result.
//       The server should either reject the second insert or upsert.
test("accuracy integrity: posting duplicate job_id does not insert two rows", async () => {
  const payload = {
    model_name:   "Chronos-2",
    dataset_name: "duplicate_test",
    smape:        10,
    rmse:         null,
    accuracy:     90,
    job_id:       888888,   // fake but unique job_id for this test
    train_job_id: null,
  };

  const res1 = await post("/api/accuracy", payload);
  expect(res1.status).toBe(200);
  const rowId1 = (res1.body as Record<string, unknown>).id as number;

  const res2 = await post("/api/accuracy", payload);
  const rowId2 = (res2.body as Record<string, unknown>).id as number | undefined;

  try {
    const allRows = (await get("/api/accuracy/all")).body as Array<Record<string, unknown>>;
    const duplicates = allRows.filter(r => r.job_id === 888888);
    expect(
      duplicates.length,
      `Found ${duplicates.length} rows with job_id=888888 — server inserted a duplicate instead of rejecting or upserting`
    ).toBe(1);
  } finally {
    await del(`/api/accuracy/${rowId1}`);
    if (rowId2 && rowId2 !== rowId1) await del(`/api/accuracy/${rowId2}`);
  }
}, { timeout: SHORT_TIMEOUT });


// ── 2e. DELETE non-existent accuracy row ─────────────────────────────────────
// WHAT: DELETE /api/accuracy/99999 where the row does not exist.
// WHY:  The cleanup path in test teardown and in task_report() calls DELETE
//       by ID. If DELETE on a missing row throws 500, cleanup silently fails
//       and garbage accumulates in the accuracy table across test runs.
test("accuracy integrity: DELETE non-existent row returns a clean response, not 500", async () => {
  const res = await del("/api/accuracy/99999");
  expect(
    res.status,
    `DELETE of missing row returned ${res.status} — teardown cleanup may silently fail`
  ).not.toBe(500);
  expect([200, 204, 404]).toContain(res.status);
}, { timeout: SHORT_TIMEOUT });


// ══════════════════════════════════════════════════════════════════════════════
// SECTION 3 — SCHEDULE LOG UI
// ══════════════════════════════════════════════════════════════════════════════

// ── 3a. Row with non-"energy" dataset_name does NOT appear in Schedule Log ───
// WHAT: Write an accuracy row with a dataset_name that does not contain "energy",
//       then verify it is absent from the Schedule Log table.
// WHY:  The UI filters by dataset_name.toLowerCase().includes("energy"). If the
//       filter is broken and shows all rows, the log becomes noise. If it
//       accidentally excludes valid "energy" rows, the log shows nothing useful.
//       Both directions need a test.
test("schedule log UI: row with non-energy dataset_name does not appear in the log", async ({ page }) => {
  const writeRes = await post("/api/accuracy", {
    model_name:   "Chronos-2",
    dataset_name: "solar_panel_output",   // deliberately no "energy" substring
    smape:        10,
    rmse:         null,
    accuracy:     90,
    job_id:       777777,
    train_job_id: null,
  });
  expect(writeRes.status).toBe(200);
  const rowId = (writeRes.body as Record<string, unknown>).id as number;

  try {
    await page.goto("/?pipeline");
    await expect(page.locator(".ph-hist-panel")).toBeVisible();
    await expect(page.locator("#ph-hist-tbody tr td").first()).toBeVisible({ timeout: 10_000 });

    // Row for job_id=777777 must not appear
    const pill = page.locator("#ph-hist-tbody .job-pill").filter({ hasText: "#777777" });
    await expect(
      pill,
      "Row with non-energy dataset_name appeared in the Schedule Log — filter may be broken"
    ).not.toBeVisible();
  } finally {
    await del(`/api/accuracy/${rowId}`);
  }
}, { timeout: SHORT_TIMEOUT + 15_000 });


// ── 3b. Schedule Log with empty accuracy table shows graceful empty state ─────
// WHAT: Navigate to the Schedule Log when the accuracy table is empty and
//       verify stat cards show "—" and no JS errors occur.
// WHY:  Stat cards compute best/latest from the row set. With zero rows,
//       unguarded array access will produce NaN or undefined, which renders
//       as "NaN%" or blank — not "—". A JS exception here also breaks the
//       entire panel, leaving a blank screen with no message.
// NOTE: This test assumes the test DB starts empty. If not, rows from other
//       tests may be present — adjust by filtering on a known-absent model_name.
test("schedule log UI: empty accuracy table renders stat cards as '—' without errors", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", err => errors.push(err.message));

  await page.goto("/?pipeline");
  await expect(page.locator(".ph-hist-panel")).toBeVisible();

  // Give the panel time to load and settle
  await page.waitForTimeout(3_000);

  // If there are no rows, stat cards must show "—" not NaN/blank/undefined
  const bestText  = await page.locator("#ph-stat-best").textContent();
  const smapeText = await page.locator("#ph-stat-smape").textContent();

  const validValues = (val: string | null) =>
    val === "—" || (val !== null && val !== "" && !val.includes("NaN") && !val.includes("undefined"));

  expect(validValues(bestText),  `Best stat card shows "${bestText}" — expected "—" or a real value`).toBe(true);
  expect(validValues(smapeText), `sMAPE stat card shows "${smapeText}" — expected "—" or a real value`).toBe(true);

  expect(errors, `JS errors on Schedule Log page: ${errors.join(", ")}`).toHaveLength(0);
}, { timeout: SHORT_TIMEOUT });


// ── 3c. Schedule Log rows are sorted newest-first ────────────────────────────
// WHAT: Write two accuracy rows in sequence and verify the newer one appears
//       above the older one in the Schedule Log table.
// WHY:  The log is only useful if it's sorted newest-first. A sort bug means
//       the user always reads stale data at the top. No existing test writes
//       two rows and checks their relative order.
test("schedule log UI: rows are displayed newest-first", async ({ page }) => {
  const writeRow = async (jobId: number, accuracy: number) =>
    post("/api/accuracy", {
      model_name:   "Chronos-2",
      dataset_name: "energy_data",
      smape:        100 - accuracy,
      rmse:         null,
      accuracy,
      job_id:       jobId,
      train_job_id: null,
    });

  const res1 = await writeRow(666661, 70);
  const res2 = await writeRow(666662, 80);   // written second — should appear first
  const id1  = (res1.body as Record<string, unknown>).id as number;
  const id2  = (res2.body as Record<string, unknown>).id as number;

  try {
    await page.goto("/?pipeline");
    await expect(page.locator(".ph-hist-panel")).toBeVisible();
    await expect(page.locator("#ph-hist-tbody tr td").first()).toBeVisible({ timeout: 10_000 });

    const pill1 = page.locator("#ph-hist-tbody .job-pill").filter({ hasText: "#666661" });
    const pill2 = page.locator("#ph-hist-tbody .job-pill").filter({ hasText: "#666662" });

    await expect(pill1).toBeVisible();
    await expect(pill2).toBeVisible();

    const box1 = await pill1.boundingBox();
    const box2 = await pill2.boundingBox();

    expect(
      box2!.y,
      "Newer row (#666662) appears below older row (#666661) — table is not sorted newest-first"
    ).toBeLessThan(box1!.y);
  } finally {
    await del(`/api/accuracy/${id1}`);
    await del(`/api/accuracy/${id2}`);
  }
}, { timeout: SHORT_TIMEOUT + 15_000 });


// ══════════════════════════════════════════════════════════════════════════════
// SECTION 4 — API ROBUSTNESS
// ══════════════════════════════════════════════════════════════════════════════

// ── 4a. POST /api/run with missing modelId ────────────────────────────────────
// WHAT: Omit modelId entirely from the run request.
// WHY:  If the server doesn't validate required fields, it passes undefined to
//       the DB query or process spawn, causing an unhandled exception that
//       crashes the server. A 400 with a clear message is the correct response.
test("api robustness: POST /api/run with missing modelId returns 400, not 500", async () => {
  const res = await post("/api/run", {
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1",
    // modelId deliberately omitted
  });
  expect(
    res.status,
    `Server returned ${res.status} — missing modelId should be caught before spawning a process`
  ).toBe(400);

  // Confirm server is still alive
  const health = await get("/api/jobs");
  expect(health.status, "Server appears to have crashed after bad request").toBe(200);
}, { timeout: SHORT_TIMEOUT });


// ── 4b. POST /api/run with missing datasetId ─────────────────────────────────
test("api robustness: POST /api/run with missing datasetId returns 400, not 500", async () => {
  const res = await post("/api/run", {
    modelId:   MODEL_ID,
    extraArgs: "--num_samples 1",
    // datasetId deliberately omitted
  });
  expect(res.status).toBe(400);

  const health = await get("/api/jobs");
  expect(health.status, "Server appears to have crashed after bad request").toBe(200);
}, { timeout: SHORT_TIMEOUT });


// ── 4c. POST /api/run with invalid modelId ───────────────────────────────────
// WHAT: Supply a modelId that does not exist in the DB (99999).
// WHY:  Without a guard, the server may spawn a process with an empty model
//       path, which either hangs indefinitely or crashes with an unreadable
//       Python traceback rather than a clean API error.
test("api robustness: POST /api/run with non-existent modelId returns 400 or 404", async () => {
  const res = await post("/api/run", {
    modelId:   99999,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1",
  });
  expect(
    [400, 404],
    `Server returned ${res.status} — invalid modelId should be rejected before spawning`
  ).toContain(res.status);

  const health = await get("/api/jobs");
  expect(health.status, "Server appears to have crashed after invalid modelId request").toBe(200);
}, { timeout: SHORT_TIMEOUT });


// ── 4d. POST /api/run with invalid datasetId ─────────────────────────────────
test("api robustness: POST /api/run with non-existent datasetId returns 400 or 404", async () => {
  const res = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: 99999,
    extraArgs: "--num_samples 1",
  });
  expect([400, 404]).toContain(res.status);

  const health = await get("/api/jobs");
  expect(health.status, "Server appears to have crashed after invalid datasetId request").toBe(200);
}, { timeout: SHORT_TIMEOUT });


// ── 4e. POST /api/train with missing required fields ─────────────────────────
test("api robustness: POST /api/train with missing modelId returns 400, not 500", async () => {
  const res = await post("/api/train", {
    datasetId: DATASET_ID,
    extraArgs: "--max_epochs 1",
    // modelId deliberately omitted
  });
  expect(res.status).toBe(400);

  const health = await get("/api/jobs");
  expect(health.status, "Server appears to have crashed after bad train request").toBe(200);
}, { timeout: SHORT_TIMEOUT });
