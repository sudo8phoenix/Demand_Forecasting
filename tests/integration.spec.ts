/**
 * tests/launcher.spec.ts
 *
 * Three end-to-end integration tests for the AI Model Launcher.
 *
 * Runtime fixtures are resolved from repo-local defaults or TEST_MODEL_PATH /
 * TEST_DATASET_PATH overrides before the suite runs.
 */

import { test, expect } from "@playwright/test";
import { post, get, del } from "./helpers";
import { resolveLauncherFixtures } from "./runtime-fixtures";

let MODEL_ID   = 0;
let DATASET_ID = 0;
const POLL_MS    = 8_000;
const JOB_CEIL   = 90_000; // 90s — nearly double the observed 47s, covers variance
let FIXTURE_MODEL_NAME = "Chronos-2";
let FIXTURE_DATASET_NAME = "australian_electricity_demand";
let skipReason = "";

test.beforeAll(async () => {
  const resolved = await resolveLauncherFixtures();
  if (!resolved.fixtures) {
    skipReason = resolved.reason || "Required test fixtures are unavailable";
    return;
  }
  MODEL_ID = resolved.fixtures.modelId;
  DATASET_ID = resolved.fixtures.datasetId;
  FIXTURE_MODEL_NAME = resolved.fixtures.modelName;
  FIXTURE_DATASET_NAME = resolved.fixtures.datasetName;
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
// TEST 1 — Run job completes and emits parseable metric tags
//
// WHAT IT TESTS:
//   A real Chronos-2 inference job runs against australian_electricity_demand,
//   exits successfully, and its log contains the [SMAPE] and [RMSE] tagged lines
//   that server.js parseMetrics() depends on to populate the accuracy table.
//
// WHY IT MATTERS:
//   parseMetrics() uses the regex /\[SMAPE\]\s+([\d.]+)/ — if run_wrapper.py
//   ever changes its output format (e.g. adds a % sign, extra whitespace, or
//   changes capitalisation) the regex returns null silently. Every subsequent
//   pipeline run writes accuracy=0 and smape=null to the DB with no error
//   anywhere. The Schedule Log shows a flat zero line forever.
//
//   This test also catches the job tracking bug: if procs.delete(jobId) fails
//   to fire (e.g. the "close" event doesn't emit on Windows when a process is
//   killed externally), the job stays "running" in the DB permanently and the
//   waitForJob call times out here rather than silently hanging in production.
//
// EDGE CASES:
//   - Job polled while still running (exercises the enrichJob() "running"
//     override path in GET /api/jobs/:id, not just the final done state)
//   - Log fetched after completion (exercises the MinIO fallback path in
//     GET /api/jobs/:id/log since MinIO is not up — server falls back to
//     the local log file before the 30s cleanup timer fires)
// ══════════════════════════════════════════════════════════════════════════════
test("run job: completes successfully and log contains parseable [SMAPE] and [RMSE] tags", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 2",
  });
  expect(startRes.status, "POST /api/run should return 202").toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  // Poll at least once while running to exercise the live status path
  await new Promise(r => setTimeout(r, POLL_MS));
  const midCheck = (await get(`/api/jobs/${jobId}`)).body as Record<string, unknown>;
  // It may already be done if the model loaded fast — either state is valid here
  expect(["running", "done"]).toContain(midCheck.status);

  const job = await waitForJob(jobId as number);
  expect(
    job.status,
    `Job failed with: ${job.fail_reason ?? "no reason recorded"}`
  ).toBe("done");

  const logRes = await get(`/api/jobs/${jobId}/log`);
  const log    = (logRes.body as Record<string, unknown>).log as string;
  expect(log.length, "Log is empty — MinIO fallback and local file both failed").toBeGreaterThan(0);

  expect(log, "[SMAPE] tag missing or malformed — parseMetrics() will return null").toMatch(/\[SMAPE\]\s+[\d.]+/);
  expect(log, "[RMSE] tag missing or malformed — parseMetrics() will return null").toMatch(/\[RMSE\]\s+[\d.]+/);
}, { timeout: JOB_CEIL + 30_000 });


// ══════════════════════════════════════════════════════════════════════════════
// TEST 2 — Accuracy write → derivation → persistence round-trip
//
// WHAT IT TESTS:
//   Runs a real inference job, extracts the actual sMAPE from the log, posts it
//   to /api/accuracy with accuracy omitted, then reads it back via
//   /api/accuracy/all and verifies the server correctly derived accuracypercentage
//   from sMAPE using the formula max(0, min(100, 100 - smape)).
//
// WHY IT MATTERS:
//   The accuracy derivation formula appears in three places in the codebase:
//     1. server.js recordAccuracy() — called by the scheduled pipeline
//     2. task_report() in dag_template.py.txt — called by Airflow DAG runs
//     3. POST /api/accuracy fallback — called when accuracy field is omitted
//
//   All three must agree. This test exercises path 3 with a real sMAPE value
//   from a real run, so if the formula uses smape/100 instead of smape, or
//   clamps incorrectly, the derived value will be visibly wrong.
//
//   It also verifies that dbInsert returns the new row's id correctly — the
//   server does db.run() followed by db.exec("SELECT last_insert_rowid()").
//   If that breaks, POST /api/accuracy returns {ok:true, id:undefined} and
//   the DAG's task_report() can't clean up test rows, silently accumulating
//   garbage in the accuracy table.
//
// EDGE CASES:
//   - accuracy field deliberately omitted to force server-side derivation
//   - Row read back via /api/accuracy/all (unfiltered) to confirm persistence
//   - Cleanup via DELETE /api/accuracy/:id — verifies that endpoint works,
//     since it's the only way to remove rows programmatically
// ══════════════════════════════════════════════════════════════════════════════
test("accuracy write: server derives accuracypercentage from smape correctly and persists it", async () => {
  const startRes = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 2",
  });
  expect(startRes.status).toBe(202);
  const { jobId } = startRes.body as Record<string, unknown>;

  const job = await waitForJob(jobId as number);
  expect(job.status, `Run job failed: ${job.fail_reason ?? ""}`).toBe("done");

  // Extract real sMAPE from the log
  const log        = ((await get(`/api/jobs/${jobId}/log`)).body as Record<string, unknown>).log as string;
  const smapeMatch = log.match(/\[SMAPE\]\s+([\d.]+)/);
  expect(smapeMatch, "Cannot proceed — run log has no [SMAPE] tag").not.toBeNull();
  const smape = parseFloat(smapeMatch![1]);

  // Write with accuracy omitted — server must derive it
  const writeRes = await post("/api/accuracy", {
    model_name:   FIXTURE_MODEL_NAME,
    dataset_name: FIXTURE_DATASET_NAME,
    smape,
    rmse:         null,
    accuracy:     null,
    job_id:       jobId,
    train_job_id: null,
  });
  expect(writeRes.status, "POST /api/accuracy failed").toBe(200);
  const writeBody = writeRes.body as Record<string, unknown>;
  expect(writeBody.ok).toBe(true);
  const rowId = writeBody.id as number;
  expect(typeof rowId, "id must be a number — dbInsert may have failed").toBe("number");
  expect(rowId, "id must be positive").toBeGreaterThan(0);

  try {
    // Read back and verify derivation
    const allRows = (await get("/api/accuracy/all")).body as Array<Record<string, unknown>>;
    const row     = allRows.find(r => r.id === rowId);
    expect(row, `Row id=${rowId} not found in /api/accuracy/all`).toBeDefined();

    const expected = parseFloat(Math.max(0, Math.min(100, 100 - smape)).toFixed(2));
    expect(
      row!.accuracypercentage as number,
      `Server derived ${row!.accuracypercentage} but expected ${expected} (smape=${smape})`
    ).toBeCloseTo(expected, 1);

    // Sanity check the value is meaningful
    expect(row!.smape as number).toBeCloseTo(smape, 2);
    expect(row!.job_id).toBe(jobId);
  } finally {
    await del(`/api/accuracy/${rowId}`);
    // Confirm deletion worked
    const afterRows = (await get("/api/accuracy/all")).body as Array<Record<string, unknown>>;
    expect(afterRows.find(r => r.id === rowId), "Row still present after DELETE").toBeUndefined();
  }
}, { timeout: JOB_CEIL + 30_000 });


// ══════════════════════════════════════════════════════════════════════════════
// TEST 3 — Full pipeline visible end-to-end in the Schedule Log UI
//
// WHAT IT TESTS:
//   Runs a complete train → run → accuracy write sequence, navigates to the
//   Schedule Log view, and verifies the row renders with correct job pills,
//   a non-zero accuracy bar, and that clicking the run pill navigates to that
//   job's detail view with its log populated.
//
// WHY IT MATTERS:
//   The Schedule Log is the primary output surface of the whole system.
//   It has four ways to silently show nothing even when the backend is healthy:
//
//   1. loadPipelineHistory() filters rows by dataset_name.includes("energy").
//      Write with the wrong dataset_name and the row never appears — no error.
//
//   2. Job pills render as "—" if job_id or train_job_id is null in the row.
//      Clicking "—" does nothing, breaking the only path from the Schedule Log
//      to an individual job's log output.
//
//   3. The accuracy bar width is an inline style set from accuracypercentage.
//      If that value is 0, null, or NaN (which happens when smape parsing
//      failed upstream) the bar renders as an invisible 0px strip with no
//      indication of why.
//
//   4. Clicking a job pill calls showView('job', id) which calls loadJobDetail()
//      which fetches the log. If the log endpoint returns empty (MinIO down,
//      local file cleaned up) the log box shows "> no log" silently.
//
//   This test catches all four in a single end-to-end pass.
//
// EDGE CASES:
//   - dataset_name written as "energy_data" specifically to match the UI filter
//   - train_job_id included so the train pill renders (not just the run pill)
//   - Log box checked for actual content length, not just visibility
// ══════════════════════════════════════════════════════════════════════════════
test("full pipeline: train → run → accuracy row renders correctly in Schedule Log UI", async ({ page }) => {
  // ── Train ──────────────────────────────────────────────────────────────────
  const trainStart = await post("/api/train", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--max_epochs 1 --batch_size 4",
  });
  expect(trainStart.status).toBe(202);
  const trainJobId = (trainStart.body as Record<string, unknown>).jobId as number;
  const trainJob   = await waitForJob(trainJobId);
  expect(trainJob.status, `Train job failed: ${trainJob.fail_reason ?? ""}`).toBe("done");

  // ── Run ────────────────────────────────────────────────────────────────────
  const runStart = await post("/api/run", {
    modelId:   MODEL_ID,
    datasetId: DATASET_ID,
    extraArgs: "--num_samples 1 --num_series 2",
  });
  expect(runStart.status).toBe(202);
  const runJobId = (runStart.body as Record<string, unknown>).jobId as number;
  const runJob   = await waitForJob(runJobId);
  expect(runJob.status, `Run job failed: ${runJob.fail_reason ?? ""}`).toBe("done");

  // ── Extract metrics ────────────────────────────────────────────────────────
  const log        = ((await get(`/api/jobs/${runJobId}/log`)).body as Record<string, unknown>).log as string;
  const smapeMatch = log.match(/\[SMAPE\]\s+([\d.]+)/);
  const rmseMatch  = log.match(/\[RMSE\]\s+([\d.]+)/);
  expect(smapeMatch, "Run log has no [SMAPE] tag — cannot write a meaningful accuracy row").not.toBeNull();
  const smape    = parseFloat(smapeMatch![1]);
  const rmse     = rmseMatch ? parseFloat(rmseMatch[1]) : null;
  const accuracy = parseFloat(Math.max(0, Math.min(100, 100 - smape)).toFixed(2));

  // ── Write accuracy row ─────────────────────────────────────────────────────
  // dataset_name must be "energy_data" — that is what the Schedule Log UI
  // filters on: dataset_name.toLowerCase().includes("energy")
  const writeRes   = await post("/api/accuracy", {
    model_name:   "Chronos-2",
    dataset_name: "energy_data",
    smape,
    rmse,
    accuracy,
    job_id:       runJobId,
    train_job_id: trainJobId,
  });
  expect(writeRes.status).toBe(200);
  const accuracyRowId = (writeRes.body as Record<string, unknown>).id as number;

  try {
    // ── Schedule Log view ──────────────────────────────────────────────────
    await page.goto("/?pipeline");
    await expect(page.locator(".ph-hist-panel")).toBeVisible();

    // Wait for actual rows — not the loading placeholder
    await expect(page.locator("#ph-hist-tbody tr td").first()).toBeVisible({ timeout: 10_000 });
    await expect(page.locator("#ph-hist-tbody tr td").first()).not.toHaveText("Loading…");

    // Run pill must be present and reference the correct job ID
    const runPill = page.locator("#ph-hist-tbody .job-pill.run").filter({ hasText: `#${runJobId}` });
    await expect(runPill, `Run pill #${runJobId} not found — job_id may not have been saved to the accuracy row`).toBeVisible({ timeout: 8_000 });

    // Train pill must also be present
    const trainPill = page.locator("#ph-hist-tbody .job-pill.train").filter({ hasText: `#${trainJobId}` });
    await expect(trainPill, `Train pill #${trainJobId} not found — train_job_id may not have been saved`).toBeVisible();

    // Accuracy bar in the same row must have non-zero width
    const ourRow  = runPill.locator("xpath=ancestor::tr");
    const accFill = ourRow.locator(".acc-fill");
    await expect(accFill).toBeVisible();
    const widthPct = parseFloat(await accFill.evaluate(el => (el as HTMLElement).style.width));
    expect(widthPct, `Accuracy bar is 0px — accuracypercentage may be null or 0 (smape=${smape} accuracy=${accuracy})`).toBeGreaterThan(0);

    // Stat cards must show real values not "—"
    await expect(page.locator("#ph-stat-best"),  "Best accuracy stat card shows '—'").not.toHaveText("—");
    await expect(page.locator("#ph-stat-smape"), "Latest sMAPE stat card shows '—'").not.toHaveText("—");

    // ── Job pill navigation ────────────────────────────────────────────────
    await runPill.click();
    await expect(page.locator("#view-job")).toBeVisible({ timeout: 5_000 });
    await expect(page.locator("#job-view-id")).toHaveText(`#${runJobId}`);

    // Log box must have real content — not the placeholder or error message
    const logBox = page.locator("#log-box");
    await expect(logBox).not.toHaveText("> awaiting job…");
    await expect(logBox).not.toHaveText("> no log");
    await expect(logBox).not.toHaveText("> could not load job");
    const logContent = await logBox.textContent();
    expect(logContent?.length ?? 0, "Log box is empty after navigating from run pill").toBeGreaterThan(50);
  } finally {
    await del(`/api/accuracy/${accuracyRowId}`);
  }
}, { timeout: (JOB_CEIL * 2) + 60_000 });
