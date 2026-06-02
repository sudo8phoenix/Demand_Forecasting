import { test, expect } from "@playwright/test";
import { resolveLauncherFixtures } from "./runtime-fixtures";
import { get, post, sleep } from "./helpers";

async function waitForJob(jobId: number, timeoutMs = 180000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const res = await get(`/api/jobs/${jobId}`);
    if (res.status !== 200) {
      throw new Error(`Could not fetch job ${jobId} (HTTP ${res.status})`);
    }
    const job = res.body as Record<string, unknown>;
    if (job.status !== "running") return job;
    await sleep(1000);
  }
  throw new Error(`Timed out waiting for job ${jobId}`);
}

test("job detail shows validated model metadata instead of echoing the model name into estimators", async ({ page }) => {
  const { fixtures, reason } = await resolveLauncherFixtures();
  test.skip(!fixtures, reason || "launcher fixtures unavailable");

  const runStart = await post("/api/run", {
    modelId: fixtures!.modelId,
    datasetId: fixtures!.datasetId,
    extraArgs: "--num_samples 1 --num_series 2",
  });
  expect(runStart.status).toBe(202);
  const jobId = (runStart.body as Record<string, unknown>).jobId as number;

  const job = await waitForJob(jobId);
  expect(["done", "failed", "cancelled"]).toContain(String(job.status));

  await page.goto(`/?job=${jobId}`);
  await expect(page.locator("#view-job")).toBeVisible();
  await expect(page.locator("#job-view-id")).toHaveText(`#${jobId}`);
  await expect(page.locator("#model-name")).toHaveText(fixtures!.modelName);
  await expect(page.locator("#model-hint")).toContainText(`Loaded: ${fixtures!.modelName}`);
  await expect(page.locator("#model-trigger .cs-label")).toHaveText(fixtures!.modelName);
  await expect(page.locator("#info-estimators")).not.toHaveText(fixtures!.modelName);
});
