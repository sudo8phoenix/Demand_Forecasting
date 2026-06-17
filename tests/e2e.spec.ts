import { expect, test, Page } from "@playwright/test";
import { get, post, del } from "./helpers";
import { resolveLauncherFixtures } from "./runtime-fixtures";

let fixtures: Awaited<ReturnType<typeof resolveLauncherFixtures>>["fixtures"] | undefined;
const cleanup: Array<{ kind: "model" | "dataset"; id: number }> = [];

async function waitForJob(jobId: number, timeoutMs = 20_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const res = await get(`/api/jobs/${jobId}`);
    expect(res.status).toBe(200);
    const job = res.body as Record<string, unknown>;
    if (job.status !== "running") return job;
    await new Promise((resolve) => setTimeout(resolve, 500));
  }
  throw new Error(`Timed out waiting for job ${jobId}`);
}

async function goTo(page: Page, selector: string) {
  await page.locator(selector).click();
  await page.waitForLoadState("domcontentloaded");
}

test.beforeAll(async () => {
  const resolved = await resolveLauncherFixtures();
  expect(resolved.fixtures, resolved.reason || "fixtures").toBeTruthy();
  fixtures = resolved.fixtures;
});

test.afterAll(async () => {
  for (const row of cleanup.reverse()) {
    await del(row.kind === "model" ? `/api/models/${row.id}` : `/api/datasets/${row.id}`);
  }
});

test("runs the launcher pipeline end to end with the mock Airflow backend", async ({ page }) => {
  const pipeline = await post("/api/pipeline", {
    modelId: fixtures!.modelId,
    datasetId: fixtures!.datasetId,
    mode: "train",
    table: "energy_consumption",
    gluontsName: "electricity",
  });
  expect(pipeline.status).toBe(200);
  const jobId = (pipeline.body as Record<string, unknown>).jobId as number;

  const job = await waitForJob(jobId);
  expect(["running", "done"]).toContain(job.status);

  await page.goto("/");
  await goTo(page, "#nav-list");
  await page.locator("#search-input").fill(String(fixtures!.modelName));
  await page.waitForTimeout(500);
  await expect(page.locator("#jobs-tbody")).toContainText(String(fixtures!.modelName));

  const row = page.locator("#jobs-tbody tr").first();
  await row.click();
  await page.waitForTimeout(250);
  await expect(page.locator("#view-job")).toHaveClass(/active/);
  await expect(page.locator("#log-box")).toBeVisible();
});
