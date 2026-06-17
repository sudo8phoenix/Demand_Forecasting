import { expect, test } from "@playwright/test";
import { post, waitForJob } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test("e2e launcher pipeline", async ({ page }) => {
  const fixtures = (await resolveLauncherFixtures()).fixtures!;
  const started = await post<{ jobId: number }>("/api/pipeline", {
    modelId: fixtures.modelId,
    datasetId: fixtures.datasetId,
    mode: "train",
    table: "energy_consumption",
    gluontsName: "electricity",
  });
  expect(started.status).toBe(200);

  await page.goto("/");
  await page.locator("#nav-list").click();
  await page.locator("#search-input").fill(fixtures.modelName);
  await expect(page.locator("#jobs-tbody")).toContainText(fixtures.modelName);
  await page.locator("#jobs-tbody tr").first().click();
  await expect(page.locator("#view-job")).toHaveClass(/active/);
  await expect(page.locator("#log-box")).toBeVisible();
  await expect(page.locator("#metric-status")).toBeVisible();
  await waitForJob(started.body.jobId, { timeoutMs: 8_000 });
});
