import { expect, test } from "@playwright/test";
import { post, waitForJob } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test("e2e job detail direct url", async ({ page }) => {
  const fixtures = (await resolveLauncherFixtures()).fixtures!;
  const started = await post<{ jobId: number }>("/api/pipeline", {
    modelId: fixtures.modelId,
    datasetId: fixtures.datasetId,
    mode: "train",
    table: "energy_consumption",
    gluontsName: "electricity",
  });
  expect(started.status).toBe(200);
  await waitForJob(started.body.jobId, { timeoutMs: 8_000 });

  await page.goto(`/?job=${started.body.jobId}`);
  await expect(page.locator("#job-view-id")).toHaveText(`#${started.body.jobId}`);
  await expect(page.locator("#model-name")).toContainText(fixtures.modelName);
  await expect(page.locator("#info-estimators")).not.toHaveText(fixtures.modelName);
  await expect(page.locator("#log-box")).toBeVisible();
});
