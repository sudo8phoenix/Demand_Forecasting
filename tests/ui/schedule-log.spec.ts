import { expect, test } from "@playwright/test";
import { cleanupStack, createAccuracyRow, post } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test.describe("ui schedule log", () => {
  const stack = cleanupStack();

  test.afterAll(async () => {
    await stack.run();
  });

  test("empty state stays clean and seeded rows show stats", async ({ page }) => {
    await page.goto("/?pipeline");
    await page.locator("#nav-pipeline").click();
    await expect(page.locator("#ph-stat-best")).not.toContainText("NaN");
    await expect(page.locator("#ph-stat-smape")).not.toContainText("undefined");

    const fixtures = (await resolveLauncherFixtures()).fixtures!;
    const started = await post<{ jobId: number }>("/api/pipeline", {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
      mode: "train",
      table: "energy_consumption",
      gluontsName: "electricity",
    });
    expect(started.status).toBe(200);

    await createAccuracyRow(stack, {
      model_name: fixtures.modelName,
      dataset_name: "energy_data",
      smape: 10,
      wape: 1,
      rmse: 2,
      job_id: started.body.jobId,
      train_job_id: null,
    });
    await createAccuracyRow(stack, {
      model_name: fixtures.modelName,
      dataset_name: "other_dataset",
      smape: 20,
      wape: 1,
      rmse: 2,
      job_id: started.body.jobId + 1,
      train_job_id: null,
    });

    await page.reload();
    await page.locator("#nav-pipeline").click();
    await page.selectOption("#ar-filter-model", fixtures.modelName);
    await page.selectOption("#ar-filter-dataset", "energy_data");
    await expect(page.locator("#ph-stat-best")).not.toHaveText("—");
    await expect(page.locator("#ph-hist-tbody")).toContainText("energy_data");
    await expect(page.locator("#ph-hist-tbody")).not.toContainText("other_dataset");
    await page.locator("#ph-hist-tbody .job-pill").first().click();
    await expect(page.locator("#view-job")).toHaveClass(/active/);
  });
});
