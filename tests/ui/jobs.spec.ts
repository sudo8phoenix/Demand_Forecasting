import { expect, test } from "@playwright/test";
import { post, waitForJob } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test.describe("ui jobs", () => {
  test("job list, search, pagination and detail navigation work", async ({ page }) => {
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

    await page.goto("/");
    await page.locator("#nav-list").click();
    await expect(page.locator("#jobs-count")).toBeVisible();
    await expect(page.locator("#jobs-pager-info")).toBeVisible();

    await page.locator("#search-input").fill("launcher_fixture");
    await expect(page.locator("#jobs-tbody")).toContainText("launcher_fixture");

    await page.locator("#jobs-tbody tr").first().click();
    await expect(page.locator("#view-job")).toHaveClass(/active/);
    await expect(page.locator("#log-box")).toBeVisible();
    await page.locator(".btn-back").click();
    await expect(page.locator("#view-list")).toHaveClass(/active/);
  });
});
