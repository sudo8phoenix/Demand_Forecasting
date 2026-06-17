import { expect, test } from "@playwright/test";
import { seedUiFixtures } from "../runtime-fixtures";

test.describe("ui resources", () => {
  let seeded: Awaited<ReturnType<typeof seedUiFixtures>>;

  test.beforeAll(async () => {
    seeded = await seedUiFixtures();
  });

  test.afterAll(async () => {
    await seeded.cleanup();
  });

  test.beforeEach(async ({ page }) => {
    await page.goto("/");
    await page.waitForLoadState("domcontentloaded");
  });

  test("model and dataset grids render seeded entries", async ({ page }) => {
    await page.locator("#nav-models").click();
    await expect(page.locator("#models-grid")).toContainText(seeded.model.name);

    await page.locator("#nav-datasets").click();
    await expect(page.locator("#datasets-grid")).toContainText(seeded.dataset.name);
  });

  test("add forms validate and version panel opens", async ({ page }) => {
    await page.locator("#nav-models").click();
    await page.locator("#model-add-name").fill("ui-inline-model");
    await page.locator("#model-add-path").fill("/missing/path");
    await page.getByRole("button", { name: "Add Model" }).click();
    await expect(page.locator("#models-grid")).toBeVisible();

    await page.locator("#nav-datasets").click();
    await page.locator("#dataset-add-name").fill("ui-inline-dataset");
    await page.locator("#dataset-add-path").fill("/missing/path");
    await page.getByRole("button", { name: "Add Dataset" }).click();
    await expect(page.locator("#datasets-grid")).toBeVisible();

    await page.locator("#nav-models").click();
    await page.locator(`#mcard-${seeded.model.id} .btn-versions-sm`).click();
    await expect(page.locator(`#mvp-${seeded.model.id}`)).toBeVisible();
  });
});
