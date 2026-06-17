import { expect, test } from "@playwright/test";

async function clickAndWait(page, selector: string) {
  await page.locator(selector).click();
  await page.waitForFunction((viewId) => document.querySelector(viewId)?.classList.contains("active"), selector.replace("#nav-", "#view-"));
}

test.describe("ui shell", () => {
  test.beforeEach(async ({ page }) => {
    await page.goto("/");
    await page.waitForLoadState("domcontentloaded");
  });

  test("title, sidebar, navigation and collapse work", async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));

    await expect(page).toHaveTitle("Simultaneous Predictive AI Launcher");
    await expect(page.locator("#sidebar")).toBeVisible();
    await expect(page.locator("#nav-models")).toBeVisible();
    await expect(page.locator("#nav-datasets")).toBeVisible();
    await expect(page.locator("#nav-list")).toBeVisible();
    await expect(page.locator("#nav-schedules")).toBeVisible();

    await clickAndWait(page, "#nav-models");
    await clickAndWait(page, "#nav-datasets");
    await clickAndWait(page, "#nav-list");
    await clickAndWait(page, "#nav-pipeline");

    await page.locator("#btn-collapse").click();
    await expect(page.locator("#sidebar")).toHaveClass(/collapsed/);
    expect(errors).toEqual([]);
  });
});
