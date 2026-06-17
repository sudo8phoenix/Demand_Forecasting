import fs from "fs";
import path from "path";
import { expect, test, Page } from "@playwright/test";
import { get, post, del, tmpDir } from "./helpers";

const created: Array<{ kind: "model" | "dataset"; id: number }> = [];

function trackErrors(page: Page) {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  return errors;
}

async function goTo(page: Page, selector: string) {
  await page.locator(selector).click();
  await page.waitForTimeout(200);
}

test.beforeAll(async () => {
  const modelDir = tmpDir("launcher_ui_model_");
  fs.writeFileSync(
    path.join(modelDir, "model.json"),
    JSON.stringify({
      name: "ui-temp-model",
      model_type: "lightgbm",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    }, null, 2),
  );
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");
  const model = await post("/api/models", { name: `ui_model_${Date.now()}`, path: modelDir });
  created.push({ kind: "model", id: (model.body as Record<string, unknown>).id as number });

  const datasetDir = tmpDir("launcher_ui_dataset_");
  const datasetPath = path.join(datasetDir, "data.csv");
  fs.writeFileSync(datasetPath, "ds,target\n2024-01-01,1\n");
  const dataset = await post("/api/datasets", { name: `ui_dataset_${Date.now()}`, path: datasetPath });
  created.push({ kind: "dataset", id: (dataset.body as Record<string, unknown>).id as number });
});

test.afterAll(async () => {
  for (const row of created.reverse()) {
    await del(row.kind === "model" ? `/api/models/${row.id}` : `/api/datasets/${row.id}`);
  }
});

test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await page.waitForLoadState("domcontentloaded");
});

test("loads the shell without page errors", async ({ page }) => {
  const errors = trackErrors(page);
  await expect(page).toHaveTitle("Simultaneous Predictive AI Launcher");
  await expect(page.locator("#sidebar")).toBeVisible();
  await expect(page.locator("#nav-models")).toBeVisible();
  await expect(page.locator("#nav-datasets")).toBeVisible();
  await expect(page.locator("#nav-list")).toBeVisible();
  expect(errors).toHaveLength(0);
});

test("navigates between primary views and collapses the sidebar", async ({ page }) => {
  await goTo(page, "#nav-models");
  await expect(page.locator("#view-models")).toHaveClass(/active/);
  await goTo(page, "#nav-datasets");
  await expect(page.locator("#view-datasets")).toHaveClass(/active/);
  await goTo(page, "#nav-list");
  await expect(page.locator("#view-list")).toHaveClass(/active/);
  await page.locator("#btn-collapse").click();
  await expect(page.locator("#sidebar")).toHaveClass(/collapsed/);
});

test("renders seeded models and datasets in the grid views", async ({ page }) => {
  await goTo(page, "#nav-models");
  await expect(page.locator("#models-grid")).toContainText("ui_model");
  await goTo(page, "#nav-datasets");
  await expect(page.locator("#datasets-grid")).toContainText("ui_dataset");
});

test("search and list views stay functional", async ({ page }) => {
  await goTo(page, "#nav-list");
  const search = page.locator("#search-input");
  await expect(search).toBeVisible();
  await search.fill("ui_");
  await page.waitForTimeout(300);
  await expect(page.locator("#jobs-count")).toContainText("job");
  await expect(page.locator("#jobs-tbody")).toBeAttached();
});
