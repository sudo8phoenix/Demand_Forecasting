import fs from "fs";
import path from "path";
import { expect, test } from "@playwright/test";
import { cleanupStack, createTrackedTempDir, post } from "../helpers";

test.describe("api m5", () => {
  const stack = cleanupStack();

  function createM5BundleFixture(name: string) {
    const dir = createTrackedTempDir("datasets", name);
    fs.writeFileSync(path.join(dir, "calendar.csv"), "date\n2024-01-01\n");
    fs.writeFileSync(path.join(dir, "sell_prices.csv"), "id,price\nitem_1,1.0\n");
    fs.writeFileSync(path.join(dir, "sales_train_validation.csv"), "id,d_1\nitem_1,1\n");
    stack.trackPath(dir);
    return dir;
  }

  test.afterAll(async () => {
    await stack.run();
  });

  test("validation for missing inputs and model type", async () => {
    const missingDataset = await post(`/api/m5/trigger`, { modelType: "lightgbm", conf: {} });
    expect(missingDataset.status).toBe(400);

    const invalidModelType = await post(`/api/m5/trigger`, {
      modelType: "bogus",
      bundlePath: "/does/not/exist",
    });
    expect(invalidModelType.status).toBe(400);

    const missingModelInference = await post(`/api/m5/trigger`, {
      conf: { mode: "inference" },
      datasetId: 999999,
      modelId: 999999,
    });
    expect(missingModelInference.status).toBe(404);
  });

  test("chronos zero-shot flips train to inference and invalid bundle path is rejected", async () => {
    const bundlePath = createM5BundleFixture("valid_m5_bundle");
    const chronos = await post<{ conf: Record<string, unknown>; dag_id: string }>(`/api/m5/trigger`, {
      modelType: "chronos_2",
      conf: { mode: "train" },
      bundlePath,
    });
    expect(chronos.status).toBe(200);
    expect(chronos.body.dag_id).toBe("m5_inference");
    expect(chronos.body.conf.mode).toBe("inference");

    const invalidBundleDir = createTrackedTempDir("datasets", "invalid_m5_bundle");
    stack.trackPath(invalidBundleDir);
    fs.writeFileSync(path.join(invalidBundleDir, "notes.txt"), "missing required M5 files\n");
    const invalidBundle = await post(`/api/m5/trigger`, {
      modelType: "lightgbm",
      bundlePath: invalidBundleDir,
    });
    expect(invalidBundle.status).toBe(502);
  });
});
