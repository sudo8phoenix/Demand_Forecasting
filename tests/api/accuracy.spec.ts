import { expect, test } from "@playwright/test";
import { cleanupStack, createAccuracyRow, get, post } from "../helpers";

test.describe("api accuracy", () => {
  const stack = cleanupStack();

  test.afterAll(async () => {
    await stack.run();
  });

  test("list, filter, create and delete rows", async () => {
    const rowId = await createAccuracyRow(stack, {
      model_name: "accuracy_model",
      dataset_name: "accuracy_dataset",
      smape: 12.5,
      wape: 1.1,
      rmse: 2.2,
      job_id: 42,
      train_job_id: null,
    });

    const recent = await get<Array<Record<string, unknown>>>("/api/accuracy");
    expect(recent.status).toBe(200);
    expect(recent.body.some((row) => row.id === rowId)).toBe(true);

    const all = await get<Array<Record<string, unknown>>>("/api/accuracy/all");
    expect(all.status).toBe(200);
    expect(all.body.some((row) => row.id === rowId)).toBe(true);

    const byModel = await get<Array<Record<string, unknown>>>("/api/accuracy/model/accuracy_model");
    expect(byModel.status).toBe(200);
    expect(byModel.body.some((row) => row.id === rowId)).toBe(true);
  });

  test("smape boundaries stay in display range", async () => {
    const cases = [
      { smape: 0, min: 99.9, max: 100 },
      { smape: 100, min: 0, max: 0.1 },
      { smape: 150, min: 0, max: 0.1 },
      { smape: 99.9999, min: 0, max: 0.1 },
      { smape: 0.0001, min: 99.9, max: 100 },
    ];

    const createdRows: Array<{ id: number; min: number; max: number }> = [];
    for (const item of cases) {
      const created = await post<{ id: number }>("/api/accuracy", {
        model_name: `smape_${item.smape}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        dataset_name: "energy_data",
        smape: item.smape,
        wape: null,
        rmse: null,
        job_id: 0,
        train_job_id: null,
      });
      expect(created.status).toBe(200);
      stack.trackAccuracy(created.body.id);
      createdRows.push({ id: created.body.id, min: item.min, max: item.max });
    }

    const rows = await get<Array<Record<string, unknown>>>("/api/accuracy/all");
    expect(rows.status).toBe(200);
    for (const item of createdRows) {
      const row = rows.body.find((entry) => entry.id === item.id);
      expect(row).toBeTruthy();
      expect(Number(row!.accuracypercentage)).toBeGreaterThanOrEqual(item.min);
      expect(Number(row!.accuracypercentage)).toBeLessThanOrEqual(item.max);
    }
  });

  test("required fields validation", async () => {
    const missingModel = await post("/api/accuracy", { dataset_name: "x" });
    expect(missingModel.status).toBe(400);

    const missingDataset = await post("/api/accuracy", { model_name: "x" });
    expect(missingDataset.status).toBe(400);
  });
});
