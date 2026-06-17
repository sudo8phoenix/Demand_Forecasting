import { expect, test } from "@playwright/test";
import { cleanupStack, createSchedule, post, patch, get } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test.describe("api schedules", () => {
  const stack = cleanupStack();

  test.afterAll(async () => {
    await stack.run();
  });

  test("create, list, patch, run and delete schedules", async () => {
    const fixtures = (await resolveLauncherFixtures()).fixtures!;
    const created = await createSchedule(stack, {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
      cronTime: "0 8 * * *",
    });

    const list = await get<Array<Record<string, unknown>>>("/api/schedules");
    expect(list.status).toBe(200);
    expect(list.body.some((row) => row.id === created.id)).toBe(true);

    const patched = await patch<Record<string, unknown>>(`/api/schedules/${created.id}`, {
      enabled: false,
      cronTime: "15 9 * * *",
    });
    expect(patched.status).toBe(200);
    expect(patched.body.cron_time).toBe("15 9 * * *");

    const runById = await post(`/api/schedules/${created.id}/run`, {});
    expect(runById.status).toBe(200);

    const runInline = await post(`/api/schedule/run`, {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
    });
    expect(runInline.status).toBe(200);
  });

  test("validation rejects bad cron and missing references", async () => {
    const fixtures = (await resolveLauncherFixtures()).fixtures!;

    const invalidCron = await post(`/api/schedules`, {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
      cronTime: "bad cron",
    });
    expect(invalidCron.status).toBe(400);

    const missingModel = await post(`/api/schedules`, {
      modelId: 999999,
      datasetId: fixtures.datasetId,
      cronTime: "0 8 * * *",
    });
    expect(missingModel.status).toBe(400);

    const missingDataset = await post(`/api/schedules`, {
      modelId: fixtures.modelId,
      datasetId: 999999,
      cronTime: "0 8 * * *",
    });
    expect(missingDataset.status).toBe(400);
  });
});
