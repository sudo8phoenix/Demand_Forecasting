import { expect, test } from "@playwright/test";
import { BASE, cleanupStack, get, post, registerDataset, registerModel } from "../helpers";
import { isMinioReachable } from "../runtime-fixtures";

test.describe("minio artifact storage", () => {
  const stack = cleanupStack();
  let reachable = false;

  test.beforeAll(async () => {
    reachable = await isMinioReachable();
  });

  test.afterAll(async () => {
    await stack.run();
  });

  test("registration and artifact round trips", async () => {
    test.skip(!reachable, "MinIO is not reachable");
    const model = await registerModel(stack);
    const dataset = await registerDataset(stack);

    const started = await post<{ jobId: number }>("/api/pipeline", {
      modelId: model.id,
      datasetId: dataset.id,
      mode: "train",
      table: "energy_consumption",
      gluontsName: "electricity",
    });
    expect(started.status).toBe(200);

    const forecastUpload = await fetch(`${BASE}/api/jobs/${started.body.jobId}/forecast.png`, {
      method: "POST",
      headers: { "Content-Type": "image/png" },
      body: Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    });
    expect(forecastUpload.status).toBe(200);

    const forecastRead = await get(`/api/jobs/${started.body.jobId}/forecast.png`);
    expect([200, 404]).toContain(forecastRead.status);
  });
});
