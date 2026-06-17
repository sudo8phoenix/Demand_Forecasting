import { expect, test } from "@playwright/test";
import { get, post, waitForJob } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test.describe("api security", () => {
  test("path traversal and invalid ids are rejected cleanly", async () => {
    const fixtures = (await resolveLauncherFixtures()).fixtures!;

    const badModelPath = await get(`/api/model-files?modelPath=${encodeURIComponent("../")}`);
    expect(badModelPath.status).toBe(403);

    const badDatasetPath = await get(`/api/dataset-files?path=${encodeURIComponent("../")}`);
    expect(badDatasetPath.status).toBe(403);

    const invalidJob = await get(`/api/jobs/not-a-number`);
    expect(invalidJob.status).toBe(404);

    const invalidProgress = await get(`/api/jobs/not-a-number/progress`);
    expect(invalidProgress.status).toBe(200);

    const traversalDownload = await get(
      `/api/models/${fixtures.modelId}/versions/v1/files/${encodeURIComponent("../../etc/passwd")}`,
    );
    expect(traversalDownload.status).toBe(400);
  });

  test("logs do not expose obvious secret patterns", async () => {
    const fixtures = (await resolveLauncherFixtures()).fixtures!;
    const started = await post<{ jobId: number }>("/api/pipeline", {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
      mode: "train",
      table: "energy_consumption",
      gluontsName: "electricity",
    });
    expect(started.status).toBe(200);
    await waitForJob(started.body.jobId, { timeoutMs: 8_000, intervalMs: 250 });
    const log = await get<{ log: string }>(`/api/jobs/${started.body.jobId}/log`);
    expect(log.status).toBe(200);
    for (const pattern of [/MINIO_SECRET_KEY=/i, /AIRFLOW_PASSWORD=/i, /API_KEY=/i]) {
      expect(pattern.test(log.body.log || "")).toBe(false);
    }
  });
});
