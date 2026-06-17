import { expect, test } from "@playwright/test";
import {
  BASE,
  cleanupStack,
  get,
  post,
  waitForJob,
} from "../helpers";
import { isMinioReachable, resolveLauncherFixtures } from "../runtime-fixtures";

test.describe("api jobs", () => {
  const stack = cleanupStack();
  let minioReachable = false;

  test.beforeAll(async () => {
    minioReachable = await isMinioReachable();
  });

  test.afterAll(async () => {
    await stack.run();
  });

  test("pipeline job lifecycle and artifacts", async () => {
    const resolved = await resolveLauncherFixtures();
    expect(resolved.fixtures).toBeTruthy();
    const fixtures = resolved.fixtures!;

    const started = await post<{ jobId: number; dagRunId: string }>("/api/pipeline", {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
      mode: "train",
      table: "energy_consumption",
      gluontsName: "electricity",
    });
    expect(started.status).toBe(200);
    const jobId = started.body.jobId;

    const jobs = await get<{ jobs: Array<Record<string, unknown>> }>("/api/jobs?search=launcher_fixture");
    expect(jobs.status).toBe(200);
    expect(jobs.body.jobs.some((job) => job.id === jobId)).toBe(true);

    const resolvedJob = await get<{ jobId: number }>(
      `/api/jobs/resolve-airflow?dagId=launcher_pipeline&dagRunId=${encodeURIComponent(started.body.dagRunId)}`,
    );
    expect(resolvedJob.status).toBe(200);
    expect(resolvedJob.body.jobId).toBe(jobId);

    const job = await waitForJob(jobId, { timeoutMs: 8_000, intervalMs: 250 });
    expect(["done", "failed", "cancelled"]).toContain(String(job.status));

    const detail = await get<Record<string, unknown>>(`/api/jobs/${jobId}`);
    expect(detail.status).toBe(200);

    const log = await get<{ log: string; size: number }>(`/api/jobs/${jobId}/log`);
    expect(log.status).toBe(200);
    expect(typeof log.body.log).toBe("string");

    const progress = await get<{ percent: number }>(`/api/jobs/${jobId}/progress`);
    expect(progress.status).toBe(200);

    const forecastUpload = await fetch(`${BASE}/api/jobs/${jobId}/forecast.png`, {
      method: "POST",
      headers: { "Content-Type": "image/png" },
      body: Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    });
    expect(forecastUpload.status).toBe(minioReachable ? 200 : 500);

    const predictionsUpload = await fetch(`${BASE}/api/jobs/${jobId}/predictions.csv`, {
      method: "POST",
      headers: { "Content-Type": "text/csv" },
      body: "ds,prediction\n2024-01-01,1\n",
    });
    expect(predictionsUpload.status).toBe(minioReachable ? 200 : 500);

    if (forecastUpload.status === 200 && predictionsUpload.status === 200) {
      const forecastRead = await get(`/api/jobs/${jobId}/forecast.png`);
      expect(forecastRead.status).toBe(200);

      const predictionsRead = await get(`/api/jobs/${jobId}/predictions.csv`);
      expect(predictionsRead.status).toBe(200);

      const artifacts = await get<{ artifacts: Array<Record<string, unknown>> }>(`/api/jobs/${jobId}/forecast-artifacts`);
      expect(artifacts.status).toBe(200);
      expect(artifacts.body.artifacts.map((item) => item.artifact_kind).sort()).toEqual(["forecast", "predictions"]);

      const latest = await get<{ artifact: Record<string, unknown> }>(
        `/api/forecast-artifacts/latest?modelName=${encodeURIComponent(String(detail.body.model_name || ""))}&datasetName=${encodeURIComponent(String(detail.body.dataset || ""))}&jobType=pipeline`,
      );
      expect(latest.status).toBe(200);
      expect(latest.body.artifact.job_id).toBe(jobId);
    }

    const cancel = await post(`/api/jobs/${jobId}/cancel`, {});
    expect(cancel.status).toBe(200);
  });
});
