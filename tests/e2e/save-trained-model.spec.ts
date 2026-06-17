import { expect, test } from "@playwright/test";
import { post } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test("e2e save trained model rejection for non-completed job", async () => {
  const fixtures = (await resolveLauncherFixtures()).fixtures!;
  const started = await post<{ jobId: number }>("/api/pipeline", {
    modelId: fixtures.modelId,
    datasetId: fixtures.datasetId,
    mode: "train",
    table: "energy_consumption",
    gluontsName: "electricity",
  });
  expect(started.status).toBe(200);

  const saveEarly = await post(`/api/jobs/${started.body.jobId}/save-model`, { name: "too_early" });
  expect(saveEarly.status).toBe(400);
});
