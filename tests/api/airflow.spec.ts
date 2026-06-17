import { expect, test } from "@playwright/test";
import { cleanupStack, del, get, patch, post } from "../helpers";
import { resolveLauncherFixtures } from "../runtime-fixtures";

test.describe("api airflow", () => {
  const stack = cleanupStack();

  test.afterAll(async () => {
    await stack.run();
  });

  test("lists and manages generated dags", async () => {
    const fixtures = (await resolveLauncherFixtures()).fixtures!;

    const list = await get<Array<Record<string, unknown>>>("/api/airflow/dags");
    expect(list.status).toBe(200);
    expect(list.body.some((dag) => dag.dag_id === "launcher_pipeline")).toBe(true);

    const created = await post<{ dag_id: string }>("/api/airflow/dags", {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
      cron: "0 8 * * *",
      description: "generated dag",
    });
    expect(created.status).toBe(201);
    stack.trackDag(created.body.dag_id);

    const patched = await patch(`/api/airflow/dags/${created.body.dag_id}/schedule`, { cron: "15 9 * * *" });
    expect(patched.status).toBe(200);

    const triggered = await post(`/api/airflow/dags/${created.body.dag_id}/trigger`, { conf: { smoke: true } });
    expect(triggered.status).toBe(200);

    const paused = await patch(`/api/airflow/dags/${created.body.dag_id}/pause`, { paused: true });
    expect(paused.status).toBe(200);

    const registry = await get<Array<Record<string, unknown>>>("/api/airflow/registry");
    expect(registry.status).toBe(200);
    expect(registry.body.some((row) => row.dag_id === created.body.dag_id)).toBe(true);
  });

  test("validation and delete behavior", async () => {
    const fixtures = (await resolveLauncherFixtures()).fixtures!;

    const missingFields = await post(`/api/airflow/dags`, {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
    });
    expect(missingFields.status).toBe(400);

    const invalidCron = await post(`/api/airflow/dags`, {
      modelId: fixtures.modelId,
      datasetId: fixtures.datasetId,
      cron: "bad cron",
    });
    expect(invalidCron.status).toBe(400);

    const invalidPatch = await patch(`/api/airflow/dags/launcher_pipeline/schedule`, { cron: "bad cron" });
    expect(invalidPatch.status).toBe(400);

    const protectedDelete = await del(`/api/airflow/dags/launcher_pipeline`);
    expect(protectedDelete.status).toBe(403);

    const missingDelete = await del(`/api/airflow/dags/nonexistent_dag_suite`);
    expect(missingDelete.status).toBe(404);
  });
});
