import { expect, test } from "@playwright/test";
import { BASE, cleanupStack, get, post, registerModel } from "../helpers";
import { isMinioReachable } from "../runtime-fixtures";

test.describe("api publishing", () => {
  const stack = cleanupStack();
  let minioReachable = false;

  test.beforeAll(async () => {
    minioReachable = await isMinioReachable();
  });

  test.afterAll(async () => {
    await stack.run();
  });

  test("graceful non-minio behavior and invalid path handling", async () => {
    const model = await registerModel(stack, { readme: "# publish me\n" });

    const publishMissing = await post(`/api/models/999999/publish`, { tag: "v1" });
    expect(publishMissing.status).toBe(404);

    const publish = await post(`/api/models/${model.id}/publish`, { tag: "v1" });
    expect(publish.status).toBe(minioReachable ? 200 : 503);

    const versionsMissing = await get(`/api/models/999999/versions`);
    expect(versionsMissing.status).toBe(404);

    const invalidFile = await get(`/api/models/${model.id}/versions/v1/files/${encodeURIComponent("../secret.txt")}`);
    expect(invalidFile.status).toBe(400);

    const repairMissing = await post(`/api/models/999999/versions/repair`, {});
    expect(repairMissing.status).toBe(404);

    const deleteLatest = await fetch(`${BASE}/api/models/${model.id}/versions/vlatest`, {
      method: "DELETE",
    });
    expect(deleteLatest.status).toBe(400);
  });
});
