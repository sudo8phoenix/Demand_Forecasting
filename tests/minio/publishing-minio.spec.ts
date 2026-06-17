import { expect, test } from "@playwright/test";
import { cleanupStack, get, post, registerModel } from "../helpers";
import { isMinioReachable } from "../runtime-fixtures";

test.describe("minio publishing", () => {
  const stack = cleanupStack();
  let reachable = false;

  test.beforeAll(async () => {
    reachable = await isMinioReachable();
  });

  test.afterAll(async () => {
    await stack.run();
  });

  test("publish and version listing", async () => {
    test.skip(!reachable, "MinIO is not reachable");
    const model = await registerModel(stack, { readme: "# minio publish\n" });

    const publish = await post(`/api/models/${model.id}/publish`, { tag: "v1" });
    expect(publish.status).toBe(200);

    const versions = await get<{ latest: string; versions: Array<Record<string, unknown>> }>(`/api/models/${model.id}/versions`);
    expect(versions.status).toBe(200);
    expect(versions.body.latest).toBe("v1");

    const download = await get<{ files: Array<Record<string, unknown>> }>(`/api/models/${model.id}/versions/v1/download`);
    expect(download.status).toBe(200);

    const repair = await post(`/api/models/${model.id}/versions/repair`, {});
    expect(repair.status).toBe(200);
  });
});
