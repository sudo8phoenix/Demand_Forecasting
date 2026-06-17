import { expect, test } from "@playwright/test";
import { get, post } from "../helpers";

test.describe("api negative", () => {
  test("bad resource inputs return stable errors", async () => {
    const modelNoBody = await post(`/api/models`, {});
    expect(modelNoBody.status).toBe(400);

    const datasetNoName = await post(`/api/datasets`, { path: "/does/not/matter" });
    expect(datasetNoName.status).toBe(400);

    const validateMissing = await get(`/api/validate`);
    expect(validateMissing.status).toBe(200);
    expect((validateMissing.body as Record<string, unknown>).valid).toBe(false);
  });
});
