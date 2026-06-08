/**
 * tests/negative.spec.ts — focused negative path tests
 */
import { test, expect } from "@playwright/test";
import { post, get, del } from "./helpers";

// N1: POST /api/models — missing both fields
test("negative N1: POST /api/models with no body returns 400", async () => {
  const res = await post("/api/models", {});
  expect(res.status).toBe(400);
  expect((res.body as Record<string, unknown>).error).toBeTruthy();
});

// N2: POST /api/models — invalid path or path without a recognised config file
test("negative N2: POST /api/models with invalid model path returns 400", async () => {
  const res = await post("/api/models", {
    name: `bad_model_${Date.now()}`,
    path: "C:\\Windows\\System32",          // exists on Windows, but not on every test host
  });
  expect(res.status).toBe(400);
  expect((res.body as Record<string, unknown>).error).toMatch(/config|path does not exist/i);
});

// N3: POST /api/datasets — missing name
test("negative N3: POST /api/datasets with no name returns 400", async () => {
  const res = await post("/api/datasets", { path: "C:\\some\\path" });
  expect(res.status).toBe(400);
  expect((res.body as Record<string, unknown>).error).toBeTruthy();
});

// N4: POST /api/datasets — duplicate name returns 409
test("negative N4: POST /api/datasets with duplicate name returns 409", async () => {
  const name = `dup_ds_${Date.now()}`;
  const first = await post("/api/datasets", { name });
  expect(first.status).toBe(201);

  const second = await post("/api/datasets", { name });
  expect(second.status).toBe(409);

  // cleanup
  const id = (first.body as Record<string, unknown>).id as number;
  await del(`/api/datasets/${id}`);
});

// N5: GET /api/jobs/:id — non-existent job returns 404
test("negative N5: GET /api/jobs/999999 returns 404", async () => {
  const res = await get("/api/jobs/999999");
  expect(res.status).toBe(404);
});
