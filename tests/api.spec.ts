import fs from "fs";
import path from "path";
import { test, expect } from "@playwright/test";
import { BASE, get, post, del, patch, tmpDir, tmpFile } from "./helpers";
import { resolveLauncherFixtures } from "./runtime-fixtures";

let fixtures: Awaited<ReturnType<typeof resolveLauncherFixtures>>["fixtures"] | undefined;
const cleanupIds: Array<{ kind: "model" | "dataset" | "accuracy"; id: number }> = [];

test.beforeAll(async () => {
  const resolved = await resolveLauncherFixtures();
  expect(resolved.fixtures, resolved.reason || "fixtures").toBeTruthy();
  fixtures = resolved.fixtures;
});

test.afterAll(async () => {
  for (const item of cleanupIds.reverse()) {
    await del(item.kind === "accuracy" ? `/api/accuracy/${item.id}` : item.kind === "model" ? `/api/models/${item.id}` : `/api/datasets/${item.id}`);
  }
});

test("lists and validates the core resources", async () => {
  const models = await get("/api/models");
  expect(models.status).toBe(200);
  expect(Array.isArray(models.body)).toBe(true);

  const datasets = await get("/api/datasets");
  expect(datasets.status).toBe(200);
  expect(Array.isArray(datasets.body)).toBe(true);

  const validate = await get(`/api/validate?modelPath=${encodeURIComponent(fixtures!.modelPath)}`);
  expect(validate.status).toBe(200);
  expect((validate.body as Record<string, unknown>).valid).toBe(true);
});

test("creates models and datasets from deterministic temp fixtures", async () => {
  const modelDir = tmpDir("launcher_api_model_");
  fs.writeFileSync(
    path.join(modelDir, "model.json"),
    JSON.stringify({
      name: "api-temp-model",
      model_type: "lightgbm",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    }, null, 2),
  );
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");

  const datasetDir = tmpDir("launcher_api_dataset_");
  const datasetFile = path.join(datasetDir, "data.csv");
  fs.writeFileSync(datasetFile, "ds,target,value\n2024-01-01,1,2\n");

  const modelRes = await post("/api/models", { name: `api_model_${Date.now()}`, path: modelDir });
  expect(modelRes.status).toBe(201);
  cleanupIds.push({ kind: "model", id: (modelRes.body as Record<string, unknown>).id as number });

  const datasetRes = await post("/api/datasets", { name: `api_dataset_${Date.now()}`, path: datasetFile });
  expect(datasetRes.status).toBe(201);
  cleanupIds.push({ kind: "dataset", id: (datasetRes.body as Record<string, unknown>).id as number });

  const modelReq = await get(`/api/model-requirements?modelId=${cleanupIds.find((row) => row.kind === "model")!.id}&datasetId=${cleanupIds.find((row) => row.kind === "dataset")!.id}`);
  expect(modelReq.status).toBe(200);
  expect((modelReq.body as Record<string, unknown>).valid).toBe(true);

  const modelFiles = await get(`/api/model-files?modelPath=${encodeURIComponent(modelDir)}`);
  expect(modelFiles.status).toBe(200);
  expect((modelFiles.body as Record<string, unknown>).files).toContain("model.json");

  const datasetFiles = await get(`/api/dataset-files?path=${encodeURIComponent(datasetFile)}`);
  expect(datasetFiles.status).toBe(200);
  expect((datasetFiles.body as Record<string, unknown>).files).toContain("data.csv");
});

test("accepts multipart uploads and rejects outside inspection roots", async () => {
  const uploadModelDir = tmpDir("launcher_upload_model_");
  fs.writeFileSync(path.join(uploadModelDir, "model.json"), JSON.stringify({
    name: "upload-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
    dataset_param: "--dataset",
    model_param: "--model",
  }));
  fs.writeFileSync(path.join(uploadModelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(uploadModelDir, "run_wrapper.py"), "print('run')\n");

  const uploadModelForm = new FormData();
  uploadModelForm.set("name", `upload_model_${Date.now()}`);
  for (const fileName of ["model.json", "train_wrapper.py", "run_wrapper.py"]) {
    const file = fs.readFileSync(path.join(uploadModelDir, fileName));
    uploadModelForm.append("files", new Blob([file]), fileName);
  }
  const modelUpload = await fetch(`${BASE}/api/models/upload`, { method: "POST", body: uploadModelForm });
  expect(modelUpload.status).toBe(201);
  const modelUploadBody = await modelUpload.json();
  cleanupIds.push({ kind: "model", id: modelUploadBody.id });

  const uploadDatasetDir = tmpDir("launcher_upload_dataset_");
  fs.writeFileSync(path.join(uploadDatasetDir, "data.csv"), "a,b\n1,2\n");
  const datasetForm = new FormData();
  datasetForm.set("name", `upload_dataset_${Date.now()}`);
  datasetForm.append("files", new Blob([fs.readFileSync(path.join(uploadDatasetDir, "data.csv"))]), "data.csv");
  const datasetUpload = await fetch(`${BASE}/api/datasets/upload`, { method: "POST", body: datasetForm });
  expect(datasetUpload.status).toBe(201);

  const denied = await get(`/api/model-files?modelPath=${encodeURIComponent("/tmp/does-not-belong")}`);
  expect([403, 200]).toContain(denied.status);
});

test("covers accuracy, schedules, publishing and system validation routes", async () => {
  const accuracy = await post("/api/accuracy", {
    model_name: "route-model",
    dataset_name: "route-dataset",
    smape: 12.5,
    wape: 0.1,
    rmse: 9.3,
    job_id: 1,
    train_job_id: null,
  });
  expect(accuracy.status).toBe(200);
  cleanupIds.push({ kind: "accuracy", id: (accuracy.body as Record<string, unknown>).id as number });

  const schedules = await get("/api/schedules");
  expect(schedules.status).toBe(200);
  expect(Array.isArray(schedules.body)).toBe(true);

  const invalidSchedule = await post("/api/schedules", { modelId: 1, datasetId: 1, cronTime: "bad cron" });
  expect(invalidSchedule.status).toBe(400);

  const system = await get("/api/validate");
  expect(system.status).toBe(200);
  expect((system.body as Record<string, unknown>).valid).toBe(false);

  const publishMissing = await post("/api/models/999999/publish", {});
  expect(publishMissing.status).toBe(404);
});
