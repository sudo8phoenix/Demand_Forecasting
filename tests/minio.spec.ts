import fs from "fs";
import path from "path";
import { expect, test } from "@playwright/test";
import { BASE, del, isMinioReachable, tmpDir } from "./helpers";

let modelId = 0;
let datasetId = 0;

test.beforeAll(async () => {
  if (!(await isMinioReachable())) test.skip(true, "MinIO not reachable");
});

test.afterAll(async () => {
  if (modelId) await del(`/api/models/${modelId}`);
  if (datasetId) await del(`/api/datasets/${datasetId}`);
});

test("uploads model and dataset assets and publishes a version", async () => {
  const modelDir = tmpDir("launcher_minio_model_");
  fs.writeFileSync(path.join(modelDir, "model.json"), JSON.stringify({
    name: "minio-model",
    model_type: "lightgbm",
    train_script: "train_wrapper.py",
    run_script: "run_wrapper.py",
    dataset_param: "--dataset",
    model_param: "--model",
  }));
  fs.writeFileSync(path.join(modelDir, "train_wrapper.py"), "print('train')\n");
  fs.writeFileSync(path.join(modelDir, "run_wrapper.py"), "print('run')\n");

  const modelUpload = await fetch(`${BASE}/api/models/upload`, {
    method: "POST",
    body: (() => {
      const form = new FormData();
      form.set("name", `minio_model_${Date.now()}`);
      for (const fileName of ["model.json", "train_wrapper.py", "run_wrapper.py"]) {
        form.append("files", new Blob([fs.readFileSync(path.join(modelDir, fileName))]), fileName);
      }
      return form;
    })(),
  });
  expect(modelUpload.status).toBe(201);
  const modelBody = await modelUpload.json();
  modelId = modelBody.id;

  const datasetDir = tmpDir("launcher_minio_dataset_");
  fs.writeFileSync(path.join(datasetDir, "data.csv"), "ds,target\n2024-01-01,1\n");
  const datasetUpload = await fetch(`${BASE}/api/datasets/upload`, {
    method: "POST",
    body: (() => {
      const form = new FormData();
      form.set("name", `minio_dataset_${Date.now()}`);
      form.append("files", new Blob([fs.readFileSync(path.join(datasetDir, "data.csv"))]), "data.csv");
      return form;
    })(),
  });
  expect(datasetUpload.status).toBe(201);
  const datasetBody = await datasetUpload.json();
  datasetId = datasetBody.dataset.id;

  const publish = await fetch(`${BASE}/api/models/${modelId}/publish`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tag: "v1" }),
  });
  expect(publish.status).toBe(200);

  const versions = await fetch(`${BASE}/api/models/${modelId}/versions`);
  expect(versions.status).toBe(200);
  const body = await versions.json();
  expect(body.latest).toBe("v1");
});
