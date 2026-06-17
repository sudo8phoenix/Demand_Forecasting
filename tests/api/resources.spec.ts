import { expect, test } from "@playwright/test";
import {
  cleanupStack,
  createTempDatasetFixture,
  createTempModelFixture,
  get,
  patch,
  post,
  registerDataset,
  registerModel,
  uploadMultipart,
} from "../helpers";

test.describe("api resources", () => {
  const stack = cleanupStack();

  test.afterAll(async () => {
    await stack.run();
  });

  test("models and datasets CRUD plus file inspection", async () => {
    const model = await registerModel(stack, { readme: "# model readme\n" });
    const dataset = await registerDataset(stack);

    const models = await get<Array<Record<string, unknown>>>("/api/models");
    expect(models.status).toBe(200);
    expect(models.body.some((row) => row.id === model.id)).toBe(true);

    const modelFiles = await get<{ files: string[] }>(`/api/model-files?modelPath=${encodeURIComponent(model.dir)}`);
    expect(modelFiles.status).toBe(200);
    expect(modelFiles.body.files).toContain("model.json");

    const modelReadme = await get<{ readme: string }>(`/api/model-readme?modelPath=${encodeURIComponent(model.dir)}`);
    expect(modelReadme.status).toBe(200);
    expect(modelReadme.body.readme).toContain("model readme");

    const requirements = await get<{ valid: boolean }>(
      `/api/model-requirements?modelId=${model.id}&datasetId=${dataset.id}`,
    );
    expect(requirements.status).toBe(200);
    expect(requirements.body.valid).toBe(true);

    const datasets = await get<Array<Record<string, unknown>>>("/api/datasets");
    expect(datasets.status).toBe(200);
    expect(datasets.body.some((row) => row.id === dataset.id)).toBe(true);

    const datasetInfo = await get<{ name: string }>(`/api/dataset-info?datasetId=${dataset.id}`);
    expect(datasetInfo.status).toBe(200);
    expect(datasetInfo.body.name).toBe(dataset.registeredName);

    const datasetFiles = await get<{ files: string[] }>(
      `/api/dataset-files?path=${encodeURIComponent(dataset.registeredPath)}`,
    );
    expect(datasetFiles.status).toBe(200);
    expect(datasetFiles.body.files).toContain("data.csv");
  });

  test("upload and upsert endpoints register fixtures", async () => {
    const uploadModel = createTempModelFixture({ name: "upload_model_fixture" });
    const uploadDataset = createTempDatasetFixture({ name: "upload_dataset_fixture" });
    stack.trackPath(uploadModel.dir);
    stack.trackPath(uploadDataset.dir);

    const modelUpload = await uploadMultipart<{ id: number }>(
      "/api/models/upload",
      { name: `upload_model_${Date.now()}` },
      [
        { name: "model.json", path: `${uploadModel.dir}/model.json`, type: "application/json" },
        { name: "train_wrapper.py", path: `${uploadModel.dir}/train_wrapper.py`, type: "text/plain" },
        { name: "run_wrapper.py", path: `${uploadModel.dir}/run_wrapper.py`, type: "text/plain" },
      ],
    );
    expect(modelUpload.status).toBe(201);
    stack.trackModel((modelUpload.body as { id: number }).id);

    const datasetUpload = await uploadMultipart<{ dataset: { id: number } }>(
      "/api/datasets/upload",
      { name: `upload_dataset_${Date.now()}` },
      [{ name: "data.csv", path: uploadDataset.file, type: "text/csv" }],
    );
    expect(datasetUpload.status).toBe(201);
    stack.trackDataset((datasetUpload.body as { dataset: { id: number } }).dataset.id);

    const upsertFixture = createTempDatasetFixture({ name: "upsert_dataset_fixture" });
    stack.trackPath(upsertFixture.dir);
    const upsert = await post<{ id: number }>("/api/datasets/upsert", {
      name: `upsert_dataset_${Date.now()}`,
      path: upsertFixture.file,
    });
    expect([200, 201]).toContain(upsert.status);
    stack.trackDataset((upsert.body as { id: number }).id);

    const updated = await patch<{ path: string }>(`/api/datasets/${(upsert.body as { id: number }).id}`, {
      test_path: upsertFixture.file,
    });
    expect(updated.status).toBe(200);
    expect(updated.body.path).toBe(upsertFixture.file);
  });
});
