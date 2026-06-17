import path from "path";
import { expect } from "@playwright/test";
import {
  cleanupStack,
  createTempDatasetFixture,
  createTempModelFixture,
  ensureTestRoots,
  get,
  post,
} from "./helpers";

export type LauncherFixtures = {
  modelId: number;
  datasetId: number;
  modelPath: string;
  datasetPath: string;
  modelName: string;
  datasetName: string;
};

const MODEL_NAME = "launcher_fixture_model";
const DATASET_NAME = "launcher_fixture_dataset";
let cached: LauncherFixtures | null = null;

function repoRelative(...parts: string[]) {
  return path.resolve(__dirname, "..", ...parts);
}

function resolveLocalFixturePaths() {
  const modelFixture = createTempModelFixture({ name: MODEL_NAME, readme: "# Fixture model\n" });
  const datasetFixture = createTempDatasetFixture({ name: DATASET_NAME });
  return {
    modelPath: modelFixture.dir,
    datasetPath: datasetFixture.file,
  };
}

async function ensureDataset(datasetPath: string) {
  const upsert = await post(`/api/datasets/upsert`, { name: DATASET_NAME, path: datasetPath });
  expect([200, 201]).toContain(upsert.status);
  return (upsert.body as { id: number }).id;
}

async function ensureModel(modelPath: string) {
  const models = await get<Array<Record<string, unknown>>>(`/api/models`);
  expect(models.status).toBe(200);
  const existing = (models.body || []).find((row) => row.name === MODEL_NAME && row.path === modelPath);
  if (existing?.id) return Number(existing.id);

  const created = await post(`/api/models`, { name: MODEL_NAME, path: modelPath });
  if (created.status === 201) return Number((created.body as { id: number }).id);
  if (created.status === 409) {
    const retry = await get<Array<Record<string, unknown>>>(`/api/models`);
    expect(retry.status).toBe(200);
    const resolved = (retry.body || []).find((row) => row.name === MODEL_NAME);
    if (resolved?.id) return Number(resolved.id);
  }
  throw new Error(`Could not register fixture model: HTTP ${created.status}`);
}

export async function resolveLauncherFixtures(): Promise<{ fixtures?: LauncherFixtures; reason?: string }> {
  if (cached) return { fixtures: cached };
  ensureTestRoots();

  try {
    const { modelPath, datasetPath } = resolveLocalFixturePaths();
    const datasetId = await ensureDataset(datasetPath);
    const modelId = await ensureModel(modelPath);
    cached = {
      modelId,
      datasetId,
      modelPath,
      datasetPath,
      modelName: MODEL_NAME,
      datasetName: DATASET_NAME,
    };
    return { fixtures: cached };
  } catch (error) {
    return { reason: (error as Error).message };
  }
}

export async function seedUiFixtures() {
  const stack = cleanupStack();
  const model = createTempModelFixture({ name: `ui_model_${Date.now()}`, readme: "# UI fixture\n" });
  const dataset = createTempDatasetFixture({ name: `ui_dataset_${Date.now()}` });
  stack.trackPath(model.dir);
  stack.trackPath(dataset.dir);

  const modelRes = await post<{ id: number }>("/api/models", { name: model.name, path: model.dir });
  expect(modelRes.status).toBe(201);
  stack.trackModel((modelRes.body as { id: number }).id);

  const datasetRes = await post<{ id: number }>("/api/datasets", {
    name: dataset.name,
    path: dataset.file,
  });
  expect(datasetRes.status).toBe(201);
  stack.trackDataset((datasetRes.body as { id: number }).id);

  return {
    cleanup: () => stack.run(),
    model: { ...model, id: (modelRes.body as { id: number }).id },
    dataset: { ...dataset, id: (datasetRes.body as { id: number }).id },
  };
}

export async function isMinioReachable() {
  try {
    const Minio = require("minio");
    const client = new Minio.Client({
      endPoint: process.env.MINIO_ENDPOINT ?? "localhost",
      port: parseInt(process.env.MINIO_PORT ?? "9000", 10),
      useSSL: false,
      accessKey: process.env.MINIO_ACCESS_KEY ?? "minioadmin",
      secretKey: process.env.MINIO_SECRET_KEY ?? "minioadmin",
    });
    await client.listBuckets();
    return true;
  } catch {
    return false;
  }
}

export const TEST_DB_PATH = repoRelative("tests", ".tmp", "test.db");
