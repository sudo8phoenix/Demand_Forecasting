import fs from "fs";
import path from "path";
import * as Minio from "minio";
import { get, post } from "./helpers";

export type LauncherFixtures = {
  modelId: number;
  datasetId: number;
  modelPath: string;
  datasetPath: string;
  modelName: string;
  datasetName: string;
};

export async function resolveLauncherFixtures(): Promise<{ fixtures?: LauncherFixtures; reason?: string }> {
  const modelName = process.env.TEST_MODEL_NAME || "Chronos-2";
  const datasetName = process.env.TEST_DATASET_NAME || "australian_electricity_demand";
  const modelPath = path.resolve(
    process.env.TEST_MODEL_PATH || path.join(__dirname, "..", "models", "amazon-chronos-2"),
  );
  const datasetPath = path.resolve(
    process.env.TEST_DATASET_PATH || path.join(__dirname, "..", "airflow-launcher", "dags", "australian_demand.csv"),
  );

  if (!fs.existsSync(modelPath)) {
    return { reason: `Test model path does not exist: ${modelPath}` };
  }
  if (!fs.existsSync(datasetPath)) {
    return { reason: `Test dataset path does not exist: ${datasetPath}` };
  }

  const datasetRes = await post("/api/datasets/upsert", { name: datasetName, path: datasetPath });
  if (![200, 201].includes(datasetRes.status)) {
    return { reason: `Could not upsert dataset fixture (HTTP ${datasetRes.status})` };
  }
  const datasetId = (datasetRes.body as Record<string, unknown>).id as number | undefined;
  if (!datasetId) {
    return { reason: "Dataset fixture did not return an id" };
  }

  const modelsRes = await get("/api/models");
  if (modelsRes.status !== 200 || !Array.isArray(modelsRes.body)) {
    return { reason: `Could not list models (HTTP ${modelsRes.status})` };
  }
  const existing = (modelsRes.body as Array<Record<string, unknown>>).find(
    (row) => row.name === modelName && path.resolve(String(row.path || "")) === modelPath,
  );

  let modelId = existing?.id as number | undefined;
  if (!modelId) {
    const createRes = await post("/api/models", { name: modelName, path: modelPath });
    if (createRes.status === 201) {
      modelId = (createRes.body as Record<string, unknown>).id as number | undefined;
    } else if (createRes.status === 409) {
      const retry = await get("/api/models");
      if (retry.status === 200 && Array.isArray(retry.body)) {
        modelId = (retry.body as Array<Record<string, unknown>>).find((row) => row.name === modelName)?.id as number | undefined;
      }
    }
    if (!modelId) {
      return { reason: `Could not resolve model fixture (HTTP ${createRes.status})` };
    }
  }

  return {
    fixtures: { modelId, datasetId, modelPath, datasetPath, modelName, datasetName },
  };
}

export async function isMinioReachable(): Promise<boolean> {
  const client = new Minio.Client({
    endPoint: process.env.MINIO_ENDPOINT ?? "localhost",
    port: parseInt(process.env.MINIO_PORT ?? "9000", 10),
    useSSL: false,
    accessKey: process.env.MINIO_ACCESS_KEY ?? "minioadmin",
    secretKey: process.env.MINIO_SECRET_KEY ?? "minioadmin",
  });
  try {
    await client.listBuckets();
    return true;
  } catch (_) {
    return false;
  }
}
