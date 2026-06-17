import fs from "fs";
import path from "path";
import { get, post, tmpDir } from "./helpers";

export type LauncherFixtures = {
  modelId: number;
  datasetId: number;
  modelPath: string;
  datasetPath: string;
  modelName: string;
  datasetName: string;
};

function repoPath(...parts: string[]) {
  return path.resolve(__dirname, "..", ...parts);
}

function fallbackTempModel() {
  const dir = tmpDir("launcher_model_");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(
    path.join(dir, "model.json"),
    JSON.stringify({
      name: "temp-fixture-model",
      model_type: "lightgbm",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    }, null, 2),
  );
  fs.writeFileSync(path.join(dir, "train_wrapper.py"), "print('train fixture')\n");
  fs.writeFileSync(path.join(dir, "run_wrapper.py"), "print('run fixture')\n");
  return dir;
}

function fallbackTempDataset() {
  const dir = tmpDir("launcher_dataset_");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "data.csv"), "ds,target,value\n2024-01-01,1,2\n");
  return dir;
}

function firstExistingPath(candidates: Array<string>, fallback: () => string) {
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return fallback();
}

export async function resolveLauncherFixtures(): Promise<{ fixtures?: LauncherFixtures; reason?: string }> {
  const modelName = process.env.TEST_MODEL_NAME || "rf02";
  const datasetName =
    process.env.TEST_DATASET_NAME && process.env.TEST_DATASET_NAME !== "m5_bundle"
      ? process.env.TEST_DATASET_NAME
      : "launcher_fixture_dataset";
  const modelCandidates = process.env.TEST_MODEL_PATH
    ? [path.resolve(process.env.TEST_MODEL_PATH)]
    : [
        repoPath("models", "rf02"),
        repoPath("models", "random-forest-146"),
        repoPath("models", "lightgbm-validation-model-hyper"),
        repoPath("models", "lightgbm-validation-model-ntr"),
      ];
  const datasetCandidates = process.env.TEST_DATASET_PATH
    ? [path.resolve(process.env.TEST_DATASET_PATH)]
    : [
        repoPath("datasets", "m5_bundle"),
        repoPath("datasets", "m5bundle"),
      ];
  const modelPath = firstExistingPath(modelCandidates, fallbackTempModel);
  const datasetPath = firstExistingPath(datasetCandidates, fallbackTempDataset);

  if (!fs.existsSync(modelPath)) return { reason: `Test model path does not exist: ${modelPath}` };
  if (!fs.existsSync(datasetPath)) return { reason: `Test dataset path does not exist: ${datasetPath}` };

  const datasetRes = await post("/api/datasets/upsert", { name: datasetName, path: datasetPath });
  if (![200, 201].includes(datasetRes.status)) {
    return { reason: `Could not upsert dataset fixture (HTTP ${datasetRes.status})` };
  }
  const datasetId = (datasetRes.body as Record<string, unknown>).id as number | undefined;
  if (!datasetId) return { reason: "Dataset fixture did not return an id" };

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
    if (!modelId) return { reason: `Could not resolve model fixture (HTTP ${createRes.status})` };
  }

  return { fixtures: { modelId, datasetId, modelPath, datasetPath, modelName, datasetName } };
}

export async function isMinioReachable(): Promise<boolean> {
  const Minio = require("minio");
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
