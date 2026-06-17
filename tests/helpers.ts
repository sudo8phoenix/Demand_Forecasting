import fs from "fs";
import path from "path";
import { expect } from "@playwright/test";

export const LAUNCHER_PORT = process.env.LAUNCHER_PORT || "5557";
export const BASE = `http://127.0.0.1:${LAUNCHER_PORT}`;
export const TEST_ROOT = path.join(__dirname, ".tmp");
export const MODELS_ROOT = path.join(TEST_ROOT, "models");
export const DATASETS_ROOT = path.join(TEST_ROOT, "datasets");
export const LOGS_ROOT = path.join(TEST_ROOT, "logs");

type ApiResult<T = unknown> = { status: number; body: T; headers: Headers; response: Response };
type ApiBody = BodyInit | null | undefined;
type CleanupTask = { label: string; run: () => Promise<void> | void };
type UploadFile = { name: string; path?: string; contents?: Buffer | string; type?: string };
type WaitForJobOptions = {
  timeoutMs?: number;
  intervalMs?: number;
  doneStatuses?: string[];
};
type TempModelFixtureOptions = { name?: string; modelType?: string; readme?: string };
type TempDatasetFixtureOptions = { name?: string; rows?: string[]; fileName?: string };

function ensureDir(dir: string) {
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function safeName(value: string) {
  return String(value || "")
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "") || "fixture";
}

function uniqueName(prefix: string) {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

export function ensureTestRoots() {
  for (const dir of [TEST_ROOT, MODELS_ROOT, DATASETS_ROOT, LOGS_ROOT]) ensureDir(dir);
}

export function createTrackedTempDir(kind: "models" | "datasets" | "logs" | "tmp", prefix: string) {
  ensureTestRoots();
  const root = kind === "models"
    ? MODELS_ROOT
    : kind === "datasets"
      ? DATASETS_ROOT
      : kind === "logs"
        ? LOGS_ROOT
        : TEST_ROOT;
  return fs.mkdtempSync(path.join(root, `${safeName(prefix)}_`));
}

async function parseResponseBody(response: Response) {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

export async function api<T = unknown>(
  method: string,
  route: string,
  body?: unknown,
  init: RequestInit = {},
): Promise<ApiResult<T>> {
  const headers = new Headers(init.headers || {});
  let payload: ApiBody;

  if (body === undefined) {
    payload = init.body;
  } else if (
    typeof FormData !== "undefined" && body instanceof FormData ||
    typeof Blob !== "undefined" && body instanceof Blob ||
    typeof ArrayBuffer !== "undefined" && body instanceof ArrayBuffer ||
    typeof URLSearchParams !== "undefined" && body instanceof URLSearchParams ||
    Buffer.isBuffer(body) ||
    typeof body === "string"
  ) {
    payload = body as ApiBody;
  } else {
    if (!headers.has("Content-Type")) headers.set("Content-Type", "application/json");
    payload = JSON.stringify(body);
  }

  const response = await fetch(`${BASE}${route}`, {
    ...init,
    method,
    headers,
    body: payload,
  });

  return {
    status: response.status,
    body: await parseResponseBody(response) as T,
    headers: response.headers,
    response,
  };
}

export const get = <T = unknown>(route: string, init?: RequestInit) => api<T>("GET", route, undefined, init);
export const post = <T = unknown>(route: string, body?: unknown, init?: RequestInit) => api<T>("POST", route, body, init);
export const patch = <T = unknown>(route: string, body?: unknown, init?: RequestInit) => api<T>("PATCH", route, body, init);
export const del = <T = unknown>(route: string, init?: RequestInit) => api<T>("DELETE", route, undefined, init);

export async function uploadMultipart<T = unknown>(
  route: string,
  fields: Record<string, string> = {},
  files: UploadFile[] = [],
) {
  const form = new FormData();
  for (const [key, value] of Object.entries(fields)) form.set(key, value);
  for (const file of files) {
    const contents = file.path ? fs.readFileSync(file.path) : Buffer.from(file.contents ?? "");
    form.append("files", new Blob([contents], { type: file.type || "application/octet-stream" }), file.name);
  }
  return api<T>("POST", route, form);
}

export async function poll<T>(
  label: string,
  fn: () => Promise<T>,
  predicate: (value: T) => boolean,
  timeoutMs = 20_000,
  intervalMs = 250,
) {
  const deadline = Date.now() + timeoutMs;
  let lastValue: T | undefined;
  while (Date.now() < deadline) {
    lastValue = await fn();
    if (predicate(lastValue)) return lastValue;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error(`Timed out waiting for ${label}`);
}

export async function waitForJob(jobId: number, options: WaitForJobOptions = {}) {
  const doneStatuses = options.doneStatuses || ["done", "failed", "cancelled"];
  const job = await poll(
    `job ${jobId}`,
    async () => {
      const res = await get<Record<string, unknown>>(`/api/jobs/${jobId}`);
      expect(res.status).toBe(200);
      return res.body;
    },
    (value) => doneStatuses.includes(String((value as Record<string, unknown>).status || "")),
    options.timeoutMs ?? 25_000,
    options.intervalMs ?? 250,
  );
  return job as Record<string, unknown>;
}

export async function expectHealthyServer() {
  const res = await get("/");
  expect(res.status).toBe(200);
}

export function cleanupStack() {
  const tasks: CleanupTask[] = [];
  return {
    push(label: string, run: CleanupTask["run"]) {
      tasks.push({ label, run });
    },
    trackModel(id: number | null | undefined) {
      if (!id) return;
      tasks.push({
        label: `model:${id}`,
        run: async () => {
          const res = await del(`/api/models/${id}`);
          if (![200, 404].includes(res.status)) throw new Error(`delete model ${id} -> ${res.status}`);
        },
      });
    },
    trackDataset(id: number | null | undefined) {
      if (!id) return;
      tasks.push({
        label: `dataset:${id}`,
        run: async () => {
          const res = await del(`/api/datasets/${id}`);
          if (![200, 404].includes(res.status)) throw new Error(`delete dataset ${id} -> ${res.status}`);
        },
      });
    },
    trackAccuracy(id: number | null | undefined) {
      if (!id) return;
      tasks.push({
        label: `accuracy:${id}`,
        run: async () => {
          const res = await del(`/api/accuracy/${id}`);
          if (![200, 404].includes(res.status)) throw new Error(`delete accuracy ${id} -> ${res.status}`);
        },
      });
    },
    trackSchedule(id: number | null | undefined) {
      if (!id) return;
      tasks.push({
        label: `schedule:${id}`,
        run: async () => {
          const res = await del(`/api/schedules/${id}`);
          if (![200, 404].includes(res.status)) throw new Error(`delete schedule ${id} -> ${res.status}`);
        },
      });
    },
    trackDag(dagId: string | null | undefined) {
      if (!dagId) return;
      tasks.push({
        label: `dag:${dagId}`,
        run: async () => {
          const res = await del(`/api/airflow/dags/${encodeURIComponent(dagId)}`);
          if (![200, 404].includes(res.status)) throw new Error(`delete dag ${dagId} -> ${res.status}`);
        },
      });
    },
    trackPath(filePath: string | null | undefined) {
      if (!filePath) return;
      const resolved = path.resolve(filePath);
      const allowed = [
        TEST_ROOT,
        MODELS_ROOT,
        DATASETS_ROOT,
        LOGS_ROOT,
      ].some((root) => resolved === root || resolved.startsWith(`${root}${path.sep}`));
      if (!allowed) throw new Error(`Refusing to clean path outside tests/.tmp: ${resolved}`);
      tasks.push({
        label: `path:${resolved}`,
        run: () => fs.rmSync(resolved, { recursive: true, force: true }),
      });
    },
    async run() {
      const failures: string[] = [];
      for (const task of [...tasks].reverse()) {
        try {
          await task.run();
        } catch (error) {
          failures.push(`${task.label}: ${(error as Error).message}`);
        }
      }
      tasks.length = 0;
      if (failures.length) throw new Error(failures.join("; "));
    },
  };
}

export function createTempModelFixture(options: TempModelFixtureOptions = {}) {
  const dir = createTrackedTempDir("models", options.name || "model");
  const name = options.name || uniqueName("model");
  fs.writeFileSync(
    path.join(dir, "model.json"),
    JSON.stringify({
      name,
      model_type: options.modelType || "lightgbm",
      train_script: "train_wrapper.py",
      run_script: "run_wrapper.py",
      dataset_param: "--dataset",
      model_param: "--model",
    }, null, 2),
  );
  fs.writeFileSync(path.join(dir, "train_wrapper.py"), "print('train fixture')\n");
  fs.writeFileSync(path.join(dir, "run_wrapper.py"), "print('run fixture')\n");
  if (options.readme) fs.writeFileSync(path.join(dir, "README.md"), options.readme);
  return { dir, name };
}

export function createTempDatasetFixture(options: TempDatasetFixtureOptions = {}) {
  const dir = createTrackedTempDir("datasets", options.name || "dataset");
  const name = options.name || uniqueName("dataset");
  const fileName = options.fileName || "data.csv";
  const file = path.join(dir, fileName);
  const rows = options.rows || ["ds,target,value", "2024-01-01,1,2", "2024-01-02,2,3"];
  fs.writeFileSync(file, `${rows.join("\n")}\n`);
  return { dir, file, name };
}

export async function registerModel(stack: ReturnType<typeof cleanupStack>, options: TempModelFixtureOptions = {}) {
  const fixture = createTempModelFixture(options);
  stack.trackPath(fixture.dir);
  const name = options.name || uniqueName("api_model");
  const res = await post<{ id: number }>("/api/models", { name, path: fixture.dir });
  expect(res.status).toBe(201);
  stack.trackModel((res.body as { id: number }).id);
  return { ...fixture, id: (res.body as { id: number }).id, registeredName: name };
}

export async function registerDataset(
  stack: ReturnType<typeof cleanupStack>,
  options: TempDatasetFixtureOptions & { directoryPath?: boolean } = {},
) {
  const fixture = createTempDatasetFixture(options);
  stack.trackPath(fixture.dir);
  const name = options.name || uniqueName("api_dataset");
  const payloadPath = options.directoryPath ? fixture.dir : fixture.file;
  const res = await post<{ id: number }>("/api/datasets", { name, path: payloadPath });
  expect(res.status).toBe(201);
  stack.trackDataset((res.body as { id: number }).id);
  return { ...fixture, id: (res.body as { id: number }).id, registeredName: name, registeredPath: payloadPath };
}

export async function createAccuracyRow(
  stack: ReturnType<typeof cleanupStack>,
  payload: Record<string, unknown>,
) {
  const res = await post<{ id: number }>("/api/accuracy", payload);
  expect(res.status).toBe(200);
  stack.trackAccuracy((res.body as { id: number }).id);
  return (res.body as { id: number }).id;
}

export async function createSchedule(
  stack: ReturnType<typeof cleanupStack>,
  payload: Record<string, unknown>,
) {
  const res = await post<{ id: number }>("/api/schedules", payload);
  expect(res.status).toBe(201);
  stack.trackSchedule((res.body as { id: number }).id);
  return res.body as { id: number };
}
