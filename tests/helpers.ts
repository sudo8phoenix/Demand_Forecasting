import fs from "fs";
import http from "http";
import os from "os";
import path from "path";

export const LAUNCHER_PORT = process.env.LAUNCHER_PORT || "5667";
export const BASE = `http://127.0.0.1:${LAUNCHER_PORT}`;

export async function api(
  method: string,
  route: string,
  body?: unknown,
  init: RequestInit = {},
): Promise<{ status: number; body: unknown; headers: Headers }> {
  const opts: RequestInit = {
    method,
    headers: { "Content-Type": "application/json", ...(init.headers || {}) },
    ...init,
  };
  if (body !== undefined) opts.body = typeof body === "string" ? body : JSON.stringify(body);
  const res = await fetch(`${BASE}${route}`, opts);
  let parsed: unknown = null;
  try {
    parsed = await res.json();
  } catch (_) {}
  return { status: res.status, body: parsed, headers: res.headers };
}

export const get = (route: string) => api("GET", route);
export const post = (route: string, body: unknown, init?: RequestInit) => api("POST", route, body, init);
export const patch = (route: string, body: unknown) => api("PATCH", route, body);
export const del = (route: string) => api("DELETE", route);

export async function cleanupModel(modelId: number | null | undefined) {
  if (!modelId) return;
  await del(`/api/models/${modelId}`);
}

export async function cleanupDataset(datasetId: number | null | undefined) {
  if (!datasetId) return;
  await del(`/api/datasets/${datasetId}`);
}

export async function cleanupAccuracy(accuracyId: number | null | undefined) {
  if (!accuracyId) return;
  await del(`/api/accuracy/${accuracyId}`);
}

export async function uploadForecastArtifact(jobId: number, bytes: Buffer) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/forecast.png`, {
    method: "POST",
    headers: { "Content-Type": "image/png" },
    body: bytes,
  });
  let body: unknown = null;
  try {
    body = await res.json();
  } catch (_) {}
  return { status: res.status, body };
}

export function tmpDir(prefix: string) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

export function tmpFile(name: string, contents: string | Buffer) {
  const dir = tmpDir("launcher_file_");
  const file = path.join(dir, name);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, contents);
  return file;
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

type Handler = (req: http.IncomingMessage, res: http.ServerResponse, body: string) => void;

export class MockServer {
  private server: http.Server;
  private handlers: Array<{ method: string; pattern: RegExp; fn: Handler }> = [];
  public requests: Array<{ method: string; url: string; body: string }> = [];

  constructor() {
    this.server = http.createServer((req, res) => {
      let raw = "";
      req.on("data", (chunk) => (raw += chunk));
      req.on("end", () => {
        this.requests.push({ method: req.method || "", url: req.url || "", body: raw });
        const match = this.handlers.find((h) => h.method === req.method && h.pattern.test(req.url || ""));
        if (match) {
          match.fn(req, res, raw);
          return;
        }
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end("{}");
      });
    });
  }

  on(method: string, pattern: RegExp, fn: Handler) {
    this.handlers.push({ method, pattern, fn });
    return this;
  }

  json(res: http.ServerResponse, status: number, data: unknown) {
    res.writeHead(status, { "Content-Type": "application/json" });
    res.end(JSON.stringify(data));
  }

  async listen(port: number) {
    return new Promise<void>((resolve) => this.server.listen(port, "127.0.0.1", resolve));
  }

  async close() {
    return new Promise<void>((resolve, reject) =>
      this.server.close((err) => (err ? reject(err) : resolve())),
    );
  }

  reset() {
    this.requests = [];
  }
}
