/**
 * tests/helpers.ts
 *
 * Shared utilities used by both api.spec.ts and ui.spec.ts.
 *
 *  - api()          — typed fetch wrapper against the launcher base URL
 *  - MockServer     — lightweight HTTP server that pretends to be Airflow + MinIO
 *  - seedModel()    — POST a model and return its id (skips file-system checks in CI)
 *  - seedDataset()  — POST a dataset and return its id
 *  - cleanup()      — delete rows seeded during a test so tests stay independent
 */

import http from 'http';
import { request as playwrightRequest } from '@playwright/test';

const BASE = `http://localhost:${process.env.LAUNCHER_PORT || '5557'}`;

// ── Typed API helper ──────────────────────────────────────────────────────────

export async function api(
  method: string,
  path: string,
  body?: unknown,
): Promise<{ status: number; body: unknown }> {
  const opts: RequestInit = {
    method,
    headers: { 'Content-Type': 'application/json' },
  };
  if (body !== undefined) opts.body = JSON.stringify(body);
  const res = await fetch(`${BASE}${path}`, opts);
  let parsed: unknown;
  try { parsed = await res.json(); } catch { parsed = null; }
  return { status: res.status, body: parsed };
}

export const get  = (path: string)                     => api('GET',    path);
export const post = (path: string, body: unknown)      => api('POST',   path, body);
export const del  = (path: string)                     => api('DELETE', path);
export const patch = (path: string, body: unknown)     => api('PATCH',  path, body);

export async function uploadForecastArtifact(jobId: number, bytes: Buffer) {
  const res = await fetch(`${BASE}/api/jobs/${jobId}/forecast.png`, {
    method: 'POST',
    headers: { 'Content-Type': 'image/png' },
    body: bytes,
  });
  let body: unknown = null;
  try { body = await res.json(); } catch {}
  return { status: res.status, body };
}

// ── Mock HTTP server (Airflow + MinIO stand-in) ───────────────────────────────

type Handler = (
  req: http.IncomingMessage,
  res: http.ServerResponse,
  body: string,
) => void;

export class MockServer {
  private server: http.Server;
  private handlers: Array<{ method: string; pattern: RegExp; fn: Handler }> = [];
  public requests: Array<{ method: string; url: string; body: string }> = [];

  constructor() {
    this.server = http.createServer((req, res) => {
      let raw = '';
      req.on('data', c => (raw += c));
      req.on('end', () => {
        this.requests.push({ method: req.method!, url: req.url!, body: raw });
        const match = this.handlers.find(
          h => h.method === req.method && h.pattern.test(req.url!),
        );
        if (match) {
          match.fn(req, res, raw);
        } else {
          // Default: return an empty 200 so the launcher doesn't hard-crash
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end('{}');
        }
      });
    });
  }

  on(method: string, pattern: RegExp, fn: Handler) {
    this.handlers.push({ method, pattern, fn });
    return this;
  }

  json(res: http.ServerResponse, status: number, data: unknown) {
    res.writeHead(status, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(data));
  }

  async listen(port: number): Promise<void> {
    return new Promise(resolve => this.server.listen(port, '127.0.0.1', resolve as () => void));
  }

  async close(): Promise<void> {
    return new Promise((resolve, reject) =>
      this.server.close(err => (err ? reject(err) : resolve())),
    );
  }

  reset() {
    this.requests = [];
  }
}

// ── Seed helpers ─────────────────────────────────────────────────────────────
// Models require a valid path on disk. In CI we register a dataset-only row
// and mark it as a known GluonTS dataset (empty path) which bypasses the
// filesystem check in POST /api/datasets. For models we need a real path.
// We use __dirname (the tests/ folder) which always exists and happens to
// contain no model.json — but we can skip model seeding for pure API tests
// that don't need to run inference.

export async function seedDataset(name: string, dpath = ''): Promise<number> {
  const r = await post('/api/datasets', { name, path: dpath });
  const b = r.body as Record<string, unknown>;
  if (!b.id) throw new Error(`seedDataset failed: ${JSON.stringify(b)}`);
  return b.id as number;
}

export async function cleanupDataset(id: number) {
  await del(`/api/datasets/${id}`);
}

export async function cleanupModel(id: number) {
  await del(`/api/models/${id}`);
}

export async function cleanupSchedule(id: number) {
  await del(`/api/schedules/${id}`);
}

// ── Wait helper ───────────────────────────────────────────────────────────────

export function sleep(ms: number) {
  return new Promise(resolve => setTimeout(resolve, ms));
}
