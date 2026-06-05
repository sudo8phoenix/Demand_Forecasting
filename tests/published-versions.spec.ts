import { test, expect } from "@playwright/test";
import { PassThrough, Readable } from "stream";

const {
  buildPublishedVersionFileUrl,
  listPublishedVersionFiles,
  streamPublishedVersionFile,
  validatePublishedRelativePath,
} = require("../server.js");

function makeReq(host = "localhost:5557") {
  return {
    protocol: "http",
    get(name: string) {
      if (name === "host") return host;
      if (name === "x-forwarded-proto") return "";
      return "";
    },
  };
}

function makeResponse() {
  const res = new PassThrough() as PassThrough & {
    headers: Record<string, string>;
    statusCode: number;
    body?: unknown;
    headersSent?: boolean;
    setHeader: (name: string, value: string) => void;
    status: (code: number) => typeof res;
    json: (payload: unknown) => typeof res;
  };
  res.headers = {};
  res.statusCode = 200;
  res.setHeader = (name, value) => {
    res.headers[name] = value;
    res.headersSent = true;
  };
  res.status = (code) => {
    res.statusCode = code;
    return res;
  };
  res.json = (payload) => {
    res.body = payload;
    res.end(JSON.stringify(payload));
    return res;
  };
  return res;
}

function readAll(stream: PassThrough) {
  return new Promise<Buffer>((resolve, reject) => {
    const chunks: Buffer[] = [];
    stream.on("data", chunk => chunks.push(Buffer.from(chunk)));
    stream.on("end", () => resolve(Buffer.concat(chunks)));
    stream.on("error", reject);
  });
}

test.describe("Published version downloads", () => {
  test("version file listings expose launcher-backed URLs and keep zip routes separate", async () => {
    const req = makeReq();
    const files = await listPublishedVersionFiles(
      req,
      12,
      "chronos-2",
      "v3",
      async () => ([
        { name: "chronos-2/v3/model.joblib", size: 11 },
        { name: "chronos-2/v3/nested/config.json", size: 7 },
        { name: "chronos-2/v3/finetuned/private.bin", size: 99 },
      ]),
    );

    expect(files).toEqual([
      {
        name: "model.joblib",
        size: 11,
        url: "http://localhost:5557/api/models/12/versions/v3/files/model.joblib",
      },
      {
        name: "nested/config.json",
        size: 7,
        url: "http://localhost:5557/api/models/12/versions/v3/files/nested/config.json",
      },
    ]);
    expect(files.every((file: { url: string }) => !file.url.includes("minio"))).toBe(true);
    expect(files.every((file: { url: string }) => !file.url.endsWith("/zip"))).toBe(true);
  });

  test("launcher-backed file URL builder encodes nested paths", async () => {
    const url = buildPublishedVersionFileUrl(makeReq("launcher.test:8080"), 9, "v1.2", "folder name/meta file.json");
    expect(url).toBe("http://launcher.test:8080/api/models/9/versions/v1.2/files/folder%20name/meta%20file.json");
  });

  test("streamPublishedVersionFile returns an attachment for an existing file", async () => {
    const res = makeResponse();
    const bodyDone = readAll(res);
    const ok = await streamPublishedVersionFile(
      res,
      "chronos-2",
      "v2",
      "nested/config.json",
      {
        async statObject() { return { size: 17 }; },
        async getObject() { return Readable.from([Buffer.from('{"ok":true}\n')]); },
      },
    );

    expect(ok).toBe(true);
    const body = await bodyDone;
    expect(res.statusCode).toBe(200);
    expect(res.headers["Content-Type"]).toBe("application/json; charset=utf-8");
    expect(res.headers["Content-Disposition"]).toBe('attachment; filename="config.json"');
    expect(res.headers["Content-Length"]).toBe("17");
    expect(body.toString("utf8")).toContain('"ok":true');
  });

  test("streamPublishedVersionFile returns 404 for a missing object", async () => {
    const res = makeResponse();
    const bodyDone = readAll(res);
    const ok = await streamPublishedVersionFile(
      res,
      "chronos-2",
      "v2",
      "missing.bin",
      {
        async statObject() {
          const error = new Error("missing") as Error & { code?: string };
          error.code = "NoSuchKey";
          throw error;
        },
        async getObject() { throw new Error("should not be called"); },
      },
    );

    expect(ok).toBe(false);
    expect(res.statusCode).toBe(404);
    const body = JSON.parse((await bodyDone).toString("utf8"));
    expect(body.error).toMatch(/not found/i);
  });

  test("published file path validation rejects traversal and hidden finetuned objects", async () => {
    expect(validatePublishedRelativePath("../meta.json")).toMatchObject({ ok: false, status: 400 });
    expect(validatePublishedRelativePath("%2E%2E%2Fmeta.json")).toMatchObject({ ok: false, status: 400 });
    expect(validatePublishedRelativePath("finetuned/model.bin")).toMatchObject({ ok: false, status: 404 });
    expect(validatePublishedRelativePath("nested/model.joblib")).toEqual({
      ok: true,
      relativePath: "nested/model.joblib",
    });
  });
});

test.describe("Published version UI links", () => {
  test("rendered file download links point to the launcher backend instead of minio", async ({ page }) => {
    await page.route("**/api/models", async route => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify([{ id: 321, name: "Chronos-2", path: "/tmp/model" }]),
      });
    });
    await page.route("**/api/models/321/versions", async route => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          latest: "v4",
          versions: [
            {
              tag: "v4",
              publishedAt: "2026-06-05T12:00:00.000Z",
              notes: "",
              files: [
                {
                  name: "model.joblib",
                  size: 1024,
                  url: "http://localhost:5557/api/models/321/versions/v4/files/model.joblib",
                },
              ],
            },
          ],
          vlatest: [],
        }),
      });
    });

    await page.goto("/downloads.html");
    await page.waitForLoadState("domcontentloaded");
    await page.selectOption("#model-sel", "321");

    const link = page.locator('a[href*="/api/models/321/versions/v4/files/model.joblib"]').first();
    await expect(link).toBeVisible();
    await expect(link).toHaveAttribute("href", /\/api\/models\/321\/versions\/v4\/files\/model\.joblib$/);
    await expect(link).not.toHaveAttribute("href", /minio/i);
  });
});
