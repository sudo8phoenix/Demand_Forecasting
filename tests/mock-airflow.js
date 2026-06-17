/**
 * mock-airflow.js
 * Lightweight mock of the Airflow REST API for CI and local testing.
 * Runs on port 9099. Responds to all endpoints the launcher calls.
 * No real Airflow or Docker required.
 */

const http = require("http");
const PORT = parseInt(process.env.MOCK_AIRFLOW_PORT || "9099", 10);

// In-memory DAG store — starts with the launcher system DAG
const DAGS = {
  launcher_pipeline: {
    dag_id:            "launcher_pipeline",
    is_paused:         false,
    schedule_interval: "0 8 * * *",
    description:       "Builds dataset, trains model, runs inference, records accuracy metrics",
    tags:              [{ name: "launcher" }, { name: "timeseries" }],
  },
  m5_inference: {
    dag_id:            "m5_inference",
    is_paused:         false,
    schedule_interval: null,
    description:       "M5 bundle ETL -> contract validation -> infer",
    tags:              [{ name: "launcher" }, { name: "m5" }, { name: "inference" }],
  },
};

// In-memory DAG runs
const DAG_RUNS = {
  launcher_pipeline: [{
    dag_run_id: "manual__2026-05-13T09:05:00+00:00",
    dag_id:     "launcher_pipeline",
    state:      "success",
    start_date: "2026-05-13T09:05:00+00:00",
    end_date:   "2026-05-13T09:35:12+00:00",
    conf:       {},
  }],
  m5_inference: [],
};

let runCounter = 1;

function send(res, status, body) {
  const json = JSON.stringify(body);
  res.writeHead(status, {
    "Content-Type":                "application/json",
    "Content-Length":              Buffer.byteLength(json),
    "Access-Control-Allow-Origin": "*",
  });
  res.end(json);
}

function parsePath(url) {
  return url.split("?")[0].replace(/\/+$/, "");
}

function readBody(req) {
  return new Promise((resolve) => {
    let data = "";
    req.on("data", chunk => (data += chunk));
    req.on("end", () => {
      try { resolve(JSON.parse(data)); }
      catch (_) { resolve({}); }
    });
  });
}

const server = http.createServer(async (req, res) => {
  const urlPath = parsePath(req.url);
  const method  = req.method.toUpperCase();

  // Health check
  if (urlPath === "/health" && method === "GET") {
    return send(res, 200, { status: "healthy" });
  }

  // OPTIONS preflight
  if (method === "OPTIONS") {
    res.writeHead(204, {
      "Access-Control-Allow-Origin":  "*",
      "Access-Control-Allow-Methods": "GET,POST,PATCH,DELETE",
      "Access-Control-Allow-Headers": "Content-Type,Authorization",
    });
    return res.end();
  }

  // GET /api/v1/dags
  if (urlPath === "/api/v1/dags" && method === "GET") {
    return send(res, 200, {
      dags:          Object.values(DAGS),
      total_entries: Object.keys(DAGS).length,
    });
  }

  // GET /api/v1/dags/~/dagRuns
  if (urlPath === "/api/v1/dags/~/dagRuns" && method === "GET") {
    const allRuns = Object.values(DAG_RUNS).flat();
    allRuns.sort((a, b) => new Date(b.start_date) - new Date(a.start_date));
    return send(res, 200, { dag_runs: allRuns, total_entries: allRuns.length });
  }

  // /api/v1/dags/:dagId/dagRuns/:dagRunId
  const dagRunMatch = urlPath.match(/^\/api\/v1\/dags\/([^/]+)\/dagRuns\/([^/]+)$/);
  if (dagRunMatch && method === "GET") {
    const dagId = dagRunMatch[1];
    const dagRunId = dagRunMatch[2];
    const run = (DAG_RUNS[dagId] || []).find((item) => item.dag_run_id === dagRunId);
    if (run) return send(res, 200, run);
    return send(res, 404, { detail: `DagRun ${dagRunId} not found for DAG ${dagId}` });
  }

  // /api/v1/dags/:dagId/dagRuns
  const dagRunsMatch = urlPath.match(/^\/api\/v1\/dags\/([^/]+)\/dagRuns$/);
  if (dagRunsMatch) {
    const dagId = dagRunsMatch[1];
    if (method === "GET") {
      return send(res, 200, {
        dag_runs:      DAG_RUNS[dagId] || [],
        total_entries: (DAG_RUNS[dagId] || []).length,
      });
    }
    if (method === "POST") {
      const body  = await readBody(req);
      const runId = `manual__mock_${Date.now()}_${runCounter++}`;
      const run   = {
        dag_run_id: runId,
        dag_id:     dagId,
        state:      "queued",
        start_date: new Date().toISOString(),
        end_date:   null,
        conf:       body.conf || {},
      };
      if (!DAG_RUNS[dagId]) DAG_RUNS[dagId] = [];
      DAG_RUNS[dagId].unshift(run);
      // Simulate completion after 2s
      setTimeout(() => {
        run.state    = "success";
        run.end_date = new Date().toISOString();
      }, 2000);
      return send(res, 200, run);
    }
  }

  // /api/v1/dags/:dagId
  const dagMatch = urlPath.match(/^\/api\/v1\/dags\/([^/]+)$/);
  if (dagMatch) {
    const dagId = dagMatch[1];
    if (method === "GET") {
      if (DAGS[dagId]) return send(res, 200, DAGS[dagId]);
      return send(res, 404, { detail: `DAG ${dagId} not found` });
    }
    if (method === "PATCH") {
      const body = await readBody(req);
      if (!DAGS[dagId]) {
        // New generated DAG being registered
        DAGS[dagId] = { dag_id: dagId, is_paused: false, ...body };
      } else {
        if (body.is_paused !== undefined) DAGS[dagId].is_paused = body.is_paused;
      }
      return send(res, 200, DAGS[dagId]);
    }
    if (method === "DELETE") {
      delete DAGS[dagId];
      delete DAG_RUNS[dagId];
      return send(res, 204, {});
    }
  }

  // 404 fallback
  console.log(`[mock-airflow] unhandled: ${method} ${urlPath}`);
  send(res, 404, { detail: `Not found: ${method} ${urlPath}` });
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`[mock-airflow] running on http://localhost:${PORT}`);
});
