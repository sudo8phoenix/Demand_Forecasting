import { defineConfig, devices } from "@playwright/test";
import * as path from "path";
const launcherPort = process.env.LAUNCHER_PORT || "5557";
const airflowPort = process.env.MOCK_AIRFLOW_PORT || "9099";
export default defineConfig({
  testDir: "./tests",
  timeout: 300_000,             // global ceiling — covers the 240s Test 3 needs
  fullyParallel: false,         // sequential — tests share server state
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  workers: 1,                   // one worker — avoid SQLite write races
  reporter: [
    ["html", { open: "never" }],
    ["list"],
  ],
  use: {
    baseURL:           `http://127.0.0.1:${launcherPort}`,
    trace:             "on-first-retry",
    screenshot:        "only-on-failure",
    video:             "on-first-retry",
    actionTimeout:     10000,
    navigationTimeout: 15000,
  },
  projects: [
    {
      name: "chromium",
      use:  { ...devices["Desktop Chrome"] },
    },
    {
      name: "chromium-minio",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: process.env.SKIP_WEB_SERVER
    ? undefined
    : [
        // 1. Mock Airflow — must start before the Node server
        {
          command:             "node tests/mock-airflow.js",
          url:                 `http://127.0.0.1:${airflowPort}/health`,
          reuseExistingServer: false,
          timeout:             10000,
        },
        // 2. Node launcher — pointed at mock Airflow + isolated test DB
        {
          command: "node server.js",
          url:     `http://127.0.0.1:${launcherPort}`,
          reuseExistingServer: false,
          timeout: 300_000,
          env: {
            LAUNCHER_PORT:      launcherPort,
            // Isolated test DB — won't touch your real jobs.db
            DB_PATH:            path.join(__dirname, "tests", ".tmp", "test.db"),
            MODELS_ROOT:        path.join(__dirname, "tests", ".tmp", "models"),
            DATASETS_ROOT:      path.join(__dirname, "tests", ".tmp", "datasets"),
            LOGS_DIR:           path.join(__dirname, "tests", ".tmp", "logs"),
            // Mock Airflow instead of real Docker
            AIRFLOW_URL:        `http://127.0.0.1:${airflowPort}`,
            AIRFLOW_USERNAME:   "admin",
            AIRFLOW_PASSWORD:   "admin",
            // MinIO — server catches failures gracefully so this is non-fatal
            MINIO_ENDPOINT:     "localhost",
            MINIO_PORT:         "9002",
            MINIO_ACCESS_KEY:   "minioadmin",
            MINIO_SECRET_KEY:   "minioadmin",
            AIRFLOW_TRIGGER_RESCAN: "0",
            // DAG files written here during tests
            HOST_DAGS_PATH:     path.join(__dirname, "tests", "mock-dags"),
            DEFAULT_MODEL_NAME: "Chronos-2",
          },
        },
      ],
});
