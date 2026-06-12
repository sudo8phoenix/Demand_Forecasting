import { defineConfig, devices } from "@playwright/test";
import * as path from "path";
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
    baseURL:           "http://localhost:5557",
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
  ],
  webServer: process.env.SKIP_WEB_SERVER
    ? undefined
    : [
        // 1. Mock Airflow — must start before the Node server
        {
          command:             "node tests/mock-airflow.js",
          url:                 "http://localhost:9099/health",
          reuseExistingServer: !process.env.CI,
          timeout:             10000,
        },
        // 2. Node launcher — pointed at mock Airflow + isolated test DB
        {
          command: "node server.js",
          url:     "http://localhost:5557",
          reuseExistingServer: !process.env.CI,
          timeout: 300_000,
          env: {
            LAUNCHER_PORT:      "5557",
            // Isolated test DB — won't touch your real jobs.db
            DB_PATH:            path.join(__dirname, "tests", ".tmp", "test.db"),
            // Mock Airflow instead of real Docker
            AIRFLOW_URL:        "http://localhost:9099",
            AIRFLOW_USERNAME:   "admin",
            AIRFLOW_PASSWORD:   "admin",
            // MinIO — server catches failures gracefully so this is non-fatal
            MINIO_ENDPOINT:     "localhost",
            MINIO_PORT:         "9002",
            MINIO_ACCESS_KEY:   "minioadmin",
            MINIO_SECRET_KEY:   "minioadmin",
            // DAG files written here during tests
            HOST_DAGS_PATH:     path.join(__dirname, "tests", "mock-dags"),
            DEFAULT_MODEL_NAME: "Chronos-2",
          },
        },
      ],
});
