# Test Rewrite Audit

## Baseline

- Current Playwright suite has been split from four mixed-purpose top-level specs into:
  - `tests/api/*.spec.ts`
  - `tests/ui/*.spec.ts`
  - `tests/e2e/*.spec.ts`
  - `tests/minio/*.spec.ts`
- Node unit tests remain under `tests/unit/*.js`.
- Shared harness now routes temp state into `tests/.tmp` and uses `LAUNCHER_PORT` instead of a hardcoded `5557`.

## Environment Safety

Verified test server isolation is configured through `playwright.config.ts`:

- `DB_PATH=tests/.tmp/test.db`
- `MODELS_ROOT=tests/.tmp/models`
- `DATASETS_ROOT=tests/.tmp/datasets`
- `LOGS_DIR=tests/.tmp/logs`
- `HOST_DAGS_PATH=tests/mock-dags`

Also enforced in the new helpers:

- temp fixtures are created only under `tests/.tmp`
- cleanup rejects paths outside `tests/.tmp`
- delete cleanup runs in reverse order

## Legacy Behavior Map

Legacy deleted specs recovered from `git show HEAD:tests/<file>` were mapped as follows:

- `active_model.spec.ts`
  - active model promotion, failed-train protection, explicit-bundle inference
  - restored through deterministic route/unit coverage in `tests/unit/routes.test.js`
  - current equivalent surface is `/api/active-model` plus `/api/pipeline` inference protection rather than the removed legacy `/api/train` and `/api/run` routes

- `advancedqa.spec.ts`
  - broad adversarial coverage for jobs, accuracy, schedule-log UI, security, performance, DB invariants
  - migrated in slices to:
    - `tests/api/jobs.spec.ts`
    - `tests/api/accuracy.spec.ts`
    - `tests/api/security.spec.ts`
    - `tests/ui/schedule-log.spec.ts`
  - gap: the large performance and DB-invariant matrix is not yet fully reintroduced

- `edgecases.spec.ts`
  - job lifecycle failures, duplicate runs, direct negative API coverage, schedule log ordering
  - migrated in slices to:
    - `tests/api/negative.spec.ts`
    - `tests/api/accuracy.spec.ts`
    - `tests/ui/schedule-log.spec.ts`
  - note: legacy `/api/run` and `/api/train` endpoints are no longer part of the mounted router surface; equivalent launcher behavior is now covered via `/api/pipeline`, `/api/jobs/*`, and unit route coverage

- `example.spec.ts`
  - home page load and nav visibility
  - migrated to `tests/ui/shell.spec.ts`

- `integration.spec.ts`
  - core launcher flow, accuracy derivation round-trip, schedule log UI navigation
  - migrated in slices to:
    - `tests/api/jobs.spec.ts`
    - `tests/api/accuracy.spec.ts`
    - `tests/ui/schedule-log.spec.ts`
    - `tests/e2e/launcher-pipeline.spec.ts`

- `job-detail.spec.ts`
  - direct `/?job=<id>` navigation and model metadata rendering
  - migrated to `tests/e2e/job-detail.spec.ts`

- `minioandnegative.spec.ts`
  - graceful non-MinIO behavior, negative endpoints, MinIO artifact paths
  - migrated in slices to:
    - `tests/api/publishing.spec.ts`
    - `tests/api/negative.spec.ts`
    - `tests/api/airflow.spec.ts`
    - `tests/minio/*.spec.ts`
  - gap: full historical MinIO depth is only partially restored

- `miniotwo.spec.ts`
  - MinIO-backed artifact persistence checks
  - migrated to:
    - `tests/minio/publishing-minio.spec.ts`
    - `tests/minio/artifact-storage.spec.ts`

- `neg.spec.ts`
  - focused invalid input coverage for models, datasets, jobs
  - migrated to `tests/api/negative.spec.ts`

## New Shared Harness

Updated shared files:

- `tests/helpers.ts`
  - `api`, `get`, `post`, `patch`, `del`
  - `uploadMultipart`
  - `waitForJob`
  - `expectHealthyServer`
  - `cleanupStack`
  - deterministic temp model/dataset builders

- `tests/runtime-fixtures.ts`
  - deterministic repo-local launcher fixtures
  - UI fixture seeding
  - MinIO reachability helper

- `tests/factories/index.js`
- `tests/fixtures/index.js`

## Current Gaps

- Some planned route groups are present but only lightly covered:
  - publishing
  - m5
  - security
  - minio
- Coverage was stabilized with a branch ratchet after adding route branch coverage:
  - current aggregate coverage from `npm run coverage`:
    - branches: `67.17%`
    - functions: `83.14%`
    - lines/statements: `89.72%`
  - configured threshold in `tools/run-coverage.js`:
    - branches: `67%`
    - functions/lines/statements: `80%`
  - lowest branch coverage still comes from:
    - `server/routes/airflow.js`
    - `server/routes/publishing.js`
    - `server/routes/jobs.js`
    - `server/core.js`
    - `server/routes/system.js`
    - `server/routes/accuracy.js`

## Verification Status

- `npm run stale-test-audit`: passed
- `npm run test:unit`: passed
- `npm run test:api`: passed
- `npm run test:ui`: passed
- `npm run test:e2e`: passed
- `npm run test:minio`: skipped cleanly because MinIO was unreachable
- `npm run test:perf`: passed
- `npm run coverage`: passed
- `npm run test:ci`: passed

## Notes

- The rewrite keeps unit tests as Node tests instead of forcing everything into Playwright.
- MinIO reachability skips are limited to the `tests/minio` directory.
- Root-level temp writes from the old helpers have been removed from the new harness.
