# M5 Airflow Orchestration Todo

## Task Status
- [x] Create implementation checklist before code changes.
- [x] Add M5 ETL/training/promotion helper entrypoint.
- [x] Add dedicated M5 Airflow pipeline DAG.
- [x] Add dedicated M5 rollback DAG.
- [x] Add Parquet dependency to launcher image.
- [x] Extend launcher server with M5 registration, trigger, status, and promotion-state helpers.
- [x] Verify helper syntax and core contract behavior.
- [ ] Review existing APIs for regressions.

## Dependencies
- Apache Airflow stack from `airflow-launcher/docker-compose-airflow.yml`.
- Launcher container with Python runtime and `/app` source checkout.
- M5 source bundle containing exactly `calendar.csv`, `sell_prices.csv`, and `sales_train_validation.csv`.
- `pyarrow` for Parquet read/write support.
- Existing launcher model registry and Airflow REST configuration in `server.js`.

## Affected Files
- `todolist.md`
- `Dockerfile`
- `m5_etl.py`
- `airflow-launcher/dags/dag_m5_pipeline.py`
- `airflow-launcher/dags/dag_m5_rollback.py`
- `server.js`

## Acceptance Checks
- `validate-bundle` rejects missing or extra M5 V1 files with clear messages.
- M5 transform writes canonical Parquet and metadata JSON.
- Metadata contains ordered feature list, target, excluded columns, categorical columns, dtypes, source files, row counts, and d/date ranges.
- Training reads only the canonical Parquet artifact and validates exact ordered feature contract.
- Promotion requires model reload, feature contract match, and smoke inference.
- Rollback restores the previous active version and is visible through a rollback DAG task log.
- Existing generic DAG and training APIs remain additive and unchanged.

## Risk And Rollback Notes
- Large M5 bundles can be memory intensive during melt, feature generation, and training.
- Airflow tasks rely on `docker exec` reaching the launcher container.
- Rollback is implemented through promotion metadata and restores the previous active model pointer.
- Cleanup/removal of generated artifacts is intentionally deferred for explicit human approval.

## Verification Checklist
- [x] Python helper CLI help loads.
- [x] M5 helper syntax checks pass.
- [x] Airflow DAG Python syntax checks pass.
- [x] Node server syntax checks pass.
- [ ] Existing test suite or focused API tests run where feasible.

## Cleanup Review Checklist
- [ ] Confirm no temporary files outside deterministic runtime artifact directories.
- [ ] Confirm logs do not expose secrets.
- [ ] Confirm generated model metadata is sufficient for audit and rollback.
- [ ] Confirm no unrelated worktree changes were reverted.

## Open Decisions
- Full-scale M5 performance tuning remains out of scope until tested with a representative bundle.
- Final artifact retention policy requires human approval before cleanup automation.
