const core = require("./core");
const createActiveModelsRouter = require("./routes/active-models");
const createJobsRouter = require("./routes/jobs");
const createModelsRouter = require("./routes/models");
const createDatasetsRouter = require("./routes/datasets");
const createAccuracyRouter = require("./routes/accuracy");
const createSchedulesRouter = require("./routes/schedules");
const createSystemRouter = require("./routes/system");
const createM5Router = require("./routes/m5");
const createAirflowRouter = require("./routes/airflow");
const createPublishingRouter = require("./routes/publishing");

function mountRouters(app) {
  if (app.__launchRoutesMounted) return app;
  app.use(createActiveModelsRouter({ core }));
  app.use(createJobsRouter({ core }));
  app.use(createModelsRouter({ core }));
  app.use(createDatasetsRouter({ core }));
  app.use(createAccuracyRouter({ core }));
  app.use(createSchedulesRouter({ core }));
  app.use(createSystemRouter({ core }));
  app.use(createM5Router({ core }));
  app.use(createAirflowRouter({ core }));
  app.use(createPublishingRouter({ core }));
  app.__launchRoutesMounted = true;
  return app;
}

module.exports = function createApp() {
  return mountRouters(core.app);
};
