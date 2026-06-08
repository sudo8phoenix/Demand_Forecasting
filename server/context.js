const config = require("./config");

module.exports = function createContext({ db, services = {}, runtime = {} } = {}) {
  return {
    config,
    db,
    services,
    runtime: {
      procs: runtime.procs || new Map(),
      progress: runtime.progress || new Map(),
      recordedJobs: runtime.recordedJobs || new Set(),
      cronTasks: runtime.cronTasks || new Map(),
      logBuffers: runtime.logBuffers || new Map(),
    },
  };
};
