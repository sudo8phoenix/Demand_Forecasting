const core = require("./core");
const createApp = require("./app");

createApp();

async function boot() {
  return core.boot();
}

module.exports = { boot };
