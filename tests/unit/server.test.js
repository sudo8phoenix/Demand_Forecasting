const test = require("node:test");
const assert = require("node:assert/strict");

test("server entrypoint delegates to boot and app mount is idempotent", async () => {
  const core = require("../../server/core");
  let called = 0;
  const originalBoot = core.boot;
  core.boot = async () => {
    called += 1;
    return {};
  };

  try {
    const createApp = require("../../server/app");
    const app1 = createApp();
    const app2 = createApp();
    assert.equal(app1, app2);

    delete require.cache[require.resolve("../../server/boot")];
    const bootModule = require("../../server/boot");
    await bootModule.boot();
    assert.equal(called, 1);

    delete require.cache[require.resolve("../../server.js")];
    require("../../server.js");
    await new Promise((resolve) => setTimeout(resolve, 0));
    assert.equal(called >= 2, true);
  } finally {
    core.boot = originalBoot;
  }
});
