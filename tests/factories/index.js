const {
  createCsvFixture,
  createModelFixture,
  createPklBundleFixture,
  createTempDir,
} = require("../fixtures");

function buildApiPayloads() {
  return {
    model: { name: `fixture-model-${Date.now()}`, path: createModelFixture() },
    dataset: { name: `fixture-dataset-${Date.now()}`, path: createCsvFixture(["ds,target", "2024-01-01,1"]).file },
  };
}

module.exports = {
  buildApiPayloads,
  createCsvFixture,
  createModelFixture,
  createPklBundleFixture,
  createTempDir,
};
