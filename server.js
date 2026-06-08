require("dotenv").config();
const { boot } = require("./server/boot");

boot().catch((err) => {
  console.error("[boot] failed:", err);
  process.exit(1);
});
