const fs = require('fs');
const os = require('os');
const path = require('path');
const p = path.join(os.tmpdir(), 'launcher_active_model_model_');
const p2 = fs.realpathSync(fs.mkdtempSync(p));
console.log(p2);
