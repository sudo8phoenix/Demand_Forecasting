const express = require("express");
const { exec } = require("child_process");

module.exports = function createSystemRouter(ctx = {}) {
  const core = ctx.core || require("../core");
  const router = express.Router();

  router.get("/api/validate", (req, res) => {
    const { modelPath } = req.query;
    if (!modelPath) return res.json({ valid: false, error: "No path" });
    try {
      const requirements = core.buildModelRequirements({ modelPath });
      if (!requirements.valid) return res.json({ valid: false, error: requirements.error || "No recognised config found." });
      res.json({ valid: true, config: requirements.config, requirements: requirements.requirements, preflight: requirements.preflight });
    } catch (e) {
      res.json({ valid: false, error: e.message });
    }
  });

  router.get("/api/pick-folder", (req, res) => {
    let cmd;
    if (process.platform === "win32") cmd = `powershell -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; if ($d.ShowDialog() -eq 'OK') { $d.SelectedPath }"`;
    else if (process.platform === "darwin") cmd = `osascript -e 'POSIX path of (choose folder)'`;
    else cmd = `zenity --file-selection --directory`;
    exec(cmd, (err, stdout) => res.json(err || !stdout.trim() ? { cancelled: true } : { path: stdout.trim() }));
  });

  router.get("/api/pick-file", (req, res) => {
    let cmd;
    if (process.platform === "win32") cmd = `powershell -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; if ($d.ShowDialog() -eq 'OK') { $d.FileName }"`;
    else if (process.platform === "darwin") cmd = `osascript -e 'POSIX path of (choose file)'`;
    else cmd = `zenity --file-selection`;
    exec(cmd, (err, stdout) => res.json(err || !stdout.trim() ? { cancelled: true } : { path: stdout.trim() }));
  });

  return router;
};
