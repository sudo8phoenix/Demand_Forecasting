import re

with open("server.js", "r") as f:
    code = f.read()

bad_block = """    if (row?.status === "cancelled") {
      dbRun(`UPDATE jobs SET ended_at=?, duration_ms=? WHERE id=?`, [endedAt, duration_ms, jobId]);
      writeLog(lp, `\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\n`);
        console.log(`[debug] parsed metrics — smape=${smape} rmse=${rmse} accuracy=${accuracy}`);
        if (smape !== null || accuracy !== null || rmse !== null) {
          try { recordAccuracy(meta.modelName, meta.dataset, smape, rmse, accuracy, jobId, null); }
          catch (e) { console.error(`[accuracy] recordAccuracy failed:`, e.message); }
        }
      }
      const jobRow = dbGet(`SELECT model_path FROM jobs WHERE id = ?`, [jobId]);
      const forecastFile = findForecastImage(jobId, jobRow?.model_path, startedAt);
      if (forecastFile) {
        try {
          await minioUpload(BUCKETS.outputs, `job_${jobId}/forecast.png`, forecastFile);
          console.log(`[minio] forecast uploaded for job ${jobId}`);
        } catch (e) {
          console.error(`[minio] forecast upload failed for job ${jobId}:`, e.message);
        }
      }
      if (type === "train") {
        try { await uploadFineTunedModel(meta.modelName, meta.modelPath, meta.dataset); }
        catch (e) { console.error(`[finetune] failed to upload finetuned model after train job ${jobId}:`, e.message); }
      }
    } else if (code !== null) {"""

good_block = """    if (row?.status === "cancelled") {
      dbRun(`UPDATE jobs SET ended_at=?, duration_ms=? WHERE id=?`, [endedAt, duration_ms, jobId]);
      writeLog(lp, `\\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\\n`);
      writeLogMinio(jobId, `\\n[CANCELLED] Duration: ${fmtMs(duration_ms)}\\n`);
    } else if (code === 0) {
      dbRun(`UPDATE jobs SET status='done', exit_code=0, ended_at=?, duration_ms=? WHERE id=?`, [endedAt, duration_ms, jobId]);
      writeLog(lp, `\\n[DONE] Duration: ${fmtMs(duration_ms)}\\n`);
      writeLogMinio(jobId, `\\n[DONE] Duration: ${fmtMs(duration_ms)}\\n`);
      
      if (!meta.fromPipeline && !recordedJobs.has(jobId)) {
        recordedJobs.add(jobId);
        const logText = fs.existsSync(lp) ? fs.readFileSync(lp, "utf8") : "";
        const { smape, accuracy, rmse } = parseMetrics(logText);
        console.log(`[debug] parsed metrics — smape=${smape} rmse=${rmse} accuracy=${accuracy}`);
        if (smape !== null || accuracy !== null || rmse !== null) {
          try { recordAccuracy(meta.modelName, meta.dataset, smape, rmse, accuracy, jobId, null); }
          catch (e) { console.error(`[accuracy] recordAccuracy failed:`, e.message); }
        }
      }

      const jobRow = dbGet(`SELECT model_path FROM jobs WHERE id = ?`, [jobId]);
      const forecastFile = findForecastImage(jobId, jobRow?.model_path, startedAt);
      if (forecastFile) {
        try {
          await minioUpload(BUCKETS.outputs, `job_${jobId}/forecast.png`, forecastFile);
          console.log(`[minio] forecast uploaded for job ${jobId}`);
        } catch (e) {
          console.error(`[minio] forecast upload failed for job ${jobId}:`, e.message);
        }
      }
      if (type === "train") {
        try { await uploadFineTunedModel(meta.modelName, meta.modelPath, meta.dataset); }
        catch (e) { console.error(`[finetune] failed to upload finetuned model after train job ${jobId}:`, e.message); }
      }
    } else if (code !== null) {"""

code = code.replace(bad_block, good_block)

with open("server.js", "w") as f:
    f.write(code)

print("Replaced!")
