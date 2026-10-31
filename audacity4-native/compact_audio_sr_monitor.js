// Recover concise samples from a PowerShell monitor log that serialized
// Get-Content's extended FileSystem metadata with its final log line.
const fs = require('node:fs');
const readline = require('node:readline');
const path = require('node:path');

const [input, output] = process.argv.slice(2);
if (!input || !output || fs.existsSync(output)) {
  throw new Error('Usage: node compact_audio_sr_monitor.js input.jsonl fresh-output.jsonl');
}

async function main() {
  const reader = readline.createInterface({input: fs.createReadStream(input), crlfDelay: Infinity});
  const writer = fs.createWriteStream(output, {flags: 'wx'});
  const summary = {samples: 0, first: null, last: null, minFreeRamMib: Infinity,
    maxGpuDedicatedMib: 0, peakAudacityWorkingSetMib: 0, processNames: {}, jobs: {}};
  try {
    for await (const line of reader) {
      const data = JSON.parse(line);
      const processes = (data.processes || []).map(p => ({name: p.name, pid: p.pid,
        cpu_seconds: p.cpu_seconds, working_set_mib: p.working_set_mib,
        responding: p.responding}));
      const jobs = (data.jobs || []).map(j => ({job: j.job, log: j.log,
        log_last_write: j.log_last_write, log_bytes: j.log_bytes,
        last_line: typeof j.last_line === 'string' ? j.last_line : j.last_line?.value || null}));
      const item = {time: data.time, processes, free_ram_mib: data.free_ram_mib,
        gpu_dedicated_mib: data.gpu_dedicated_mib, free_drive_gib: data.free_drive_gib,
        jobs};
      if (!writer.write(`${JSON.stringify(item)}\n`)) {
        await new Promise(resolve => writer.once('drain', resolve));
      }
      summary.samples++;
      summary.first ??= data.time;
      summary.last = data.time;
      if (Number.isFinite(data.free_ram_mib))
        summary.minFreeRamMib = Math.min(summary.minFreeRamMib, data.free_ram_mib);
      if (Number.isFinite(data.gpu_dedicated_mib))
        summary.maxGpuDedicatedMib = Math.max(summary.maxGpuDedicatedMib, data.gpu_dedicated_mib);
      for (const p of processes) {
        summary.processNames[p.name] = (summary.processNames[p.name] || 0) + 1;
        if (/^audacity/i.test(p.name)) summary.peakAudacityWorkingSetMib =
          Math.max(summary.peakAudacityWorkingSetMib, p.working_set_mib || 0);
      }
      for (const job of jobs) summary.jobs[job.job] = (summary.jobs[job.job] || 0) + 1;
    }
  } finally {
    await new Promise(resolve => writer.end(resolve));
  }
  if (!Number.isFinite(summary.minFreeRamMib)) summary.minFreeRamMib = null;
  const report = path.join(path.dirname(output), 'compact_summary.json');
  fs.writeFileSync(report, JSON.stringify(summary, null, 2));
  console.log(JSON.stringify({output, report, ...summary}, null, 2));
}
main().catch(error => { console.error(error); process.exitCode = 1; });
