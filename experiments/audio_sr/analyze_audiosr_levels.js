// Read-only comparison of aligned stereo WAVs (source, 50-step, 100-step).
const fs = require('node:fs');

function openWave(path) {
  const bytes = fs.readFileSync(path);
  if (bytes.toString('ascii', 0, 4) !== 'RIFF' || bytes.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error(`Not a RIFF/WAVE file: ${path}`);
  }
  let format, channels, rate, width, stride, dataStart, dataLength;
  for (let at = 12; at + 8 <= bytes.length;) {
    const tag = bytes.toString('ascii', at, at + 4);
    const size = bytes.readUInt32LE(at + 4);
    const start = at + 8;
    if (tag === 'fmt ') {
      format = bytes.readUInt16LE(start);
      channels = bytes.readUInt16LE(start + 2);
      rate = bytes.readUInt32LE(start + 4);
      stride = bytes.readUInt16LE(start + 12);
      width = bytes.readUInt16LE(start + 14) / 8;
      if (format === 0xfffe) format = bytes.readUInt16LE(start + 24);
    } else if (tag === 'data') {
      dataStart = start;
      dataLength = size;
    }
    at = start + size + (size & 1);
  }
  if (!dataStart || channels !== 2 || ![1, 3].includes(format) || ![2, 3, 4].includes(width)) {
    throw new Error(`Unsupported WAV format: ${path}`);
  }
  function sample(frame, channel) {
    const p = dataStart + frame * stride + channel * width;
    if (format === 3 && width === 4) return bytes.readFloatLE(p);
    if (format === 1 && width === 2) return bytes.readInt16LE(p) / 32768;
    if (format === 1 && width === 4) return bytes.readInt32LE(p) / 2147483648;
    if (format === 1 && width === 3) {
      const raw = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
      return (raw & 0x800000 ? raw - 0x1000000 : raw) / 8388608;
    }
    throw new Error(`Unsupported sample type: ${path}`);
  }
  return {path, rate, frames: Math.floor(dataLength / stride), sample};
}

const paths = process.argv.slice(2, 5);
if (paths.length !== 3) throw new Error('Usage: node analyze_audiosr_levels.js source.wav 50.wav 100.wav [bin_seconds] [clip_start_seconds]');
const waves = paths.map(openWave);
if (waves.some(w => w.rate !== waves[0].rate || w.frames !== waves[0].frames)) {
  throw new Error('WAVs are not sample-aligned');
}
const secondsPerBin = process.argv[5] === undefined ? 0.5 : Number(process.argv[5]);
const clipStartSeconds = process.argv[6] === undefined ? 0 : Number(process.argv[6]);
if (!Number.isFinite(secondsPerBin) || secondsPerBin <= 0 || secondsPerBin > 10) {
  throw new Error('bin_seconds must be between 0 and 10');
}
if (!Number.isFinite(clipStartSeconds) || clipStartSeconds < 0) {
    throw new Error('clip_start_seconds must be nonnegative');
}
const framesPerBin = Math.round(waves[0].rate * secondsPerBin);
const rows = [];
const db = x => 20 * Math.log10(Math.max(x, 1e-12));
for (let start = 0; start < waves[0].frames; start += framesPerBin) {
  const end = Math.min(start + framesPerBin, waves[0].frames);
  const energy = Array.from({length: 3}, () => [0, 0]);
  const cross = Array.from({length: 2}, () => [[0, 0], [0, 0]]);
  for (let frame = start; frame < end; frame++) {
    const s = [waves[0].sample(frame, 0), waves[0].sample(frame, 1)];
    for (let w = 0; w < 3; w++) {
      const l = w ? waves[w].sample(frame, 0) : s[0];
      const r = w ? waves[w].sample(frame, 1) : s[1];
      energy[w][0] += l * l;
      energy[w][1] += r * r;
      if (w) {
        cross[w - 1][0][0] += s[0] * l;
        cross[w - 1][0][1] += s[0] * r;
        cross[w - 1][1][0] += s[1] * l;
        cross[w - 1][1][1] += s[1] * r;
      }
    }
  }
  const rms = energy.map(pair => pair.map(value => Math.sqrt(value / (end - start))));
  const linked = rms.map(pair => Math.sqrt((pair[0] ** 2 + pair[1] ** 2) / 2));
  const balance = rms.map(pair => db(pair[0]) - db(pair[1]));
  const mapping = cross.map((matrix, w) => {
    const corr = (i, j) => matrix[i][j] / Math.max(1e-12, Math.sqrt(energy[0][i] * energy[w + 1][j]));
    return {same: (corr(0, 0) + corr(1, 1)) / 2,
      swapped: (corr(0, 1) + corr(1, 0)) / 2};
  });
  rows.push({seconds: +(start / waves[0].rate).toFixed(2),
    sourceDb: +db(linked[0]).toFixed(2),
    gain50Db: +(db(linked[1]) - db(linked[0])).toFixed(2),
    gain100Db: +(db(linked[2]) - db(linked[0])).toFixed(2),
    delta50Vs100Db: +(db(linked[1]) - db(linked[2])).toFixed(2),
    balanceSourceDb: +balance[0].toFixed(2),
    balance50Db: +balance[1].toFixed(2),
    balance100Db: +balance[2].toFixed(2),
    balanceShift50Db: +(balance[1] - balance[0]).toFixed(2),
    balanceShift100Db: +(balance[2] - balance[0]).toFixed(2),
    mapping50: mapping[0], mapping100: mapping[1]});
}
const active = rows.filter(row => row.sourceDb > -40);
const median = values => {
  const sorted = values.toSorted((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
};
const boundaries = [];
const hopSeconds = (245760 - 4800) / waves[0].rate;
for (let i = Math.max(1, Math.floor(clipStartSeconds / hopSeconds));
     i * hopSeconds - clipStartSeconds < waves[0].frames / waves[0].rate; i++) {
  const globalTime = i * hopSeconds;
  const time = globalTime - clipStartSeconds;
  const before = rows[Math.floor((time - 0.25) / secondsPerBin)];
  const after = rows[Math.floor((time + 0.25) / secondsPerBin)];
  if (!before || !after || before.sourceDb <= -40 || after.sourceDb <= -40) continue;
  boundaries.push({seconds: +globalTime.toFixed(2),
    gainChange50Db: +(after.gain50Db - before.gain50Db).toFixed(2),
    gainChange100Db: +(after.gain100Db - before.gain100Db).toFixed(2),
    balanceChange50Db: +(after.balanceShift50Db - before.balanceShift50Db).toFixed(2),
    balanceChange100Db: +(after.balanceShift100Db - before.balanceShift100Db).toFixed(2)});
}
const result = {files: paths, clipStartSeconds, durationSeconds: waves[0].frames / waves[0].rate,
  analysisBinSeconds: secondsPerBin, activeBinCount: active.length,
  medianGain50Db: median(active.map(row => row.gain50Db)),
  medianGain100Db: median(active.map(row => row.gain100Db)),
  gain50RangeDb: [Math.min(...active.map(row => row.gain50Db)), Math.max(...active.map(row => row.gain50Db))],
  gain100RangeDb: [Math.min(...active.map(row => row.gain100Db)), Math.max(...active.map(row => row.gain100Db))],
  largest50LevelDeficits: active.toSorted((a, b) => a.delta50Vs100Db - b.delta50Vs100Db).slice(0, 12),
  largest50BalanceShifts: active.toSorted((a, b) => Math.abs(b.balanceShift50Db) - Math.abs(a.balanceShift50Db)).slice(0, 12),
  largestBoundaryLevelChanges: boundaries.toSorted((a, b) => Math.abs(b.gainChange50Db) - Math.abs(a.gainChange50Db)).slice(0, 12),
  largestBoundaryBalanceChanges: boundaries.toSorted((a, b) => Math.abs(b.balanceChange50Db) - Math.abs(a.balanceChange50Db)).slice(0, 12),
  rows};
console.log(JSON.stringify(result));
