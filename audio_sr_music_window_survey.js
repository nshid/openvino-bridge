// Read-only full-song window survey of above-8-kHz energy and stereo balance.
// Usage: node audio_sr_music_window_survey.js source.wav 50step.wav 100step.wav report.json
const fs = require('node:fs');

const [sourcePath, fiftyPath, hundredPath, reportPath] = process.argv.slice(2);
if (!reportPath) throw new Error('Specify source, 50-step, 100-step and a fresh report path');
if (fs.existsSync(reportPath)) throw new Error(`Use a fresh report path: ${reportPath}`);

function wav(file) {
  const bytes = fs.readFileSync(file);
  if (bytes.toString('ascii', 0, 4) !== 'RIFF' || bytes.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error(`Invalid WAV: ${file}`);
  }
  let format, channels, rate, bits, stride, dataStart, dataSize;
  for (let at = 12; at + 8 <= bytes.length;) {
    const tag = bytes.toString('ascii', at, at + 4), size = bytes.readUInt32LE(at + 4);
    const first = at + 8;
    if (tag === 'fmt ') {
      format = bytes.readUInt16LE(first);
      channels = bytes.readUInt16LE(first + 2);
      rate = bytes.readUInt32LE(first + 4);
      stride = bytes.readUInt16LE(first + 12);
      bits = bytes.readUInt16LE(first + 14);
      if (format === 0xfffe) format = bytes.readUInt16LE(first + 24);
    } else if (tag === 'data') {
      dataStart = first;
      dataSize = size;
    }
    at = first + size + (size & 1);
  }
  if (channels !== 2 || !dataStart || ![1, 3].includes(format)
      || ![16, 24, 32].includes(bits) || (format === 3 && bits !== 32)) {
    throw new Error(`Unsupported stereo WAV: ${file}`);
  }
  const width = bits / 8, frames = Math.floor(dataSize / stride);
  function sample(frame, channel) {
    const p = dataStart + frame * stride + channel * width;
    if (format === 3) return bytes.readFloatLE(p);
    if (bits === 16) return bytes.readInt16LE(p) / 32768;
    if (bits === 32) return bytes.readInt32LE(p) / 2147483648;
    const raw = bytes[p] | bytes[p+1] << 8 | bytes[p+2] << 16;
    return (raw & 0x800000 ? raw - 0x1000000 : raw) / 8388608;
  }
  return {file, rate, frames, sample};
}

function highpass(rate, frequency) {
  const omega = 2 * Math.PI * frequency / rate;
  const c = Math.cos(omega), alpha = Math.sin(omega) / (2 * Math.SQRT1_2);
  const a0 = 1 + alpha;
  const b0 = ((1 + c) / 2) / a0, b1 = (-(1 + c)) / a0;
  const b2 = b0, a1 = (-2 * c) / a0, a2 = (1 - alpha) / a0;
  function stage() {
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    return x => {
      const y = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2;
      x2 = x1; x1 = x; y2 = y1; y1 = y;
      return y;
    };
  }
  const first = stage(), second = stage();
  return x => second(first(x));
}

const waves = [sourcePath, fiftyPath, hundredPath].map(wav);
if (waves.some(w => w.rate !== 48000 || w.frames !== waves[0].frames)) {
  throw new Error('Expected aligned 48-kHz WAVs');
}
const chunkFrames = 245760, hopFrames = chunkFrames - 4800;
const starts = [0];
while (starts.at(-1) + chunkFrames < waves[0].frames) starts.push(starts.at(-1) + hopFrames);
const db = energy => 10 * Math.log10(Math.max(energy, 1e-24));
const windows = [];
for (let index = 0; index < starts.length; index++) {
  const start = starts[index], length = Math.min(chunkFrames, waves[0].frames - start);
  const energy = waves.map(() => [0, 0]);
  const high = waves.map(() => [0, 0]);
  const filters = waves.map(w => [highpass(w.rate, 8000), highpass(w.rate, 8000)]);
  for (let frame = start; frame < start + length; frame++) {
    for (let channel = 0; channel < 2; channel++) {
      for (let w = 0; w < waves.length; w++) {
        const value = waves[w].sample(frame, channel);
        energy[w][channel] += value * value;
        const upper = filters[w][channel](value);
        high[w][channel] += upper * upper;
      }
    }
  }
  const fullDb = energy.map(pair => pair.map(e => +db(e / length).toFixed(2)));
  const highDb = high.map(pair => pair.map(e => +db(e / length).toFixed(2)));
  const excess = [1, 2].map(w => [0, 1].map(c => +(highDb[w][c] - highDb[0][c]).toFixed(2)));
  const balanceShift = [1, 2].map(w => +((fullDb[w][0] - fullDb[w][1])
    - (fullDb[0][0] - fullDb[0][1])).toFixed(2));
  windows.push({index, startSeconds: +(start / 48000).toFixed(2),
    sourceFullDb: fullDb[0], sourceHigh8Db: highDb[0],
    fiftyFullDb: fullDb[1], fiftyHigh8Db: highDb[1],
    hundredFullDb: fullDb[2], hundredHigh8Db: highDb[2],
    excess50Db: excess[0], excess100Db: excess[1],
    balanceShift50Db: balanceShift[0], balanceShift100Db: balanceShift[1]});
}

const credible = w => w.sourceHigh8Db.some(x => x > -55);
const flagged50 = windows.filter(w => credible(w) && w.excess50Db.some(x => x >= 6));
const flagged100 = windows.filter(w => credible(w) && w.excess100Db.some(x => x >= 6));
const fiftyOnly = flagged50.filter(w => w.excess100Db.every(x => x < 3));
const report = {status: 'measured', productionModified: false,
  files: {source: sourcePath, fifty: fiftyPath, hundred: hundredPath},
  thresholds: {sourceHigh8AboveDb: -55, excessHigh8AtLeastDb: 6},
  summary: {windows: windows.length, flagged50: flagged50.length,
    flagged100: flagged100.length, fiftyOnly: fiftyOnly.length},
  fiftyOnlyIndices: fiftyOnly.map(w => w.index), windows};
fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
console.log(JSON.stringify({status: report.status, summary: report.summary,
  fiftyOnlyIndices: report.fiftyOnlyIndices,
  top50: [...windows].sort((a, b) => Math.max(...b.excess50Db) - Math.max(...a.excess50Db))
    .slice(0, 8).map(w => ({index: w.index, startSeconds: w.startSeconds,
      sourceHigh8Db: w.sourceHigh8Db, excess50Db: w.excess50Db,
      excess100Db: w.excess100Db})), reportPath}, null, 2));
