// Offline source-aware high-band gain trial on aligned float32 stereo previews.
// Usage: node audio_sr_music_band_trial.js source.wav processed.wav clip_start_seconds output.wav report.json
const fs = require('node:fs');

const [sourcePath, processedPath, startText, outputPath, reportPath] = process.argv.slice(2);
if (!reportPath) throw new Error('Specify source, processed, clip start, output, and report');
if (fs.existsSync(outputPath) || fs.existsSync(reportPath)) throw new Error('Choose fresh output paths');
const clipStartSeconds = Number(startText);
if (!Number.isFinite(clipStartSeconds) || clipStartSeconds < 0) throw new Error('Invalid clip start');

function readWav(file) {
  const bytes = fs.readFileSync(file);
  if (bytes.toString('ascii', 0, 4) !== 'RIFF' || bytes.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error(`Invalid WAV: ${file}`);
  }
  let format, channels, rate, bits, dataStart, dataBytes;
  for (let at = 12; at + 8 <= bytes.length;) {
    const kind = bytes.toString('ascii', at, at + 4);
    const size = bytes.readUInt32LE(at + 4);
    const first = at + 8;
    if (kind === 'fmt ') {
      format = bytes.readUInt16LE(first);
      channels = bytes.readUInt16LE(first + 2);
      rate = bytes.readUInt32LE(first + 4);
      bits = bytes.readUInt16LE(first + 14);
    } else if (kind === 'data') {
      dataStart = first;
      dataBytes = size;
    }
    at = first + size + (size & 1);
  }
  if (format !== 3 || channels !== 2 || bits !== 32 || !dataStart || dataBytes % 8) {
    throw new Error(`Expected float32 stereo WAV: ${file}`);
  }
  const samples = new Float32Array(dataBytes / 4);
  for (let i = 0; i < samples.length; i++) samples[i] = bytes.readFloatLE(dataStart + i * 4);
  return {rate, frames: samples.length / 2, samples};
}

function highpass(rate, frequency) {
  // Same four-pole diagnostic filter as analyze_audiosr_sections.js.
  const omega = 2 * Math.PI * frequency / rate;
  const c = Math.cos(omega), s = Math.sin(omega), alpha = s / (2 * Math.SQRT1_2);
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

function highband(samples, rate) {
  const result = new Float32Array(samples.length);
  const filters = [highpass(rate, 8000), highpass(rate, 8000)];
  for (let frame = 0; frame < samples.length / 2; frame++) {
    for (let channel = 0; channel < 2; channel++) {
      const at = frame * 2 + channel;
      result[at] = filters[channel](samples[at]);
    }
  }
  return result;
}

function highShelf(rate, frequency, gain) {
  // RBJ high-shelf biquad. Process the full clip before blending so filter
  // state is settled when the selected model window begins.
  const A = Math.sqrt(gain), omega = 2 * Math.PI * frequency / rate;
  const c = Math.cos(omega), alpha = Math.sin(omega) / Math.SQRT2;
  const twice = 2 * Math.sqrt(A) * alpha;
  const a0 = (A + 1) - (A - 1) * c + twice;
  const b0 = A * ((A + 1) + (A - 1) * c + twice) / a0;
  const b1 = -2 * A * ((A - 1) + (A + 1) * c) / a0;
  const b2 = A * ((A + 1) + (A - 1) * c - twice) / a0;
  const a1 = 2 * ((A - 1) - (A + 1) * c) / a0;
  const a2 = ((A + 1) - (A - 1) * c - twice) / a0;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  return x => {
    const y = b0*x + b1*x1 + b2*x2 - a1*y1 - a2*y2;
    x2 = x1; x1 = x; y2 = y1; y1 = y;
    return y;
  };
}

const source = readWav(sourcePath), processed = readWav(processedPath);
if (source.rate !== processed.rate || source.frames !== processed.frames) {
  throw new Error('Source and processed clips are not aligned');
}
const rate = source.rate;
const highSource = highband(source.samples, rate);
const highProcessed = highband(processed.samples, rate);
const result = new Float32Array(processed.samples);
const floorDb = -55, triggerExcessDb = 6, allowedExcessDb = 3;
const windowSeconds = 5.12, hopSeconds = 5.02, fadeFrames = Math.round(0.5 * rate);
const db = value => 20 * Math.log10(Math.max(value, 1e-12));
const windows = [];

for (let index = 0; index * hopSeconds < clipStartSeconds + source.frames / rate; index++) {
  const globalStart = index * hopSeconds;
  const globalEnd = globalStart + windowSeconds;
  if (globalStart < clipStartSeconds || globalEnd > clipStartSeconds + source.frames / rate) continue;
  const first = Math.round((globalStart - clipStartSeconds) * rate);
  const last = Math.min(source.frames, Math.round((globalEnd - clipStartSeconds) * rate));
  const details = [];
  for (let channel = 0; channel < 2; channel++) {
    let sourceEnergy = 0, generatedEnergy = 0;
    for (let frame = first; frame < last; frame++) {
      const at = frame * 2 + channel;
      sourceEnergy += highSource[at] ** 2;
      generatedEnergy += highProcessed[at] ** 2;
    }
    const sourceDb = db(Math.sqrt(sourceEnergy / (last - first)));
    const generatedDb = db(Math.sqrt(generatedEnergy / (last - first)));
    const excessDb = generatedDb - sourceDb;
    const matched = sourceDb >= floorDb && excessDb >= triggerExcessDb;
    const gain = matched ? Math.min(1, 10 ** ((sourceDb + allowedExcessDb - generatedDb) / 20)) : 1;
    details.push({channel, sourceHighDb: +sourceDb.toFixed(2),
      generatedHighDb: +generatedDb.toFixed(2), excessDb: +excessDb.toFixed(2),
      gain: +gain.toFixed(6), corrected: matched});
    if (!matched) continue;
    const shelf = highShelf(rate, 6000, gain);
    // Warm the IIR on earlier audio before reading the corrected window.
    for (let frame = 0; frame < first; frame++) shelf(processed.samples[frame * 2 + channel]);
    for (let frame = first; frame < last; frame++) {
      const inFade = Math.min(1, (frame - first) / fadeFrames);
      const outFade = Math.min(1, (last - 1 - frame) / fadeFrames);
      const amount = Math.min(inFade, outFade);
      const fade = amount * amount * (3 - 2 * amount);
      const at = frame * 2 + channel;
      const filtered = shelf(processed.samples[at]);
      result[at] = processed.samples[at] * (1 - fade) + filtered * fade;
    }
  }
  windows.push({index, startSeconds: +globalStart.toFixed(2), details});
}

let peak = 0, maxDelta = 0;
for (let i = 0; i < result.length; i++) {
  if (!Number.isFinite(result[i])) throw new Error('Non-finite trial output');
  peak = Math.max(peak, Math.abs(result[i]));
  maxDelta = Math.max(maxDelta, Math.abs(result[i] - processed.samples[i]));
}
if (peak > 1) throw new Error(`Trial output peak ${peak} exceeds full scale`);

const bytes = Buffer.alloc(44 + result.length * 4);
bytes.write('RIFF', 0); bytes.writeUInt32LE(bytes.length - 8, 4);
bytes.write('WAVEfmt ', 8); bytes.writeUInt32LE(16, 16);
bytes.writeUInt16LE(3, 20); bytes.writeUInt16LE(2, 22);
bytes.writeUInt32LE(rate, 24); bytes.writeUInt32LE(rate * 8, 28);
bytes.writeUInt16LE(8, 32); bytes.writeUInt16LE(32, 34);
bytes.write('data', 36); bytes.writeUInt32LE(result.length * 4, 40);
for (let i = 0; i < result.length; i++) bytes.writeFloatLE(result[i], 44 + 4 * i);
fs.writeFileSync(outputPath, bytes);
const report = {status: 'trial_complete', productionModified: false, sourcePath,
  processedPath, outputPath, clipStartSeconds, detector: {floorDb, triggerExcessDb,
    allowedExcessDb, detectorHighpassHz: 8000, correctionHighShelfHz: 6000,
    modelWindowSeconds: windowSeconds,
    fadeSeconds: fadeFrames / rate}, peak, maxDelta, windows};
fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
console.log(JSON.stringify({status: report.status, outputPath, reportPath,
  correctedWindows: windows.filter(w => w.details.some(d => d.corrected)), peak, maxDelta}, null, 2));
