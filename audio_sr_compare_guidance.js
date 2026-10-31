// Read-only comparison of the saved mono 48 kHz AudioSR jobs and website demo.
// Uses a zero-padded FFT for consistent band-energy and low-band comparisons.
const fs = require('fs');
const path = require('path');

const ROOT = 'C:/path/to/OpenVINO-Bridge/work/audacity4-jobs';
const FILES = {
  source: 'C:/path/to/Downloads/music_up_3.wav',
  website: 'C:/path/to/Downloads/music_audiosr_3.wav',
  guidance_3p5: `${ROOT}/job-16492-58258171-1/output.wav`,
  guidance_2p6: `${ROOT}/job-16492-65298531-2/output.wav`,
};
const OUT = path.join(__dirname, 'trial-output', 'music-demo-compare-20261030', 'guidance-comparison.json');
const RATE = 48000;

function readWav(filename) {
  const buffer = fs.readFileSync(filename);
  if (buffer.toString('ascii', 0, 4) !== 'RIFF' || buffer.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error(`Not a RIFF WAV: ${filename}`);
  }
  let format, channels, sampleRate, depth, dataOffset, dataBytes;
  for (let pos = 12; pos + 8 <= buffer.length;) {
    const name = buffer.toString('ascii', pos, pos + 4);
    const length = buffer.readUInt32LE(pos + 4);
    if (name === 'fmt ') {
      format = buffer.readUInt16LE(pos + 8);
      channels = buffer.readUInt16LE(pos + 10);
      sampleRate = buffer.readUInt32LE(pos + 12);
      depth = buffer.readUInt16LE(pos + 22);
    } else if (name === 'data') {
      dataOffset = pos + 8;
      dataBytes = length;
    }
    pos += 8 + length + (length & 1);
  }
  if (channels !== 1 || sampleRate !== RATE || ![1, 3].includes(format) || ![16, 32].includes(depth)) {
    throw new Error(`Expected 48 kHz mono PCM16 or float32: ${filename} (format=${format}, channels=${channels}, rate=${sampleRate}, bits=${depth})`);
  }
  const bytesPerSample = depth / 8;
  const count = dataBytes / bytesPerSample;
  const values = new Float64Array(count);
  let sum = 0, squares = 0, peak = 0;
  for (let i = 0; i < count; i++) {
    const pos = dataOffset + i * bytesPerSample;
    const value = format === 1 ? buffer.readInt16LE(pos) / 32768 : buffer.readFloatLE(pos);
    values[i] = value;
    sum += value;
    squares += value * value;
    peak = Math.max(peak, Math.abs(value));
  }
  const mean = sum / count;
  return { values, meta: { frames: count, mean, rms: Math.sqrt(squares / count),
                          ac_rms: Math.sqrt(squares / count - mean * mean), peak } };
}

function fft(values, mean) {
  let n = 1;
  while (n < values.length) n *= 2;
  const re = new Float64Array(n), im = new Float64Array(n);
  for (let i = 0; i < values.length; i++) re[i] = values[i] - mean;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) [re[i], re[j]] = [re[j], re[i]];
  }
  for (let length = 2; length <= n; length *= 2) {
    const half = length / 2, angle = -2 * Math.PI / length;
    for (let j = 0; j < half; j++) {
      const wr = Math.cos(angle * j), wi = Math.sin(angle * j);
      for (let i = j; i < n; i += length) {
        const k = i + half;
        const tr = wr * re[k] - wi * im[k];
        const ti = wr * im[k] + wi * re[k];
        re[k] = re[i] - tr; im[k] = im[i] - ti;
        re[i] += tr; im[i] += ti;
      }
    }
  }
  return { re, im, n, frames: values.length };
}

function bandEnergy(spec, low, high) {
  let energy = 0;
  const first = Math.max(1, Math.ceil(low * spec.n / RATE)); // exclude DC
  const last = Math.min(spec.n / 2, Math.ceil(high * spec.n / RATE));
  for (let k = first; k < last; k++) energy += 2 * (spec.re[k] ** 2 + spec.im[k] ** 2);
  return energy;
}

function compareLow(source, candidate) {
  const last = Math.ceil(3800 * source.n / RATE);
  let xx = 0, yy = 0, xy = 0;
  for (let k = 1; k < last; k++) {
    const a = source.re[k], b = source.im[k], c = candidate.re[k], d = candidate.im[k];
    xx += 2 * (a * a + b * b);
    yy += 2 * (c * c + d * d);
    xy += 2 * (a * c + b * d);
  }
  const gain = xy / xx;
  return { correlation: xy / Math.sqrt(xx * yy), gain_vs_source: gain,
           relative_rmse_after_gain: Math.sqrt(Math.max(0, yy - xy * xy / xx) / yy) };
}

const signals = Object.fromEntries(Object.entries(FILES).map(([name, file]) => [name, readWav(file)]));
const spectra = Object.fromEntries(Object.entries(signals).map(([name, item]) =>
  [name, fft(item.values, item.meta.mean)]));
const bands = [[0, 3800], [3800, 8000], [8000, 16000], [16000, 24000]];
const report = { method: 'Zero-padded FFT after removing each file mean; band RMS uses original sample count.', files: {} };
const priorRun = JSON.parse(fs.readFileSync(`${ROOT}/job-16492-58258171-1/output.wav.audiosr-work/run.json`));
const currentRun = JSON.parse(fs.readFileSync(`${ROOT}/job-16492-65298531-2/output.wav.audiosr-work/run.json`));
report.run_config_differences = Object.fromEntries(
  [...new Set([...Object.keys(priorRun), ...Object.keys(currentRun)])]
    .filter(key => JSON.stringify(priorRun[key]) !== JSON.stringify(currentRun[key]))
    .map(key => [key, { guidance_3p5: priorRun[key], guidance_2p6: currentRun[key] }]));
report.job_seconds = { guidance_3p5: 390.045, guidance_2p6: 347.822 };
for (const name of Object.keys(FILES)) {
  const item = signals[name], spec = spectra[name];
  const band_rms = Object.fromEntries(bands.map(([lo, hi]) =>
    [`${lo}-${hi}Hz`, Math.sqrt(bandEnergy(spec, lo, hi) / (spec.n * spec.frames))]));
  report.files[name] = { path: FILES[name], ...item.meta, band_rms,
                         lowband_vs_source: compareLow(spectra.source, spec) };
}
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
