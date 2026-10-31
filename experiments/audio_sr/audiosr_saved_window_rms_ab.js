// Offline AudioSR RMS A/B from saved float32 .npy windows. No model calls.
// Usage: node audiosr_saved_window_rms_ab.js JOB_DIR OUTPUT_DIR
const fs = require('node:fs');
const path = require('node:path');

const [jobDir, outputDir, clipPreset = 'standard'] = process.argv.slice(2);
if (!jobDir || !outputDir) throw new Error('Specify saved job and fresh output directory');
if (!['standard', 'tail'].includes(clipPreset)) throw new Error('Clip preset must be standard or tail');
if (fs.existsSync(outputDir)) throw new Error(`Use a fresh output directory: ${outputDir}`);
const sourcePath = path.join(jobDir, 'input.wav');
const savedPath = path.join(jobDir, 'output.wav');
const work = `${savedPath}.audiosr-work`;
const run = JSON.parse(fs.readFileSync(path.join(work, 'run.json'), 'utf8'));

function wav(file) {
  const bytes = fs.readFileSync(file);
  if (bytes.toString('ascii', 0, 4) !== 'RIFF' || bytes.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error(`Not WAV: ${file}`);
  }
  let format, channels, rate, bits, stride, dataStart, dataSize;
  for (let at = 12; at + 8 < bytes.length;) {
    const kind = bytes.toString('ascii', at, at + 4);
    const size = bytes.readUInt32LE(at + 4);
    const first = at + 8;
    if (kind === 'fmt ') {
      format = bytes.readUInt16LE(first);
      channels = bytes.readUInt16LE(first + 2);
      rate = bytes.readUInt32LE(first + 4);
      stride = bytes.readUInt16LE(first + 12);
      bits = bytes.readUInt16LE(first + 14);
      if (format === 0xfffe) format = bytes.readUInt16LE(first + 24);
    }
    if (kind === 'data') { dataStart = first; dataSize = size; }
    at = first + size + (size & 1);
  }
  if (channels !== 2 || !dataStart) throw new Error(`Expected stereo WAV: ${file}`);
  const frames = Math.floor(dataSize / stride);
  function sample(frame, channel) {
    const at = dataStart + frame * stride + channel * bits / 8;
    if (format === 3 && bits === 32) return bytes.readFloatLE(at);
    if (format === 1 && bits === 24) {
      const raw = bytes[at] | bytes[at + 1] << 8 | bytes[at + 2] << 16;
      return (raw & 0x800000 ? raw - 0x1000000 : raw) / 8388608;
    }
    throw new Error(`Unsupported WAV format ${format}/${bits}: ${file}`);
  }
  return {frames, rate, sample};
}

function npy(file, expected) {
  const bytes = fs.readFileSync(file);
  if (bytes.toString('ascii', 1, 6) !== 'NUMPY' || bytes[6] !== 1 || bytes[7] !== 0) {
    throw new Error(`Unsupported NPY version: ${file}`);
  }
  const offset = 10 + bytes.readUInt16LE(8);
  const header = bytes.toString('ascii', 10, offset);
  if (!header.includes("'descr': '<f4'") || !header.includes(`'shape': (${expected},)`)
      || bytes.length !== offset + expected * 4) {
    throw new Error(`Unexpected NPY shape/type: ${file}: ${header}`);
  }
  return new Float32Array(bytes.buffer, bytes.byteOffset + offset, expected);
}

const source = wav(sourcePath);
const saved = wav(savedPath);
if (source.rate !== run.sample_rate || source.frames !== run.samples ||
    saved.rate !== source.rate || saved.frames !== source.frames || run.channels !== 2) {
  throw new Error('Source/output/manifest mismatch');
}
const starts = [0];
while (starts.at(-1) + run.chunk_samples < source.frames) {
  starts.push(starts.at(-1) + run.chunk_samples - run.overlap_samples);
}
const windows = starts.map((start, index) => {
  const length = Math.min(run.chunk_samples, source.frames - start);
  const chunks = [0, 1].map(channel => npy(path.join(work,
    `channel_${String(channel).padStart(2, '0')}.chunk_${String(index).padStart(5, '0')}.npy`), length));
  const inputEnergy = [0, 0], outputEnergy = [0, 0], peak = [0, 0], sourcePeak = [0, 0];
  for (let i = 0; i < length; i++) for (let channel = 0; channel < 2; channel++) {
    const a = source.sample(start + i, channel), b = chunks[channel][i];
    inputEnergy[channel] += a * a;
    outputEnergy[channel] += b * b;
    sourcePeak[channel] = Math.max(sourcePeak[channel], Math.abs(a));
    peak[channel] = Math.max(peak[channel], Math.abs(b));
  }
  return {start, length, chunks, inputEnergy, outputEnergy, peak, sourcePeak};
});
const finalPeak = Math.max(...windows.at(-1).sourcePeak);
const priorPeak = Math.max(...windows.at(-2).sourcePeak);
if (!(finalPeak <= 0.005 && finalPeak <= 0.02 * priorPeak)) {
  throw new Error('Final window does not qualify for quiet-tail bypass');
}

function gains(window, mode) {
  if (mode === 'baseline') return [1, 1];
  const ratios = [0, 1].map(channel => Math.sqrt(window.inputEnergy[channel] /
    Math.max(window.outputEnergy[channel], 1e-24)));
  if (mode === 'intel_exact' || mode === 'intel_exact_tail_bypass') return ratios;
  if (mode === 'intel_peak_capped') return ratios.map((gain, channel) =>
    Math.min(gain, 0.99 / Math.max(window.peak[channel], 1e-12)));
  const linked = Math.sqrt((window.inputEnergy[0] + window.inputEnergy[1]) /
    Math.max(window.outputEnergy[0] + window.outputEnergy[1], 1e-24));
  if (mode === 'linked_peak_capped') {
    const gain = Math.min(linked, 0.99 / Math.max(...window.peak, 1e-12));
    return [gain, gain];
  }
  throw new Error(`Unknown mode: ${mode}`);
}

function assemble(mode) {
  const output = new Float32Array(source.frames * 2);
  const weights = new Float32Array(source.frames);
  const details = [];
  windows.forEach((window, index) => {
    const gain = gains(window, mode);
    details.push({index, seconds: window.start / source.rate,
      inputRms: window.inputEnergy.map(e => Math.sqrt(e / window.length)),
      outputRms: window.outputEnergy.map(e => Math.sqrt(e / window.length)), gain});
    for (let i = 0; i < window.length; i++) {
      let weight = 1;
      if (index > 0 && i < run.overlap_samples) {
        weight = Math.fround(i / (run.overlap_samples - 1));
      }
      if (index + 1 < windows.length && i >= window.length - run.overlap_samples) {
        const remaining = window.length - 1 - i;
        weight = Math.min(weight, Math.fround(remaining / (run.overlap_samples - 1)));
      }
      const frame = window.start + i;
      weights[frame] = Math.fround(weights[frame] + weight);
      for (let channel = 0; channel < 2; channel++) {
        const at = frame * 2 + channel;
        const value = mode === 'intel_exact_tail_bypass' && index === windows.length - 1 ?
          source.sample(frame, channel) : window.chunks[channel][i];
        const scaled = mode === 'intel_exact_tail_bypass' && index === windows.length - 1 ?
          Math.fround(value) : Math.fround(value * gain[channel]);
        output[at] = Math.fround(output[at] + Math.fround(scaled * weight));
      }
    }
  });
  let peak = 0, samplesOverOne = 0, maxBaselineError = 0;
  for (let frame = 0; frame < source.frames; frame++) {
    for (let channel = 0; channel < 2; channel++) {
      const at = frame * 2 + channel;
      output[at] = Math.fround(output[at] / Math.max(weights[frame], 1e-8));
      peak = Math.max(peak, Math.abs(output[at]));
      if (Math.abs(output[at]) > 1) samplesOverOne++;
      if (mode === 'baseline') {
        maxBaselineError = Math.max(maxBaselineError,
          Math.abs(output[at] - saved.sample(frame, channel)));
      }
    }
  }
  return {output, peak, samplesOverOne, maxBaselineError, details};
}

function writePreview(file, mode, result, begin, duration) {
  const first = Math.round(begin * source.rate);
  const count = Math.round(duration * source.rate);
  const bytes = Buffer.alloc(44 + count * 8);
  bytes.write('RIFF', 0); bytes.writeUInt32LE(bytes.length - 8, 4);
  bytes.write('WAVEfmt ', 8); bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(3, 20); bytes.writeUInt16LE(2, 22);
  bytes.writeUInt32LE(source.rate, 24); bytes.writeUInt32LE(source.rate * 8, 28);
  bytes.writeUInt16LE(8, 32); bytes.writeUInt16LE(32, 34);
  bytes.write('data', 36); bytes.writeUInt32LE(count * 8, 40);
  for (let i = 0; i < count; i++) for (let channel = 0; channel < 2; channel++) {
    const value = mode === 'source' ? source.sample(first + i, channel) :
      result.output[(first + i) * 2 + channel];
    bytes.writeFloatLE(value, 44 + i * 8 + channel * 4);
  }
  fs.writeFileSync(file, bytes);
}

const baseline = assemble('baseline');
if (baseline.maxBaselineError > 2 / 8388608) {
  throw new Error(`Checkpoint reassembly mismatch: ${baseline.maxBaselineError}`);
}
fs.mkdirSync(outputDir, {recursive: false});
const clips = clipPreset === 'tail' ? [[187, 5.84, 'tail']] :
  [[137, 12, 'level'], [178, 10, 'stereo']];
const report = {source: sourcePath, saved: savedPath, jobManifest: path.join(work, 'run.json'),
  windows: windows.length, baselineMaxAbsError: baseline.maxBaselineError, modes: {}, clips: {}};
for (const mode of ['source', 'baseline', 'intel_exact', 'intel_peak_capped',
                    'linked_peak_capped', 'intel_exact_tail_bypass']) {
  const result = mode === 'source' ? null : mode === 'baseline' ? baseline : assemble(mode);
  if (result && !Number.isFinite(result.peak)) throw new Error(`Non-finite candidate: ${mode}`);
  if (result) report.modes[mode] = {peak: result.peak,
    samplesOverOne: result.samplesOverOne, windows: result.details};
  for (const [begin, duration, label] of clips) {
    const file = path.join(outputDir, `${label}_${mode}.wav`);
    writePreview(file, mode, result, begin, duration);
    report.clips[`${label}_${mode}`] = file;
  }
}
fs.writeFileSync(path.join(outputDir, 'report.json'), JSON.stringify(report, null, 2));
console.log(JSON.stringify({status: 'validated', baselineMaxAbsError: report.baselineMaxAbsError,
  windows: report.windows, modes: Object.fromEntries(Object.entries(report.modes).map(
    ([name, value]) => [name, {peak: value.peak, samplesOverOne: value.samplesOverOne}])),
  outputDir}, null, 2));
