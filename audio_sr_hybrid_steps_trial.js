// Offline 50-step/100-step window substitution from saved AudioSR checkpoints.
// Usage: node audio_sr_hybrid_steps_trial.js job50 job100 output_dir survey.json clip_start clip_duration [suspect_db] [balance_window]
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');

const [job50, job100, outputDir, suppliedSurvey, startText = '178', durationText = '10',
  thresholdText = '8', balanceIndexText] = process.argv.slice(2);
if (!outputDir) throw new Error('Specify both saved jobs and a fresh output directory');
if (fs.existsSync(outputDir)) throw new Error(`Use a fresh output directory: ${outputDir}`);
const input50 = fs.readFileSync(path.join(job50, 'input.wav'));
const input100 = fs.readFileSync(path.join(job100, 'input.wav'));
const sha = data => crypto.createHash('sha256').update(data).digest('hex');
if (sha(input50) !== sha(input100)) throw new Error('Saved jobs do not share identical input audio');

function wav(data) {
  if (data.toString('ascii', 0, 4) !== 'RIFF' || data.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('Invalid WAV');
  }
  let format, channels, rate, bits, stride, firstData, dataBytes;
  for (let at = 12; at + 8 <= data.length;) {
    const tag = data.toString('ascii', at, at + 4);
    const size = data.readUInt32LE(at + 4);
    const first = at + 8;
    if (tag === 'fmt ') {
      format = data.readUInt16LE(first);
      channels = data.readUInt16LE(first + 2);
      rate = data.readUInt32LE(first + 4);
      stride = data.readUInt16LE(first + 12);
      bits = data.readUInt16LE(first + 14);
      if (format === 0xfffe) format = data.readUInt16LE(first + 24);
    } else if (tag === 'data') {
      firstData = first;
      dataBytes = size;
    }
    at = first + size + (size & 1);
  }
  if (channels !== 2 || !firstData || ![1, 3].includes(format)
      || ![16, 24, 32].includes(bits) || (format === 3 && bits !== 32)) {
    throw new Error('Expected stereo PCM or float WAV');
  }
  const width = bits / 8, frames = Math.floor(dataBytes / stride);
  function sample(frame, channel) {
    const p = firstData + frame * stride + channel * width;
    if (format === 3) return data.readFloatLE(p);
    if (bits === 16) return data.readInt16LE(p) / 32768;
    if (bits === 32) return data.readInt32LE(p) / 2147483648;
    const raw = data[p] | data[p+1] << 8 | data[p+2] << 16;
    return (raw & 0x800000 ? raw - 0x1000000 : raw) / 8388608;
  }
  return {rate, frames, sample};
}

function npy(file, length) {
  const data = fs.readFileSync(file);
  if (data.toString('ascii', 1, 6) !== 'NUMPY' || data[6] !== 1 || data[7] !== 0) {
    throw new Error(`Unsupported NPY: ${file}`);
  }
  const first = 10 + data.readUInt16LE(8);
  const header = data.toString('ascii', 10, first);
  if (!header.includes("'descr': '<f4'") || !header.includes(`'shape': (${length},)`)
      || data.length !== first + length * 4) throw new Error(`Unexpected NPY: ${file}`);
  return new Float32Array(data.buffer, data.byteOffset + first, length);
}

const source = wav(input50);
// The survey is an independent, read-only scan of these exact saved full-song outputs.
const surveyPath = suppliedSurvey || path.join(__dirname, 'trial-output',
  'section-analysis-20261028', 'fullsong_window_survey.json');
const survey = JSON.parse(fs.readFileSync(surveyPath, 'utf8'));
const suspectDb = Number(thresholdText);
if (!Number.isFinite(suspectDb) || suspectDb < 0) throw new Error('Invalid suspect dB threshold');
const samePath = (a, b) => path.resolve(a).toLowerCase() === path.resolve(b).toLowerCase();
if (!samePath(survey.files.source, path.join(job50, 'input.wav'))
    || !samePath(survey.files.fifty, path.join(job50, 'output.wav'))
    || !samePath(survey.files.hundred, path.join(job100, 'output.wav'))) {
  throw new Error('Survey does not belong to the selected saved jobs');
}
const suspect = survey.windows.filter(w => [0, 1].some(c =>
  w.sourceHigh8Db[c] > -50 && w.excess50Db[c] >= suspectDb) &&
  Math.abs(w.balanceShift50Db) >= 2);
const accepted = suspect.filter(w => [0, 1].some(c =>
  w.sourceHigh8Db[c] > -50 && w.excess50Db[c] - w.excess100Db[c] >= 6 &&
  w.excess100Db[c] <= 3) &&
  Math.abs(w.balanceShift100Db) + 2 <= Math.abs(w.balanceShift50Db));
if (!accepted.length) throw new Error('No saved-window replacement passed the selector');
const runs = [job50, job100].map(job => {
  const work = path.join(job, 'output.wav.audiosr-work');
  return {job, work, manifest: JSON.parse(fs.readFileSync(path.join(work, 'run.json')))};
});
const m50 = runs[0].manifest, m100 = runs[1].manifest;
if (source.rate !== 48000 || source.frames !== m50.samples || m50.samples !== m100.samples
    || m50.chunk_samples !== 245760 || m100.chunk_samples !== 245760
    || m50.overlap_samples !== 4800 || m100.overlap_samples !== 4800
    || m50.channels !== 2 || m100.channels !== 2 || m50.steps !== 50 || m100.steps !== 100
    || m50.seed !== m100.seed || m50.guidance !== m100.guidance) {
  throw new Error('Saved job geometry or inference settings do not match the trial');
}
const starts = [0], chunk = m50.chunk_samples, overlap = m50.overlap_samples;
while (starts.at(-1) + chunk < source.frames) starts.push(starts.at(-1) + chunk - overlap);
const balanceIndex = balanceIndexText === undefined ? null : Number(balanceIndexText);
if (balanceIndex !== null && (!Number.isInteger(balanceIndex) || balanceIndex < 0
    || balanceIndex >= starts.length)) throw new Error('Invalid balance window');
const clipStartSeconds = Number(startText), clipDurationSeconds = Number(durationText);
if (!Number.isFinite(clipStartSeconds) || !Number.isFinite(clipDurationSeconds)
    || clipStartSeconds < 0 || clipDurationSeconds <= 0
    || (clipStartSeconds + clipDurationSeconds) * source.rate > source.frames) {
  throw new Error('Invalid preview range');
}
const clipFirst = Math.round(clipStartSeconds * source.rate);
const clipLength = Math.round(clipDurationSeconds * source.rate);

function getWindow(run, channel, index, length) {
  const name = `channel_${String(channel).padStart(2, '0')}.chunk_${String(index).padStart(5, '0')}.npy`;
  return npy(path.join(run.work, name), length);
}
function gain(window, start, channel) {
  let sourceEnergy = 0, outputEnergy = 0;
  for (let i = 0; i < window.length; i++) {
    const s = source.sample(start + i, channel), y = window[i];
    sourceEnergy += s * s;
    outputEnergy += y * y;
  }
  return sourceEnergy <= 1e-24 ? 0 : outputEnergy <= 1e-24 ? 1
    : Math.sqrt(sourceEnergy / outputEnergy);
}
function assemble(replaceIndices, normalize = true, peakCap = false, balanceMode = null) {
  const output = new Float32Array(clipLength * 2);
  const weights = new Float32Array(clipLength);
  const used = [];
  for (let index = 0; index < starts.length; index++) {
    const start = starts[index], length = Math.min(chunk, source.frames - start);
    const first = Math.max(start, clipFirst), last = Math.min(start + length, clipFirst + clipLength);
    if (first >= last) continue;
    const model = replaceIndices.has(index) ? runs[1] : runs[0];
    const chunks = [0, 1].map(channel => getWindow(model, channel, index, length));
    const gains = normalize ? chunks.map((window, channel) => gain(window, start, channel)) : [1, 1];
    if (balanceMode && index === balanceIndex) {
      const ratio = gain(chunks[0], start, 0) / gain(chunks[1], start, 1);
      if (!(ratio > 0) || !Number.isFinite(ratio)) throw new Error('Invalid source stereo ratio');
      if (balanceMode === 'attenuate') {
        gains[0] *= Math.min(1, ratio);
        gains[1] *= Math.min(1, 1 / ratio);
      } else if (balanceMode === 'boost') {
        gains[0] *= Math.max(1, ratio);
        gains[1] *= Math.max(1, 1 / ratio);
      } else if (balanceMode === 'symmetric') {
        gains[0] *= Math.sqrt(ratio);
        gains[1] /= Math.sqrt(ratio);
      } else if (balanceMode === 'constant_power') {
        let leftEnergy = 0, rightEnergy = 0;
        for (let i = 0; i < length; i++) {
          leftEnergy += chunks[0][i] ** 2;
          rightEnergy += chunks[1][i] ** 2;
        }
        const sourceRatioSquared = ratio * ratio * leftEnergy / rightEnergy;
        const rightTarget = (leftEnergy + rightEnergy) / (1 + sourceRatioSquared);
        gains[0] *= Math.sqrt((leftEnergy + rightEnergy - rightTarget) / leftEnergy);
        gains[1] *= Math.sqrt(rightTarget / rightEnergy);
      } else throw new Error('Unknown balance mode');
    }
    if (peakCap) for (let channel = 0; channel < 2; channel++) {
      let windowPeak = 0;
      for (const value of chunks[channel]) windowPeak = Math.max(windowPeak, Math.abs(value));
      gains[channel] = Math.min(gains[channel], 0.99 / Math.max(windowPeak, 1e-12));
    }
    used.push({index, steps: model.manifest.steps, gains});
    for (let frame = first; frame < last; frame++) {
      const i = frame - start, outFrame = frame - clipFirst;
      let weight = 1;
      if (index > 0 && i < overlap) weight = Math.fround(i / (overlap - 1));
      if (index + 1 < starts.length && i >= length - overlap) {
        weight = Math.min(weight, Math.fround((length - 1 - i) / (overlap - 1)));
      }
      weights[outFrame] = Math.fround(weights[outFrame] + weight);
      for (let channel = 0; channel < 2; channel++) {
        const at = outFrame * 2 + channel;
        const scaled = Math.fround(chunks[channel][i] * gains[channel]);
        output[at] = Math.fround(output[at] + Math.fround(scaled * weight));
      }
    }
  }
  let peak = 0;
  for (let frame = 0; frame < clipLength; frame++) {
    for (let channel = 0; channel < 2; channel++) {
      const at = frame * 2 + channel;
      output[at] = Math.fround(output[at] / Math.max(weights[frame], 1e-8));
      if (!Number.isFinite(output[at])) throw new Error('Non-finite hybrid sample');
      peak = Math.max(peak, Math.abs(output[at]));
    }
  }
  return {output, peak, used};
}

function maxDifference(actual, referencePath) {
  const reference = wav(fs.readFileSync(referencePath));
  if (reference.rate !== source.rate || ![clipLength, source.frames].includes(reference.frames)) {
    throw new Error(`Reference clip mismatch: ${referencePath}`);
  }
  const offset = reference.frames === source.frames ? clipFirst : 0;
  let maximum = 0;
  for (let i = 0; i < actual.length; i++) {
    maximum = Math.max(maximum, Math.abs(actual[i] - reference.sample(offset + Math.floor(i / 2), i % 2)));
  }
  return maximum;
}

const all50 = assemble(new Set()), all100 = assemble(new Set(starts.map((_, i) => i)));
const raw50 = assemble(new Set(), false), raw100 = assemble(new Set(starts.map((_, i) => i)), false);
const error50 = maxDifference(raw50.output, path.join(job50, 'output.wav'));
const error100 = maxDifference(raw100.output, path.join(job100, 'output.wav'));
if (error50 > 2e-6 || error100 > 2e-6) {
  throw new Error(`Reassembly differs from saved A/B: 50=${error50}, 100=${error100}`);
}
const hybrid = assemble(new Set(accepted.map(w => w.index)));
const rawHybrid = assemble(new Set(accepted.map(w => w.index)), false);
const interiorChecks = accepted.flatMap(w => {
  const start = starts[w.index], length = Math.min(chunk, source.frames - start);
  const first = Math.max(clipFirst, start + overlap);
  const last = Math.min(clipFirst + clipLength, start + length - overlap);
  if (first >= last) return [];
  let maxDifferenceFromRaw100 = 0;
  for (let frame = first; frame < last; frame++) for (let channel = 0; channel < 2; channel++) {
    const at = (frame - clipFirst) * 2 + channel;
    maxDifferenceFromRaw100 = Math.max(maxDifferenceFromRaw100,
      Math.abs(rawHybrid.output[at] - raw100.output[at]));
  }
  if (maxDifferenceFromRaw100 > 1e-6) throw new Error('Raw hybrid differs inside a substituted window');
  return [{index: w.index, firstSeconds: first / source.rate,
    lastSeconds: last / source.rate, maxDifferenceFromRaw100}];
});
const safe50 = all50.peak > 1 ? assemble(new Set(), true, true) : all50;
const safe100 = all100.peak > 1 ? assemble(new Set(starts.map((_, i) => i)), true, true) : all100;
const safeHybrid = hybrid.peak > 1 ? assemble(new Set(accepted.map(w => w.index)), true, true) : hybrid;
if ([safe50, safe100, safeHybrid, raw50, raw100, rawHybrid].some(result => result.peak > 1)) {
  throw new Error('Peak-safe previews still exceed full scale');
}
function writeFloatWav(file, samples) {
  const bytes = Buffer.alloc(44 + samples.length * 4);
  bytes.write('RIFF', 0); bytes.writeUInt32LE(bytes.length - 8, 4);
  bytes.write('WAVEfmt ', 8); bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(3, 20); bytes.writeUInt16LE(2, 22);
  bytes.writeUInt32LE(source.rate, 24); bytes.writeUInt32LE(source.rate * 8, 28);
  bytes.writeUInt16LE(8, 32); bytes.writeUInt16LE(32, 34);
  bytes.write('data', 36); bytes.writeUInt32LE(samples.length * 4, 40);
  for (let i = 0; i < samples.length; i++) bytes.writeFloatLE(samples[i], 44 + i * 4);
  fs.writeFileSync(file, bytes);
}
fs.mkdirSync(outputDir);
const outputPath = path.join(outputDir, 'hybrid_50_100_peak_safe.wav');
writeFloatWav(outputPath, safeHybrid.output);
const rawHybridPath = path.join(outputDir, 'hybrid_50_100_raw.wav');
writeFloatWav(rawHybridPath, rawHybrid.output);
const sourceClip = new Float32Array(clipLength * 2);
for (let frame = 0; frame < clipLength; frame++) for (let channel = 0; channel < 2; channel++) {
  sourceClip[frame * 2 + channel] = source.sample(clipFirst + frame, channel);
}
writeFloatWav(path.join(outputDir, 'source.wav'), sourceClip);
writeFloatWav(path.join(outputDir, 'raw_50.wav'), raw50.output);
writeFloatWav(path.join(outputDir, 'raw_100.wav'), raw100.output);
writeFloatWav(path.join(outputDir, 'rms_50_peak_safe.wav'), safe50.output);
writeFloatWav(path.join(outputDir, 'rms_100_peak_safe.wav'), safe100.output);
const balanceTrials = {};
if (balanceIndex !== null) for (const mode of ['attenuate', 'symmetric', 'constant_power', 'boost']) {
  const result = assemble(new Set(starts.map((_, i) => i)), false, false, mode);
  const windowGain = result.used.find(w => w.index === balanceIndex)?.gains;
  if (result.peak > 1) {
    balanceTrials[mode] = {status: 'rejected_clipping', peak: result.peak, gain: windowGain};
    continue;
  }
  const file = path.join(outputDir, `raw_100_balance_${mode}.wav`);
  writeFloatWav(file, result.output);
  balanceTrials[mode] = {status: 'preview', file, peak: result.peak, gain: windowGain};
}
const rmsDb = samples => {
  let energy = 0;
  for (const value of samples) energy += value * value;
  return +(10 * Math.log10(Math.max(energy / samples.length, 1e-24))).toFixed(2);
};
const report = {status: 'passed', productionModified: false, sourceSha256: sha(input50),
  clipStartSeconds, clipDurationSeconds, validation: {error50, error100},
  selector: {surveyPath, suspectDb, suspectIndices: suspect.map(w => w.index),
    acceptedIndices: accepted.map(w => w.index),
    note: 'Thresholds derived from the prior song; independent listening remains necessary'},
  peakBeforeGuard: {rms50: all50.peak, rms100: all100.peak, hybrid: hybrid.peak},
  peakAfterGuard: {rms50: safe50.peak, rms100: safe100.peak, hybrid: safeHybrid.peak},
  rawHybrid: {peak: rawHybrid.peak, outputPath: rawHybridPath, interiorChecks},
  clipRmsDb: {source: rmsDb(sourceClip), raw50: rmsDb(raw50.output),
    raw100: rmsDb(raw100.output), rawHybrid: rmsDb(rawHybrid.output),
    peakSafeHybrid: rmsDb(safeHybrid.output)},
  balanceIndex, balanceTrials,
  hybrid: {peak: safeHybrid.peak, used: safeHybrid.used, outputPath},
  clips: {source: path.join(outputDir, 'source.wav'),
    raw50: path.join(outputDir, 'raw_50.wav'), raw100: path.join(outputDir, 'raw_100.wav'),
    rms50: path.join(outputDir, 'rms_50_peak_safe.wav'),
    rms100: path.join(outputDir, 'rms_100_peak_safe.wav'), hybrid: outputPath,
    rawHybrid: rawHybridPath}};
fs.writeFileSync(path.join(outputDir, 'report.json'), JSON.stringify(report, null, 2));
console.log(JSON.stringify({status: report.status, validation: report.validation,
  peakBeforeGuard: report.peakBeforeGuard, peakAfterGuard: report.peakAfterGuard,
  rawHybrid: report.rawHybrid, selector: report.selector, outputPath}, null, 2));
