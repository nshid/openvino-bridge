// Analyze aligned float32 stereo excerpts without modifying the audio.
// Usage: node analyze_audiosr_sections.js clip_start_seconds source.wav baseline50.wav rms50.wav rms100.wav
const fs = require('node:fs');

const [startText, ...paths] = process.argv.slice(2);
if (paths.length !== 4) {
  throw new Error('Usage: node analyze_audiosr_sections.js start_seconds source.wav baseline50.wav rms50.wav rms100.wav');
}
const clipStart = Number(startText);
if (!Number.isFinite(clipStart) || clipStart < 0) throw new Error('Invalid start time');

function readWave(file) {
  const data = fs.readFileSync(file);
  if (data.toString('ascii', 0, 4) !== 'RIFF' || data.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error(`Invalid WAV: ${file}`);
  }
  let format, channels, rate, bits, dataStart, dataBytes;
  for (let at = 12; at + 8 <= data.length;) {
    const tag = data.toString('ascii', at, at + 4);
    const size = data.readUInt32LE(at + 4);
    const first = at + 8;
    if (tag === 'fmt ') {
      format = data.readUInt16LE(first);
      channels = data.readUInt16LE(first + 2);
      rate = data.readUInt32LE(first + 4);
      bits = data.readUInt16LE(first + 14);
    } else if (tag === 'data') {
      dataStart = first;
      dataBytes = size;
    }
    at = first + size + (size & 1);
  }
  if (format !== 3 || channels !== 2 || bits !== 32 || !dataStart || dataBytes % 8) {
    throw new Error(`Expected float32 stereo WAV: ${file}`);
  }
  const frames = dataBytes / 8;
  return {file, rate, frames, sample: (frame, channel) =>
    data.readFloatLE(dataStart + frame * 8 + channel * 4)};
}

const waves = paths.map(readWave);
if (waves.some(w => w.rate !== waves[0].rate || w.frames !== waves[0].frames)) {
  throw new Error('Excerpts are not aligned');
}

function highpass(rate, frequency) {
  // Two cascaded Butterworth-like biquads. This is an energy diagnostic,
  // not a reconstruction or listening filter.
  const omega = 2 * Math.PI * frequency / rate;
  const c = Math.cos(omega), s = Math.sin(omega), q = Math.SQRT1_2;
  const alpha = s / (2 * q), a0 = 1 + alpha;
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

const binFrames = waves[0].rate / 2;
const bands = [4000, 8000, 12000];
const names = ['source', 'baseline50', 'rms50', 'rms100'];
const rows = [];
for (let w = 0; w < waves.length; w++) {
  const filters = [0, 1].map(() => bands.map(f => highpass(waves[w].rate, f)));
  const result = [];
  for (let start = 0; start < waves[w].frames; start += binFrames) {
    const end = Math.min(start + binFrames, waves[w].frames);
    const full = [0, 0], high = [0, 1].map(() => [0, 0, 0]);
    for (let frame = start; frame < end; frame++) {
      for (let channel = 0; channel < 2; channel++) {
        const x = waves[w].sample(frame, channel);
        full[channel] += x * x;
        for (let b = 0; b < bands.length; b++) {
          const y = filters[channel][b](x);
          high[channel][b] += y * y;
        }
      }
    }
    const db = energy => 10 * Math.log10(Math.max(energy / ((end - start) * 2), 1e-24));
    const bandDb = bands.map((_, b) => db(high[0][b] + high[1][b]));
    result.push({seconds: +(clipStart + start / waves[w].rate).toFixed(2),
      fullDb: +db(full[0] + full[1]).toFixed(2),
      leftDb: +(10 * Math.log10(Math.max(full[0] / (end - start), 1e-24))).toFixed(2),
      rightDb: +(10 * Math.log10(Math.max(full[1] / (end - start), 1e-24))).toFixed(2),
      high8LeftDb: +(10 * Math.log10(Math.max(high[0][1] / (end - start), 1e-24))).toFixed(2),
      high8RightDb: +(10 * Math.log10(Math.max(high[1][1] / (end - start), 1e-24))).toFixed(2),
      high4Db: +bandDb[0].toFixed(2), high8Db: +bandDb[1].toFixed(2),
      high12Db: +bandDb[2].toFixed(2)});
  }
  rows.push(result);
}
const paired = rows[0].map((source, i) => ({seconds: source.seconds,
  source, baseline50: rows[1][i], rms50: rows[2][i], rms100: rows[3][i],
  excess8: [1, 2, 3].map(w => +(rows[w][i].high8Db - source.high8Db).toFixed(2)),
  balance: [0, 1, 2, 3].map(w => +(rows[w][i].leftDb - rows[w][i].rightDb).toFixed(2))}));
console.log(JSON.stringify({clipStart, duration: waves[0].frames / waves[0].rate,
  files: Object.fromEntries(paths.map((p, i) => [names[i], p])), rows: paired}, null, 2));
