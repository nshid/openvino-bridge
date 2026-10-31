// Read-only sample-jump check around AudioSR window crossfades.
// Usage: node audio_sr_boundary_probe.js clip_start report.json source.wav comparison1.wav comparison2.wav candidate.wav [boundary_csv]
const fs = require('node:fs');
const [startText, reportPath, ...rest] = process.argv.slice(2);
const files = rest.slice(0, 4);
if (files.length !== 4 || fs.existsSync(reportPath)) throw new Error('Specify fresh report and four WAVs');
const clipStart = Number(startText);
function wav(file) {
  const b = fs.readFileSync(file);
  let at = 12, data = -1, size = 0, rate, format, channels, bits;
  while (at + 8 <= b.length) {
    const tag = b.toString('ascii', at, at + 4), n = b.readUInt32LE(at + 4), first = at + 8;
    if (tag === 'fmt ') {
      format = b.readUInt16LE(first); channels = b.readUInt16LE(first + 2);
      rate = b.readUInt32LE(first + 4); bits = b.readUInt16LE(first + 14);
    }
    if (tag === 'data') { data = first; size = n; }
    at = first + n + (n & 1);
  }
  if (format !== 3 || channels !== 2 || bits !== 32 || rate !== 48000 || data < 0)
    throw new Error(`Expected 48-kHz stereo float32: ${file}`);
  return {file, frames: size / 8,
    sample: (frame, channel) => b.readFloatLE(data + frame * 8 + channel * 4)};
}
const waves = files.map(wav);
if (waves.some(w => w.frames !== waves[0].frames)) throw new Error('Clip lengths differ');
const boundarySeconds = rest[4] ? rest[4].split(',').map(Number) : [25.1, 25.2, 35.14, 35.24];
if (boundarySeconds.some(x => !Number.isFinite(x))) throw new Error('Invalid boundary seconds');
const rows = boundarySeconds.map(seconds => {
  const frame = Math.round((seconds - clipStart) * 48000);
  if (frame < 2401 || frame + 2401 >= waves[0].frames) throw new Error('Boundary outside clip');
  const measurements = waves.map(w => [0, 1].map(channel => {
    const derivative = i => Math.abs(w.sample(i, channel) - w.sample(i - 1, channel));
    const atBoundary = derivative(frame);
    const neighborhood = [];
    for (let i = frame - 2400; i <= frame + 2400; i++) neighborhood.push(derivative(i));
    neighborhood.sort((a, b) => a - b);
    const p99 = neighborhood[Math.floor(0.99 * (neighborhood.length - 1))];
    return {jump: atBoundary, p99, ratio: atBoundary / Math.max(p99, 1e-12)};
  }));
  return {seconds, source: measurements[0], raw50: measurements[1],
    raw100: measurements[2], hybrid: measurements[3]};
});
const report = {status: 'measured', note: 'Derivative ratio is a click diagnostic, not a listening verdict',
  clipStart, files, rows};
fs.writeFileSync(reportPath, JSON.stringify(report, null, 2));
console.log(JSON.stringify({reportPath, rows}, null, 2));
