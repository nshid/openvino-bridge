const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "audacity4-native", "effects",
    "music_separation.js"), "utf8");

async function check(channels) {
    const exports = {};
    const left = new Float32Array([0.1, 0.2, 0.3, 0.4]);
    const right = new Float32Array([0.5, 0.6, 0.7, 0.8]);
    let readerOptions;
    let written;
    const native = {
        dispatch(name, args) {
            if (name === "bundle_root") return "/bundle";
            if (name === "read_text") return JSON.stringify({ music_separation: {
                torch_python: "/python" } });
            if (name === "job_dir") return "/job";
            if (name === "writer_open") return 1;
            if (name === "writer_write") { written = args; return 4; }
            if (name === "writer_close") return true;
            if (name === "safe_threads") return 2;
            throw new Error(`Unexpected native call: ${name}`);
        },
        dispatchWorker() { return Promise.reject(new Error("input probe complete")); }
    };
    const track = {
        channelCount: channels,
        sampleRate: 44100,
        openReader(options) {
            readerOptions = options;
            let read = false;
            return { read() {
                if (read) return null;
                read = true;
                return { sampleCount: 4, channels: channels === 1 ? [left] : [left, right],
                    release() {} };
            } };
        }
    };
    vm.runInNewContext(source, { exports, require(name) {
        if (name === "Audacity.Project") return { beginEdit: () => ({ selection: {
            audioTracks: [track], start: 0, end: 4 / 44100 } }) };
        if (name === "MuseApi.Native") return { open: () => native };
        throw new Error(`Unexpected module: ${name}`);
    } }, { filename: "music_separation.js" });
    const effect = exports.createEffect();
    await assert.rejects(effect.process({ device: "CPU" }, {}, { report: () => true }),
        /input probe complete/);
    assert.equal(readerOptions.channelCount, channels);
    assert.equal(written[1], left);
    assert.equal(written[2], channels === 1 ? left : right);
}

(async () => {
    await check(1);
    await check(2);
    console.log("Music separation mono and stereo input handoff: OK");
})().catch(error => { console.error(error); process.exitCode = 1; });
