const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "audacity4-native", "effects",
    "music_generation.js"), "utf8");

async function run(seconds) {
    const exports = {};
    let workerArgs;
    const native = {
        dispatch(name) {
            if (name === "bundle_root") return "/bundle";
            if (name === "read_text") return JSON.stringify({ music_generation: {
                python: "/python", model_root: "/models" } });
            if (name === "job_dir") return "/job";
            if (name === "safe_threads") return 2;
            throw new Error(`Unexpected native call: ${name}`);
        },
        dispatchWorker(name, args) {
            assert.equal(name, "run");
            workerArgs = args;
            return Promise.reject(new Error("worker probe complete"));
        }
    };
    vm.runInNewContext(source, { exports, require(name) {
        if (name === "Audacity.Project") return { beginEdit: () => ({
            selection: { start: 4, end: 4 + seconds } }) };
        if (name === "MuseApi.Native") return { open: () => native };
        throw new Error(`Unexpected module: ${name}`);
    } }, { filename: "music_generation.js" });
    const effect = exports.createEffect();
    const settings = { prompt: "Original ambient piano", channels: "1", device: "CPU",
        seed: 1, guidance: 3, topK: 250, preventSystemSleep: false };
    if (seconds < 1 || seconds > 300 || seconds !== Math.round(seconds)) {
        assert.throws(() => effect.process(settings, {}, {}), /Duration must be 1/);
        assert.equal(workerArgs, undefined);
    } else {
        await assert.rejects(effect.process(settings, {}, {}), /worker probe complete/);
        assert.equal(workerArgs[19], seconds * 50);
    }
}

(async () => {
    for (const seconds of [1, 5, 30, 300, 0.5, 301, 5.5]) await run(seconds);
    console.log("MusicGen built-in duration handoff: OK");
})().catch(error => { console.error(error); process.exitCode = 1; });
