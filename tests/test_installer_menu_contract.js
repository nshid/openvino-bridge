// Exercise the real effect menus with the configuration flags written by setup.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.join(__dirname, "..", "audacity4-native", "effects");
function parameters(file, config) {
    const exported = {};
    const native = { dispatch(name) {
        if (name === "bundle_root") return "/isolated/extension";
        if (name === "read_text") return JSON.stringify(config);
        throw new Error(`Unexpected native call ${name}`);
    }};
    vm.runInNewContext(fs.readFileSync(path.join(root, file), "utf8"), {
        exports: exported,
        require(name) {
            if (name === "Audacity.Project") return {};
            if (name === "MuseApi.Native") return { open: () => native };
            throw new Error(`Unexpected module ${name}`);
        }
    }, { filename: file });
    return exported.createEffect().parameters();
}
function choices(params, id) {
    const option = params.find(item => item.id === id);
    assert.ok(option, `${id} is exposed`);
    return Array.from(option.choices, item => item.token);
}

const audioSrSource = fs.readFileSync(path.join(root, "super_resolution.js"), "utf8");
const precisionSource = audioSrSource.match(/function precisionChoices\(sr\) \{[\s\S]*?\n\}/);
assert.ok(precisionSource);
const precisionChoices = vm.runInNewContext(`${precisionSource[0]}; precisionChoices`);
assert.deepEqual(Array.from(precisionChoices({ backend: "openvino" }), x => x.token), ["auto"]);
assert.deepEqual(Array.from(precisionChoices({ backend: "openvino", ddpm_directml_experimental: true,
    ddpm_fp32_model_dir: "fp32", ddpm_fp16_model_dir: "fp16" }), x => x.token),
    ["fp32", "fp16", "auto"]);

assert.deepEqual(choices(parameters("noise_suppression.js", {
    noise_suppression: { available_models: ["deepfilternet2", "denseunet"] }
}), "noiseModel"), ["deepfilternet2", "denseunet"]);

assert.deepEqual(choices(parameters("music_separation.js", {
    music_separation: { torch_python: "python", onnx_model_cpu: "cpu.onnx" }
}), "device"), ["CPU"]);
assert.deepEqual(choices(parameters("music_separation.js", {
    music_separation: { torch_python: "python", onnx_model_dml: "dml.onnx",
        onnx_python_dml: "python", openvino_model_root: "models", openvino_python: "python" }
}), "device"), ["CPU", "DML", "GPU"]);

assert.deepEqual(choices(parameters("music_generation.js", {
    music_generation: { stereo_available: false, gpu_stereo_available: false,
        openvino_gpu_available: false }
}), "channels"), ["1"]);
const musicgen = parameters("music_generation.js", {
    music_generation: { stereo_available: true, gpu_stereo_available: true,
        openvino_gpu_available: false }
});
assert.deepEqual(choices(musicgen, "channels"), ["1", "2"]);
assert.deepEqual(choices(musicgen, "device"), ["CPU", "GPU"]);
assert.equal(musicgen.some(item => item.id === "duration"), false,
    "MusicGen uses Audacity's built-in generator Duration control");
for (const configFile of process.argv.slice(2)) {
    const installed = JSON.parse(fs.readFileSync(configFile, "utf8"));
    if (installed.super_resolution) {
        const sr = installed.super_resolution;
        const precision = Array.from(precisionChoices(sr), choice => choice.token);
        if (sr.ddpm_directml_experimental && sr.ddpm_fp32_model_dir) {
            assert.ok(precision.includes("fp32"), `${configFile}: FP32 AudioSR option`);
        }
        if (sr.ddpm_directml_experimental && sr.ddpm_fp16_model_dir) {
            assert.ok(precision.includes("fp16"), `${configFile}: FP16 AudioSR option`);
        }
    }
    if (installed.music_separation) {
        const devices = choices(parameters("music_separation.js", installed), "device");
        assert.ok(devices.includes("CPU"), `${configFile}: music separation CPU`);
        if (installed.music_separation.openvino_model_root && installed.music_separation.openvino_python) {
            assert.ok(devices.includes("GPU"), `${configFile}: Intel GPU option`);
        }
    }
    if (installed.noise_suppression) {
        assert.deepEqual(choices(parameters("noise_suppression.js", installed), "noiseModel"),
            installed.noise_suppression.available_models, `${configFile}: selected noise models`);
    }
    if (installed.music_generation) {
        const channels = choices(parameters("music_generation.js", installed), "channels");
        assert.deepEqual(channels, installed.music_generation.stereo_available ? ["1", "2"] : ["1"],
            `${configFile}: MusicGen channels`);
        const devices = choices(parameters("music_generation.js", installed), "device");
        assert.equal(devices.includes("GPU"), Boolean(installed.music_generation.gpu_stereo_available ||
            installed.music_generation.openvino_gpu_available), `${configFile}: MusicGen GPU`);
    }
    if (installed.transcription) {
        assert.deepEqual(choices(parameters("transcription.js", installed), "whisperModel"),
            installed.transcription.available_models, `${configFile}: installed Whisper models`);
    }
}
console.log("Installer-to-menu option contract: OK");
