// Verify that one installed transcription extension exposes every selected model.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

const effectSource = fs.readFileSync(
    path.join(__dirname, "..", "audacity4-native", "effects", "transcription.js"), "utf8");
const installedConfig = process.argv[2] ? JSON.parse(fs.readFileSync(process.argv[2], "utf8")) : {
    transcription: {
        model_name: "ggml-base.bin",
        available_models: ["ggml-base.bin", "ggml-small.en-tdrz.bin"],
        speaker_turns_available: true
    }
};
const extensionRoot = "C:/isolated/openvino-bridge-transcription";
const native = {
    dispatch(name) {
        if (name === "bundle_root") return extensionRoot;
        if (name === "read_text") return JSON.stringify(installedConfig);
        throw new Error(`Unexpected native call: ${name}`);
    }
};
const exportsObject = {};
vm.runInNewContext(effectSource, {
    exports: exportsObject,
    require(name) {
        if (name === "Audacity.Project") return {};
        if (name === "MuseApi.Native") return { open: () => native };
        throw new Error(`Unexpected module: ${name}`);
    }
}, { filename: "transcription.js" });
const effect = exportsObject.createEffect();
const parameters = effect.parameters();
const modelParameter = parameters.find((item) => item.id === "whisperModel");
assert(modelParameter, "Audacity must expose a Whisper model selector");
assert.deepEqual(Array.from(modelParameter.choices, (choice) => choice.token),
                 Array.from(installedConfig.transcription.available_models));
assert.equal(modelParameter.defaultValue, "ggml-base.bin");
assert.match(effect.validate({ whisperModel: "ggml-base.bin", speakerLabels: true }),
             /Small English/);
assert.equal(effect.validate({ whisperModel: "ggml-small.en-tdrz.bin", speakerLabels: true }), "");
installedConfig.transcription.available_models = [
    "ggml-base.bin", "ggml-small.bin", "ggml-small.en-tdrz.bin", "ggml-medium.bin",
    "ggml-large-v1.bin", "ggml-large-v2.bin", "ggml-large-v3.bin"
];
assert.deepEqual(Array.from(effect.parameters().find((item) => item.id === "whisperModel").choices,
                            (choice) => choice.token), installedConfig.transcription.available_models);
console.log("Transcription model choices: OK");
