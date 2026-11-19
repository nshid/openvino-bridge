const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const source = fs.readFileSync(path.join(__dirname, "..", "audacity4-native", "effects", "super_resolution.js"), "utf8");
const context = { exports: {}, require: function () { return {}; } };
vm.runInNewContext(source + "\nexports.precisionChoices = precisionChoices; exports.modelChoices = modelChoices; exports.pathJoin = pathJoin; exports.rmsOption = rmsOption;", context);
const choices = context.exports.precisionChoices;

test("native effect paths use the host path separator", function () {
    assert.equal(context.exports.pathJoin("/home/user/bridge/", "ov_bridge.py"),
                 "/home/user/bridge/ov_bridge.py");
    assert.equal(context.exports.pathJoin("D:\\example\\", "ov_bridge.py"),
                 "D:\\example\\ov_bridge.py");
});

test("both registered models show FP32 first", function () {
    const tokens = Array.from(choices({
        ddpm_directml_experimental: true,
        ddpm_directml_precision: "fp32",
        ddpm_directml_model_dir: "fp32",
        ddpm_fp16_model_dir: "fp16"
    }), item => item.token);
    assert.deepEqual(tokens, ["fp32", "fp16", "auto"]);
});

test("unregistered second model is not offered", function () {
    const tokens = Array.from(choices({
        ddpm_directml_experimental: true,
        ddpm_directml_precision: "fp32",
        ddpm_directml_model_dir: "fp32"
    }), item => item.token);
    assert.deepEqual(tokens, ["fp32", "auto"]);
});

test("CPU-only configuration preserves installed default", function () {
    assert.equal(choices({ ddpm_directml_experimental: false })[0].token, "auto");
});

test("bounded Linux DirectML offers FP32 and an experimental FP16 choice", function () {
    const tokens = Array.from(choices({backend: "upstream-pytorch", device: "DML"}),
                              item => item.token);
    assert.deepEqual(tokens, ["fp32", "fp16", "auto"]);
});

test("effect dialog defaults to FP32 when both models are registered", function () {
    const configuration = { super_resolution: {
        ddpm_directml_experimental: true,
        ddpm_directml_precision: "fp32",
        ddpm_directml_model_dir: "fp32",
        ddpm_fp16_model_dir: "fp16"
    } };
    const native = { open: function () { return { dispatch: function (name) {
        return name === "bundle_root" ? "bundle" : JSON.stringify(configuration);
    } }; } };
    const app = { exports: {}, require: function (name) {
        return name === "MuseApi.Native" ? native : { selection: null };
    } };
    vm.runInNewContext(source, app);
    const precision = app.exports.createEffect().parameters().find(item => item.id === "precision");
    assert.equal(precision.defaultValue, "fp32");
    assert.deepEqual(Array.from(precision.choices, item => item.token), ["fp32", "fp16", "auto"]);
});

test("AudioSR offers only Intel's Basic and Speech models", function () {
    assert.deepEqual(Array.from(context.exports.modelChoices({}), item => item.token),
                     ["basic", "speech"]);
    assert.deepEqual(Array.from(context.exports.modelChoices({hp_codecx: {enabled: true}}),
                                item => item.token), ["basic", "speech"]);
});

test("dialog exposes Intel-style level, seed, and guidance defaults", function () {
    const app = { exports: {}, require: function () { return { selection: null }; } };
    vm.runInNewContext(source, app);
    const parameters = app.exports.createEffect().parameters();
    const byId = Object.fromEntries(Array.from(parameters, item => [item.id, item]));
    assert.equal(byId.matchSourceRmsV2.type, "bool");
    assert.equal(byId.matchSourceRmsV2.defaultValue, true);
    assert.equal(byId.normalizeRms, undefined);
    assert.equal(byId.seed.defaultValue, 42);
    assert.equal(byId.guidance.defaultValue, 3.5);
    assert.equal(byId.preventSystemSleep.type, "bool");
    assert.equal(byId.preventSystemSleep.defaultValue, true);
    assert.deepEqual(Array.from(byId.modelV2.choices, item => item.token), ["basic", "speech"]);
    assert.equal(byId.model, undefined);
});

test("RMS checkbox maps to the existing worker protocol", function () {
    assert.equal(context.exports.rmsOption({ matchSourceRmsV2: true }), "on");
    assert.equal(context.exports.rmsOption({ matchSourceRmsV2: false }), "off");
    assert.throws(() => context.exports.rmsOption({ matchSourceRmsV2: "off" }),
                  /match output RMS/);
});
