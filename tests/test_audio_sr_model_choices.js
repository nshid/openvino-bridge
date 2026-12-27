const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../audacity4-native/effects/super_resolution.js"), "utf8");
const match = source.match(/function modelChoices\(sr\) \{[\s\S]*?\n\}/);
assert.ok(match, "AudioSR model choice function exists");
const modelChoices = vm.runInNewContext(`${match[0]}; modelChoices`);
const tokens = (sr) => Array.from(modelChoices(sr), (choice) => choice.token).join(",");

assert.equal(tokens({ backend: "openvino", available_models: ["basic", "speech"] }), "basic,speech");
assert.equal(tokens({ backend: "openvino", available_models: ["speech"] }), "speech");
assert.equal(tokens({ backend: "openvino", available_models: ["basic"] }), "basic");
assert.equal(tokens({ backend: "openvino" }), "basic,speech");
assert.equal(tokens({ backend: "upstream-pytorch", device: "DML", available_models: ["basic", "speech"] }), "basic");
console.log("AudioSR model choices: OK");
