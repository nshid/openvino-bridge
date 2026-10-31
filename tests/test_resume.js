const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const source = fs.readFileSync(path.join(__dirname, "..", "audacity4-native", "effects", "super_resolution.js"), "utf8");
const context = { exports: {}, require: function () { return {}; } };
vm.runInNewContext(source + "\nexports.runWithCompatibleResume = runWithCompatibleResume;", context);
const runWithCompatibleResume = context.exports.runWithCompatibleResume;

test("incompatible 10.24-second checkpoint starts a fresh 5.12-second job", async function () {
    const calls = [];
    let fallbackCount = 0;
    const result = await runWithCompatibleResume("old-job", "fresh-job", function (job, resume) {
        calls.push([job, resume]);
        return job === "old-job" ? Promise.reject(new Error("AudioSR failed (exit 1)")) : Promise.resolve();
    }, function () {
        return "RuntimeError: Checkpoint settings/input do not match this run: old-job\\output.wav.audiosr-work";
    }, function () { fallbackCount += 1; });
    assert.equal(result, "fresh-job");
    assert.deepEqual(calls, [["old-job", true], ["fresh-job", false]]);
    assert.equal(fallbackCount, 1);
});

test("compatible checkpoint resumes without starting a fresh job", async function () {
    const calls = [];
    const result = await runWithCompatibleResume("old-job", "fresh-job", function (job, resume) {
        calls.push([job, resume]);
        return Promise.resolve();
    }, function () { throw new Error("Log should not be read"); }, function () {
        throw new Error("Fallback should not run");
    });
    assert.equal(result, "old-job");
    assert.deepEqual(calls, [["old-job", true]]);
});

test("worker failure is reported without retrying", async function () {
    const calls = [];
    const failure = new Error("AudioSR failed (exit 1)");
    await assert.rejects(runWithCompatibleResume("old-job", "fresh-job", function (job, resume) {
        calls.push([job, resume]);
        return Promise.reject(failure);
    }, function () { return "RuntimeError: GPU worker failed"; }, function () {
        throw new Error("Fallback should not run");
    }), function (error) { return error === failure; });
    assert.deepEqual(calls, [["old-job", true]]);
});

test("fresh job failure and missing logs do not trigger another attempt", async function () {
    const failure = new Error("AudioSR failed (exit 1)");
    let calls = 0;
    await assert.rejects(runWithCompatibleResume("", "fresh-job", function () {
        calls += 1;
        return Promise.reject(failure);
    }, function () { return "RuntimeError: Checkpoint settings/input do not match this run:"; }, function () {}),
    function (error) { return error === failure; });
    assert.equal(calls, 1);

    await assert.rejects(runWithCompatibleResume("old-job", "fresh-job", function () {
        calls += 1;
        return Promise.reject(failure);
    }, function () { throw new Error("Log unavailable"); }, function () {}),
    function (error) { return error === failure; });
    assert.equal(calls, 2);
});
