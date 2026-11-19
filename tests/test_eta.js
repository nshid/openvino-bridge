const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");

const source = fs.readFileSync(path.join(__dirname, "..", "audacity4-native", "effects", "super_resolution.js"), "utf8");
const projectApi = {};
const context = {
    exports: {},
    require: function (name) { return name === "Audacity.Project" ? projectApi : {}; }
};
vm.runInNewContext(source + "\nexports.testEta = createEta; exports.testRemainingText = remainingText; " +
                   "exports.testChunkTimeout = chunkTimeoutSeconds; exports.testResolveSteps = resolveSteps; " +
                   "exports.testSelectedRange = selectedRange; exports.testEstimatedChunkCount = estimatedChunkCount; " +
                   "exports.testBaselineChunkSeconds = baselineChunkSeconds; " +
                   "exports.testSelectionSummary = selectionSummary; " +
                   "exports.testHistoryEstimate = historyEstimate; " +
                   "exports.testColdJobEstimate = coldJobEstimate;", context);
const createEta = context.exports.testEta;
const remainingText = context.exports.testRemainingText;
const chunkTimeoutSeconds = context.exports.testChunkTimeout;
const resolveSteps = context.exports.testResolveSteps;
const selectedRange = context.exports.testSelectedRange;
const estimatedChunkCount = context.exports.testEstimatedChunkCount;
const baselineChunkSeconds = context.exports.testBaselineChunkSeconds;
const selectionSummary = context.exports.testSelectionSummary;
const historyEstimate = context.exports.testHistoryEstimate;
const coldJobEstimate = context.exports.testColdJobEstimate;

test("FP32 pass count and recent successful timing inform the initial ETA", function () {
    assert.equal(estimatedChunkCount(10.28, 2, 5.12), 6);
    const query = { precision: "fp32", steps: 50, channels: 2, cpu_threads: 1,
                    grouped_windows: 4, window_seconds: 5.12, windows: 6 };
    const history = { schema: 1, jobs: [
        { ...query, elapsed_seconds: 659 },
        { ...query, elapsed_seconds: 9000, degraded: true },
        { ...query, precision: "fp16", elapsed_seconds: 100 },
        { ...query, steps: 2, elapsed_seconds: 90 }
    ] };
    assert.ok(Math.abs(historyEstimate(history, query) - 659) < 0.001);
    assert.ok(historyEstimate(history, { ...query, steps: 100 }) > 659);
    let time = 0;
    const eta = createEta(50, 6, () => time, historyEstimate(history, query));
    assert.equal(eta.text(), "Estimate: ~11 min remaining");
    time = 60000;
    assert.equal(eta.text(), "Estimate: ~10 min remaining");
    eta.update(3, 6, 0, 0);
    assert.equal(eta.text(), "Estimate: ~10 min remaining");
});

test("new twelve-window grouping borrows comparable four-window history", function () {
    const prior = { precision: "fp32", steps: 50, channels: 2, cpu_threads: 1,
                    grouped_windows: 4, window_seconds: 5.12, windows: 6,
                    elapsed_seconds: 1500 };
    const query = { ...prior, grouped_windows: 12, windows: 12, cpu_threads: 4 };
    const history = { schema: 1, jobs: [
        prior,
        { ...prior, elapsed_seconds: 80, degraded: true },
        { ...prior, precision: "fp16", elapsed_seconds: 50 }
    ] };
    const estimated = historyEstimate(history, query);
    assert.ok(estimated > 2000 && estimated < 2900, estimated);
    // Once a same-pipeline run completes, use it rather than the older group.
    history.jobs.push({ ...query, elapsed_seconds: 1750 });
    assert.equal(historyEstimate(history, query), 1750);
    history.jobs.push({ ...query, windows: 6, elapsed_seconds: 3000 });
    assert.equal(historyEstimate(history, query), 1750);
});

test("cold FP32 grouped estimate uses GPU stage and measured tail costs", function () {
    const query = { precision: "fp32", steps: 50, channels: 2,
                    grouped_windows: 12, window_seconds: 5.12, windows: 12 };
    const seconds = coldJobEstimate(query);
    assert.ok(seconds > 1200 && seconds < 2400, seconds);
    assert.ok(seconds < 12 * baselineChunkSeconds(50) / 10);
    assert.ok(coldJobEstimate({ ...query, windows: 24 }) > seconds);
    assert.ok(coldJobEstimate({ ...query, steps: 100 }) > seconds);
    assert.ok(coldJobEstimate({ ...query, grouped_windows: 4 }) > seconds);
    const eta = createEta(50, 12, () => 0, null, seconds);
    assert.match(eta.text(), /^Provisional estimate: ~\d+ min remaining$/);
    eta.update(1, 12, 1, 120);
    assert.equal(eta.text(), "Updated estimate: ~22 min remaining");
});

test("preset labels stay compact and show the configured step count", function () {
    const preset = context.exports.createEffect().parameters().find(item => item.id === "preset");
    assert.match(preset.description, /Diffusion steps/);
    const choices = preset.choices;
    for (const choice of choices) {
        if (choice.token === "custom") continue;
        assert.ok(choice.name.length <= 18, choice.name);
        const shownSteps = /\((\d+)\)$/.exec(choice.name);
        assert.ok(shownSteps, choice.name);
        assert.equal(Number(shownSteps[1]), resolveSteps({ preset: choice.token, customSteps: 37 }));
    }
});

test("named presets select their own step counts", function () {
    const effect = context.exports.createEffect();
    for (const [preset, steps] of Object.entries({
        compatibility: 2, preview: 20, listening: 50, extended: 75, maximum: 100
    })) {
        assert.equal(resolveSteps({ preset: preset, customSteps: 37 }), steps);
        assert.equal(resolveSteps({ preset: preset, customSteps: NaN }), steps);
        assert.equal(effect.validate({ preset: preset, customSteps: 101,
                                       matchSourceRmsV2: true, seed: 42, guidance: 3.5 }), "");
    }
});

test("custom steps remain adjustable and invalid presets are rejected", function () {
    assert.equal(resolveSteps({ preset: "custom", customSteps: 37 }), 37);
    assert.throws(() => resolveSteps({ preset: "custom", customSteps: 0 }), /between 1 and 100/);
    assert.throws(() => resolveSteps({ preset: "custom", customSteps: 50.5 }), /between 1 and 100/);
    assert.throws(() => resolveSteps({ preset: "unknown", customSteps: 50 }), /Unknown AudioSR preset/);
    const effect = context.exports.createEffect();
    const numeric = effect.parameters().find(item => item.id === "customSteps");
    assert.equal(numeric.id, "customSteps");
    assert.equal(numeric.name, "Custom steps");
    assert.match(numeric.description, /Custom preset only/);
    assert.equal(numeric.type, "double");
    assert.equal(numeric.step, 1);
    assert.equal(numeric.min, undefined);
    assert.equal(numeric.max, undefined);
    assert.equal(effect.validate({ preset: "custom", customSteps: 37,
                                   matchSourceRmsV2: true, seed: 42, guidance: 3.5 }), "");
    assert.match(effect.validate({ preset: "custom", customSteps: 101,
                                   matchSourceRmsV2: true, seed: 42, guidance: 3.5 }), /between 1 and 100/);
});

test("requires a real time selection instead of silently using the whole track", function () {
    assert.throws(() => selectedRange({ start: 21.38, end: 21.38 }), /Select a nonzero time range/);
    assert.throws(() => selectedRange({ start: NaN, end: 10 }), /Select a nonzero time range/);
    const range = selectedRange({ start: 2, end: 12 });
    assert.equal(range.end - range.start, 10);
});

test("selection summary makes an accidental extra stereo window explicit", function () {
    assert.equal(selectionSummary(10, 2), "Selected 10.00 s stereo (2 model passes)");
    assert.equal(selectionSummary(11.3166, 2), "Selected 11.32 s stereo (4 model passes)");
});

test("effect dialog describes Basic and Speech without music controls", function () {
    projectApi.selection = { start: 0, end: 11.3166,
                             audioTracks: [{ channelCount: 2 }] };
    const description = context.exports.createEffect().parameters()[0].description;
    assert.match(description, /Basic: general audio\. Speech: voice/);
    assert.doesNotMatch(description, /Music|HP-codecX/);
    delete projectApi.selection;
});

test("ETA uses completed chunk durations, not partial step progress", function () {
    const eta = createEta();
    eta.update(0, 50, 0, 0);
    assert.equal(eta.text(), "Estimating time remaining...");
    eta.update(0, 50, 0, 0);
    assert.equal(eta.text(), "Estimating time remaining...");
    eta.update(1, 50, 1, 300);
    assert.equal(eta.text(), "Updated estimate: ~4 h 5 min remaining");
    eta.update(2, 50, 2, 660);
    assert.equal(eta.text(), "Updated estimate: ~4 h 24 min remaining");
});

test("initial ETA uses the prior 10-second stereo run, then yields to measured chunks", function () {
    let time = 0;
    const eta = createEta(50, estimatedChunkCount(10.15, 2), () => time);
    assert.equal(eta.text(), "Initial estimate: ~1 h 53 min remaining");
    time = 600000;
    assert.equal(eta.text(), "Initial estimate: ~1 h 43 min remaining");
    eta.update(0, 2, 0, 0);
    assert.equal(eta.text(), "Initial estimate: ~1 h 43 min remaining");
    eta.update(1, 2, 1, 2400);
    assert.equal(eta.text(), "Updated estimate: ~40 min remaining");
});

test("a completed vocoder tile recalibrates ETA before the first full chunk", function () {
    const eta = createEta(50, 40, () => 0);
    assert.equal(eta.text(), "Initial estimate: ~37 h 27 min remaining");
    eta.update(0, 40, 0, 0, 1, 250, 1);
    assert.equal(eta.text(), "Early estimate: ~45 h 41 min remaining");
    // The next chunk clears the prior chunk's tile sample rather than
    // accidentally applying it to a different window.
    eta.update(1, 40, 0, 0, 1, 250, 8);
    assert.equal(eta.text(), "Initial estimate: ~36 h 31 min remaining");
});

test("low-memory waiting raises the provisional ETA instead of counting as processing", function () {
    let time = 0;
    const eta = createEta(50, 2, () => time);
    time = 60000;
    eta.update(0, 2, 0, 0, 0, 0, 0, 60, 1);
    assert.equal(eta.text(), "Waiting for RAM (1 min); ETA at least ~1 h 54 min remaining");
    time = 120000;
    eta.update(0, 2, 0, 0, 0, 0, 0, 120, 1);
    assert.equal(eta.text(), "Waiting for RAM (2 min); ETA at least ~1 h 55 min remaining");
    eta.update(0, 2, 0, 0, 0, 0, 0, 120, 0);
    assert.equal(eta.text(), "Initial estimate: ~1 h 53 min remaining");
    time = 8000000;
    eta.update(0, 2, 0, 0, 0, 0, 0, 8000, 1);
    assert.match(eta.text(), /^Waiting for RAM/);
});

test("chunk count and initial prior adjust for length, channels and steps", function () {
    assert.equal(estimatedChunkCount(10.15, 1), 1);
    assert.equal(estimatedChunkCount(10.15, 2), 2);
    assert.equal(estimatedChunkCount(20.38, 2), 4);
    assert.equal(estimatedChunkCount(20.39, 2), 6);
    assert.equal(baselineChunkSeconds(50), 3370);
    assert.ok(baselineChunkSeconds(2) < baselineChunkSeconds(50));
    assert.ok(baselineChunkSeconds(100) > baselineChunkSeconds(50));
    const eta = createEta(50, 2, () => 0);
    eta.update(0, 4, 0, 0);
    assert.equal(eta.text(), "Initial estimate: ~3 h 45 min remaining");
});

test("unmeasured resumed chunks reduce the initial ETA", function () {
    const eta = createEta(50, 2, () => 0);
    eta.update(1, 2, 0, 0);
    assert.equal(eta.text(), "Initial estimate: ~57 min remaining");
});

test("resumed chunks reduce remaining work without distorting the average", function () {
    const eta = createEta();
    eta.update(1, 4, 1, 300);
    eta.update(2, 4, 1, 300);
    assert.equal(eta.text(), "Updated estimate: ~10 min remaining");
});

test("finishing and duration labels", function () {
    const eta = createEta();
    eta.update(2, 2, 1, 300);
    assert.equal(eta.text(), "Finishing audio...");
    assert.equal(remainingText(59), "<1 min remaining");
    assert.equal(remainingText(3600), "~1 h remaining");
    assert.equal(remainingText(4200), "~1 h 10 min remaining");
});

test("per-chunk budget scales with steps, not track length", function () {
    assert.equal(chunkTimeoutSeconds(1), 10800);
    assert.equal(chunkTimeoutSeconds(50), 10800);
    assert.equal(chunkTimeoutSeconds(100), 21600);
});
