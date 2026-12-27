const Project = require("Audacity.Project");
const Native = require("MuseApi.Native");

const CHUNK = 65536;
const WORK_COMPLETE = 0.91;
// Legacy CPU-path calibration. Do not use this as the cold prior for the
// sequential GPU pipeline: its model reuse makes the per-window cost much lower.
const REFERENCE_CHUNK_SECONDS = 3370;
const FIXED_CHUNK_SECONDS = 1200;
// Eight 128-frame tiles per model window. The previous successful run averaged
// roughly 150 seconds per tile including worker startup; update this part of
// the prior as soon as this job completes a tile.
const REFERENCE_TILE_SECONDS = 150;
const TILES_PER_CHUNK = 8;
const PRESET_STEPS = Object.freeze({
    compatibility: 2,
    preview: 20,
    listening: 50,
    extended: 75,
    maximum: 100
});

function resolveSteps(settings) {
    if (Object.prototype.hasOwnProperty.call(PRESET_STEPS, settings.preset)) {
        return PRESET_STEPS[settings.preset];
    }
    if (settings.preset !== "custom") throw new Error("Unknown AudioSR preset.");
    const steps = Number(settings.customSteps);
    if (!Number.isInteger(steps) || steps < 1 || steps > 100) {
        throw new Error("Custom diffusion steps must be between 1 and 100.");
    }
    return steps;
}

function validateSettings(settings) {
    resolveSteps(settings);
    rmsOption(settings);
    if (!Number.isInteger(Number(settings.seed)) || Number(settings.seed) < 0
        || Number(settings.seed) > 2147483647) {
        throw new Error("Seed must be a whole number from 0 to 2147483647.");
    }
    if (!isFinite(Number(settings.guidance)) || Number(settings.guidance) < 1
        || Number(settings.guidance) > 10) {
        throw new Error("Guidance scale must be between 1 and 10.");
    }
}

function rmsOption(settings) {
    if (typeof settings.matchSourceRmsV2 !== "boolean") {
        throw new Error("Choose whether to match output RMS to the source.");
    }
    return settings.matchSourceRmsV2 ? "on" : "off";
}

function selectedRange(selection) {
    const start = Number(selection.start);
    const end = Number(selection.end);
    if (!isFinite(start) || !isFinite(end) || end <= start) {
        throw new Error("Select a nonzero time range before running AudioSR. " +
                        "To process the whole track, select its full duration first.");
    }
    return { start: start, end: end };
}

function chunkTimeoutSeconds(steps) {
    // Bound one model window, never the selected track or the whole job.
    // Allow extra time for higher diffusion-step counts on slower CPUs.
    // Eight vocoder tiles may now each have a 15-minute safety budget; leave
    // room for model preparation and diffusion in the same chunk.
    return Math.max(10800, 216 * steps);
}

function remainingText(seconds) {
    if (seconds < 60) return "<1 min remaining";
    const minutes = Math.ceil(seconds / 60);
    if (minutes < 60) return "~" + minutes + " min remaining";
    const hours = Math.floor(minutes / 60);
    const rest = minutes % 60;
    return "~" + hours + " h" + (rest ? " " + rest + " min" : "") + " remaining";
}

function estimatedChunkCount(durationSeconds, channels, windowSeconds) {
    if (!isFinite(durationSeconds) || durationSeconds <= 0 || !Number.isInteger(channels) || channels < 1) {
        throw new Error("Cannot estimate AudioSR chunks without a selected duration and channel count.");
    }
    const span = windowSeconds || 10.24;
    // Match the runner's selected model window with 0.10-second overlap.
    const windows = 1 + Math.max(0, Math.ceil((durationSeconds - span) / (span - 0.10)));
    return windows * channels;
}

function selectionSummary(durationSeconds, channels, windowSeconds) {
    const channelLabel = channels === 1 ? "mono" : "stereo";
    const passes = estimatedChunkCount(durationSeconds, channels, windowSeconds);
    return "Selected " + durationSeconds.toFixed(2) + " s " + channelLabel
        + " (" + passes + " model " + (passes === 1 ? "pass" : "passes") + ")";
}

function dialogSelectionSummary() {
    try {
        const selection = Project.selection;
        if (!selection) return "Select one audio track to see its duration.";
        const start = Number(selection.start);
        const end = Number(selection.end);
        if (!isFinite(start) || !isFinite(end) || end <= start) {
            return "Select a time range to see its duration.";
        }
        const tracks = selection.audioTracks;
        if (!tracks || tracks.length !== 1) {
            return "Selected " + (end - start).toFixed(2) + " s; select one audio track.";
        }
        const channels = Number(tracks[0].channelCount);
        if (channels !== 1 && channels !== 2) {
            return "Selected " + (end - start).toFixed(2) + " s; unsupported channel count.";
        }
        const defaultPrecision = dialogPrecisionChoices()[0].token;
        return selectionSummary(end - start, channels,
                                defaultPrecision === "fp32" ? 5.12 : 10.24) + ".";
    } catch (_error) {
        return "Check Audacity's Selection toolbar for the selected duration.";
    }
}

function baselineChunkSeconds(steps) {
    // Vocoder/model setup has a fixed cost; diffusion work grows with steps.
    // Both parts are approximate until this run produces a complete chunk.
    return FIXED_CHUNK_SECONDS + (REFERENCE_CHUNK_SECONDS - FIXED_CHUNK_SECONDS) * steps / 50;
}

function groupedGpuTailSeconds(windows, groupSize) {
    // The isolated 12-window trial measured 492.2 s as one group and 569.1 s
    // as three four-window groups. Rounded decomposition: ~38 s/window plus
    // ~38 s per model-load group. This is only the VAE/vocoder tail.
    return 38 * windows + 38 * Math.ceil(windows / groupSize);
}

function coldJobEstimate(query) {
    const windows = query.windows;
    if (query.precision === "fp32" && query.grouped_windows > 0) {
        // GPU conditioner/DDIM and input preparation are provisional until a
        // complete job is recorded; the tail term is anchored to the trial.
        return 180 + windows * (45 + query.steps) +
            groupedGpuTailSeconds(windows, query.grouped_windows);
    }
    if (query.precision === "fp32" || query.precision === "fp16") {
        return 180 + windows * (145 + query.steps);
    }
    return windows * baselineChunkSeconds(query.steps);
}

function historyEstimate(history, query) {
    if (!history || history.schema !== 1 || !Array.isArray(history.jobs)) return null;
    const compatible = history.jobs.filter(function (job) {
        return job.degraded !== true && job.precision === query.precision
            && job.channels === query.channels
            && Math.abs(Number(job.window_seconds) - query.window_seconds) < 0.001
            && isFinite(job.elapsed_seconds) && job.elapsed_seconds > 0
            && Number.isInteger(job.windows) && job.windows > 0
            && Number.isInteger(job.steps) && job.steps >= 1 && job.steps <= 100;
    });
    if (!compatible.length) return null;
    // Prefer the same pipeline, then the same step count. A newly selected
    // group size can still borrow completed four-window jobs.
    const sameGroup = compatible.filter(function (job) {
        return job.grouped_windows === query.grouped_windows;
    });
    const sameFamily = compatible.filter(function (job) {
        return (job.grouped_windows > 0) === (query.grouped_windows > 0);
    });
    const groupPool = sameGroup.length ? sameGroup : sameFamily.length ? sameFamily : compatible;
    const sameSteps = groupPool.filter(function (job) { return job.steps === query.steps; });
    const pool = sameSteps.length ? sameSteps : groupPool;
    const sameWindows = pool.filter(function (job) { return job.windows === query.windows; });
    const ranked = sameWindows.length ? sameWindows : pool;
    ranked.sort(function (a, b) {
        return Math.abs(Math.log(a.windows / query.windows))
             - Math.abs(Math.log(b.windows / query.windows));
    });
    const nearestJobs = sameWindows.length ? ranked.slice(-3) : ranked.slice(0, 3);
    const nearest = nearestJobs.map(function (job) {
        const setup = Math.min(180, job.elapsed_seconds * 0.25);
        let projected = setup + (job.elapsed_seconds - setup) * query.windows / job.windows;
        // Only part of a render changes with diffusion steps. The CPU thread
        // count is not an exact-match key: the Python bridge caps it again to
        // physical cores after Audacity's RAM-based budget is chosen.
        projected *= 0.7 + 0.3 * query.steps / job.steps;
        if (query.grouped_windows > 0 && job.grouped_windows > 0) {
            const tailRatio = groupedGpuTailSeconds(query.windows, query.grouped_windows) /
                groupedGpuTailSeconds(query.windows, job.grouped_windows);
            projected *= 1 + 0.4 * (tailRatio - 1);
        }
        return projected;
    }).sort(function (a, b) { return a - b; });
    return nearest[Math.floor(nearest.length / 2)];
}

function createEta(steps, estimatedTotal, now, historySeconds, coldSeconds) {
    let completed = 0;
    let total = estimatedTotal || 0;
    let measured = 0;
    let measuredSeconds = 0;
    let tileSamples = 0;
    let tileSeconds = 0;
    let tilesDone = 0;
    let memoryWaitSeconds = 0;
    let memoryWaiting = false;
    let reportedTotal = false;
    const clock = now || Date.now;
    const jobStarted = clock();
    let currentChunkStarted = clock();
    return {
        update: function (done, count, timed, seconds, sampledTiles, sampledTileSeconds,
                          completedTiles, waitedSeconds, waiting) {
            if (!Number.isInteger(count) || count < 1 || !Number.isInteger(done)
                || done < completed || done > count || (reportedTotal && total !== count)) return;
            total = count;
            reportedTotal = true;
            const advanced = done > completed;
            if (advanced) {
                currentChunkStarted = clock();
                tileSamples = 0;
                tileSeconds = 0;
                tilesDone = 0;
                memoryWaitSeconds = 0;
                memoryWaiting = false;
            }
            completed = done;
            // Resumed checkpoints count as done, but never as timed samples.
            if (Number.isInteger(timed) && timed >= measured && timed <= done
                && isFinite(seconds) && seconds >= measuredSeconds) {
                measured = timed;
                measuredSeconds = seconds;
            }
            if (!advanced && Number.isInteger(sampledTiles) && sampledTiles >= 0 && sampledTiles <= TILES_PER_CHUNK
                && isFinite(sampledTileSeconds) && sampledTileSeconds >= 0
                && Number.isInteger(completedTiles) && completedTiles >= sampledTiles
                && completedTiles <= TILES_PER_CHUNK) {
                tileSamples = sampledTiles;
                tileSeconds = sampledTileSeconds;
                tilesDone = completedTiles;
            }
            if (!advanced && isFinite(waitedSeconds) && waitedSeconds >= memoryWaitSeconds
                && (waiting === 0 || waiting === 1)) {
                memoryWaitSeconds = waitedSeconds;
                memoryWaiting = waiting === 1;
            }
        },
        text: function () {
            if (total && completed >= total) return "Finishing audio...";
            function label(seconds, prefix) {
                const adjusted = seconds + memoryWaitSeconds + (memoryWaiting ? memoryWaitSeconds : 0);
                return memoryWaiting
                    ? "Waiting for RAM (" + Math.ceil(memoryWaitSeconds / 60)
                      + " min); ETA at least " + remainingText(adjusted)
                    : prefix + remainingText(adjusted);
            }
            // Grouped GPU stages complete many windows before the first chunk
            // is reported. Until a full chunk is timed, whole-job history is
            // more informative than the legacy per-tile CPU calibration.
            if (historySeconds && !measured) {
                const remaining = historySeconds - (clock() - jobStarted) / 1000;
                if (remaining <= 0 && !memoryWaiting) {
                    return "Estimate exceeded; still processing...";
                }
                return label(Math.max(0, remaining), "Estimate: ");
            }
            if (total && tileSamples > 0 && steps) {
                const tileAverage = tileSeconds / tileSamples;
                const tilePrior = baselineChunkSeconds(steps)
                    + TILES_PER_CHUNK * (tileAverage - REFERENCE_TILE_SECONDS);
                const chunkAverage = measured ? measuredSeconds / measured : tilePrior;
                const futureChunkAverage = measured ? 0.75 * chunkAverage + 0.25 * tilePrior : tilePrior;
                const remaining = Math.max(0, total - completed - 1) * futureChunkAverage
                    + (TILES_PER_CHUNK - tilesDone) * tileAverage + 60;
                return label(Math.max(0, remaining), measured ? "Updated estimate: " : "Early estimate: ");
            }
            if (measured && total) {
                return label((total - completed) * measuredSeconds / measured,
                             "Updated estimate: ");
            }
            if (!steps || !total) return "Estimating time remaining...";
            if (isFinite(coldSeconds) && coldSeconds > 0) {
                const estimate = coldSeconds * (total - completed) / total
                    - (clock() - currentChunkStarted) / 1000;
                if (estimate <= 0 && !memoryWaiting) {
                    return "Provisional estimate exceeded; still processing...";
                }
                return label(Math.max(0, estimate), "Provisional estimate: ");
            }
            const estimate = (total - completed) * baselineChunkSeconds(steps)
                             - (clock() - currentChunkStarted) / 1000;
            if (estimate <= 0 && !memoryWaiting) return "Initial estimate exceeded; still processing...";
            return label(Math.max(0, estimate), "Initial estimate: ");
        }
    };
}

function nativeLibrary() {
    const lib = Native.open("openvino_bridge_native");
    if (!lib) throw new Error("OpenVINO Bridge native library is missing. Reinstall the extension.");
    return lib;
}

function invoke(lib, name, args) { return lib.dispatch(name, args); }

function pathJoin(dir, name) {
    const root = String(dir);
    const separator = /^[A-Za-z]:[\\/]/.test(root) || root.includes("\\") ? "\\" : "/";
    return root.replace(/[\\/]+$/, "") + separator + name;
}

function precisionChoices(sr) {
    const choices = [];
    if (sr && sr.backend === "upstream-pytorch" && sr.device === "DML") {
        return [{ token: "fp32", name: "FP32" },
                { token: "fp16", name: "FP16 (experimental)" },
                { token: "auto", name: "Default (FP32)" }];
    }
    if (!sr || !sr.ddpm_directml_experimental) {
        return [{ token: "auto", name: "Default" }];
    }
    if (sr.ddpm_fp32_model_dir || (sr.ddpm_directml_precision === "fp32" && sr.ddpm_directml_model_dir)) {
        choices.push({ token: "fp32", name: "FP32" });
    }
    if (sr.ddpm_fp16_model_dir || (sr.ddpm_directml_precision === "fp16" && sr.ddpm_directml_model_dir)) {
        choices.push({ token: "fp16", name: "FP16" });
    }
    choices.push({ token: "auto", name: "Default" });
    return choices;
}

function modelChoices(sr) {
    const available = sr && Array.isArray(sr.available_models) ? sr.available_models : ["basic", "speech"];
    const choices = [];
    if (available.includes("basic")) choices.push({ token: "basic", name: "Basic" });
    if (!sr || sr.backend !== "upstream-pytorch" ||
        (sr.device !== "DML" && sr.pytorch_speech_checkpoint) ||
        (sr.wsl_windows_bridge && sr.wsl_windows_bridge.enabled === true)) {
        if (available.includes("speech")) choices.push({ token: "speech", name: "Speech" });
    }
    return choices;
}

function dialogPrecisionChoices() {
    try {
        const lib = nativeLibrary();
        const root = invoke(lib, "bundle_root", []);
        const config = JSON.parse(invoke(lib, "read_text", [pathJoin(root, "bridge_config.json")]));
        return precisionChoices(config.super_resolution);
    } catch (_error) {
        return [{ token: "auto", name: "Default" }];
    }
}

function runWithCompatibleResume(previousJob, freshJob, runJob, readLastLog, onFallback) {
    const selectedJob = previousJob || freshJob;
    return runJob(selectedJob, !!previousJob).then(function () {
        return selectedJob;
    }, function (reason) {
        if (!previousJob) throw reason;
        let log;
        try {
            log = readLastLog();
        } catch (_error) {
            throw reason;
        }
        // The Python runner compares the full checkpoint identity, including
        // model window and backend. Do not retry actual inference failures.
        if (!/RuntimeError: Checkpoint settings\/input do not match this run:|ValueError: Existing bounded job differs/.test(log)) {
            throw reason;
        }
        onFallback();
        return runJob(freshJob, false).then(function () { return freshJob; });
    });
}

exports.createEffect = function () {
    let lib = null;
    let fraction = 0.02;
    let boundedDml = false;
    let preventSleep = true;
    let running = false;
    let upstreamRunning = false;
    let eta = null;
    return {
        parameters: function () {
            const precisions = dialogPrecisionChoices();
            let models = modelChoices(null);
            try {
                const root = invoke(nativeLibrary(), "bundle_root", []);
                const config = JSON.parse(invoke(nativeLibrary(), "read_text", [pathJoin(root, "bridge_config.json")]));
                models = modelChoices(config.super_resolution);
            } catch (_error) { /* The process method will report a missing installation. */ }
            return [
                // Audacity persists enum values by parameter id. The previous
                // `model` id may contain the retired `music` token, which the
                // host rejects before our validate() method can migrate it.
                { id: "modelV2", name: "Model", type: "enum", defaultValue: models[0].token, choices: models,
                  description: "Basic: general audio. Speech: voice." },
                { id: "preset", name: "Processing preset", type: "enum", defaultValue: "listening",
                  description: "Diffusion steps: 2 checks operation only; use 50 for listening quality.",
                  choices: [
                      { token: "compatibility", name: "Quick test (2)" },
                      { token: "preview", name: "Preview (20)" },
                      { token: "listening", name: "Listening (50)" },
                      { token: "extended", name: "Extended (75)" },
                      { token: "maximum", name: "Maximum (100)" },
                      { token: "custom", name: "Custom steps" }
                  ] },
                { id: "customSteps", name: "Custom steps", type: "double", defaultValue: 50, step: 1,
                  description: "Custom preset only: 1–100." },
                { id: "precision", name: "Diffusion quality", type: "enum",
                  defaultValue: precisions[0].token, choices: precisions,
                  description: "Basic: FP32 or FP16 where installed." },
                { id: "matchSourceRmsV2", name: "Match source RMS", type: "bool",
                  defaultValue: true, description: "Per channel, before crossfade." },
                { id: "seed", name: "Seed", type: "double", defaultValue: 42, step: 1,
                  description: "Same seed reproduces a run." },
                { id: "guidance", name: "Guidance scale", type: "double", defaultValue: 3.5, step: 0.1,
                  description: "1–10; Intel default is 3.5." },
                { id: "preventSystemSleep", name: "Prevent system sleep", type: "bool",
                  defaultValue: true, description: "Keep the computer awake during this job." }
            ];
        },
        validate: function (settings) {
            try {
                validateSettings(settings);
                return "";
            } catch (error) {
                return String(error.message || error);
            }
        },
        process: function (settings, session, task) {
            lib = nativeLibrary();
            const root = invoke(lib, "bundle_root", []);
            const configPath = pathJoin(root, "bridge_config.json");
            const config = JSON.parse(invoke(lib, "read_text", [configPath]));
            preventSleep = settings.preventSystemSleep !== false;
            upstreamRunning = config.super_resolution.backend === "upstream-pytorch";
            boundedDml = upstreamRunning && config.super_resolution.device === "DML";
            const precisions = precisionChoices(config.super_resolution);
            const model = settings.modelV2 || "basic";
            if (!modelChoices(config.super_resolution).some(function (choice) { return choice.token === model; })) {
                throw new Error("Selected model is not installed. Reopen the effect dialog.");
            }
            const selectedPrecision = settings.precision || precisions[0].token;
            if (!precisions.some(function (choice) { return choice.token === selectedPrecision; })) {
                throw new Error("Selected AudioSR precision is not installed. Reopen the effect dialog.");
            }
            const precision = model === "speech" ? "auto" : selectedPrecision;
            validateSettings(settings);
            const python = config.super_resolution.openvino_python;
            const edit = Project.beginEdit("OpenVINO Super Resolution", session);
            const selected = edit.selection.audioTracks;
            if (!selected || selected.length !== 1) {
                throw new Error("Select exactly one mono or stereo audio track.");
            }
            const track = selected[0];
            const channels = track.channelCount;
            if (channels !== 1 && channels !== 2) throw new Error("Only mono and stereo tracks are supported.");
            const range = selectedRange(edit.selection);
            const start = range.start;
            const end = range.end;
            const rate = track.sampleRate;
            const total = Math.round((end - start) * rate);
            if (total <= 0) throw new Error("Select some audio first.");
            const configuredJobRoot = config.super_resolution.job_root;
            const jobDir = invoke(lib, "job_dir", configuredJobRoot ? [configuredJobRoot] : []);
            const stagedInput = pathJoin(jobDir, "input.wav");
            const reader = track.openReader({ channelCount: channels, sampleRate: rate, start: start, end: end });
            const input = invoke(lib, "writer_open", [stagedInput, channels, rate]);
            let written = 0;
            try {
                while (written < total) {
                    const chunk = reader.read(Math.min(CHUNK, total - written));
                    if (!chunk) break;
                    const buffers = chunk.channels;
                    invoke(lib, "writer_write", channels === 2 ? [input, buffers[0], buffers[1]] : [input, buffers[0]]);
                    written += chunk.sampleCount;
                    chunk.release();
                    if (!task.report(Math.min(0.08, 0.08 * written / total),
                                     "Preparing input...")) {
                        throw new Error("Cancelled");
                    }
                }
            } finally {
                invoke(lib, "writer_close", [input]);
            }
            if (written !== total) throw new Error("Could not read the whole selected region.");
            const steps = resolveSteps(settings);
            const resumeArgs = [stagedInput, steps, Number(config.super_resolution.vocoder_tile_frames || 0)];
            if (precision !== "auto") resumeArgs.push(precision);
            const previous = model === "speech" ? ""
                : invoke(lib, "resume_job", resumeArgs);
            running = true;
            fraction = 0.08;
            const threads = invoke(lib, "safe_threads", []);
            const windowSeconds = boundedDml
                ? Number(config.super_resolution.bounded_dml_window_seconds || 1.28)
                : precision === "fp32" ? 5.12 : 10.24;
            const estimatedTotal = estimatedChunkCount(end - start, channels, windowSeconds);
            const etaQuery = {
                precision: precision === "auto" ? "cpu" : precision,
                steps: steps, channels: channels, cpu_threads: threads,
                grouped_windows: config.super_resolution.grouped_gpu_tail_experimental
                    ? Number(config.super_resolution.grouped_gpu_tail_windows || 2) : 0,
                window_seconds: windowSeconds, windows: estimatedTotal
            };
            let prior = null;
            if (!previous) {
                try {
                    prior = historyEstimate(JSON.parse(invoke(lib, "read_text", [pathJoin(root, "audiosr_eta_history.json")])), etaQuery);
                } catch (_error) { /* First job or unreadable history: use the fallback prior. */ }
            }
            const coldPrior = coldJobEstimate(etaQuery);
            eta = createEta(steps, estimatedTotal, undefined, prior, coldPrior);
            const chunkTimeout = chunkTimeoutSeconds(steps);
            let lastLogPath = "";
            function runJob(selectedJob, resume) {
                const inputPath = pathJoin(selectedJob, "input.wav");
                const outputPath = pathJoin(selectedJob, "output.wav");
                lastLogPath = pathJoin(selectedJob, "process-" + Date.now() + ".log");
                const args = [python, pathJoin(root, "ov_bridge.py"), configPath,
                              inputPath, outputPath, lastLogPath, steps, threads, chunkTimeout,
                              resume ? 1 : 0];
                args.push(precision, model, rmsOption(settings),
                          Number(settings.seed), Number(settings.guidance),
                          preventSleep ? 1 : 0,
                          Number(config.super_resolution.max_job_duration_hours || 12));
                return lib.dispatchWorker("run", args);
            }
            return runWithCompatibleResume(previous, jobDir, runJob,
                function () { return invoke(lib, "read_text", [lastLogPath]); },
                function () {
                    fraction = 0.08;
                    eta = createEta(steps, estimatedTotal, undefined, null, coldPrior);
                    if (!task.report(fraction, "Old checkpoint incompatible; starting a fresh job...")) {
                        throw new Error("Cancelled");
                    }
                }).then(function (selectedJob) {
                running = false;
                const outputPath = pathJoin(selectedJob, "output.wav");
                const result = invoke(lib, "reader_open", [outputPath]);
                try {
                    const info = JSON.parse(invoke(lib, "reader_info", [result]));
                    if (info.channels !== channels || info.rate !== 48000 || info.frames <= 0) {
                        throw new Error("Unexpected AudioSR output format: " + JSON.stringify(info));
                    }
                    const writer = edit.createAudioWriter({ channelCount: channels, sampleRate: info.rate });
                    let done = 0;
                    while (done < info.frames) {
                        const want = Math.min(CHUNK, info.frames - done);
                        const out = writer.createChunk(want);
                        const bufs = out.channels;
                        const got = invoke(lib, "reader_read", channels === 2 ? [result, bufs[0], bufs[1]] : [result, bufs[0]]);
                        if (got !== want) throw new Error("AudioSR output ended unexpectedly.");
                        if (!writer.write(out)) throw new Error("Audacity could not write the output chunk.");
                        done += got;
                        if (!task.report(0.92 + 0.08 * done / info.frames, "Adding enhanced track...")) {
                            throw new Error("Cancelled");
                        }
                    }
                    if (!writer.addTrack(track.name + " - AudioSR", start)) {
                        throw new Error("Audacity could not add the AudioSR track.");
                    }
                    edit.commit();
                    return true;
                } finally {
                    invoke(lib, "reader_close", [result]);
                }
            }, function (reason) {
                running = false;
                const detail = String(reason);
                if (/timed out|failed \(exit 12[456]\)/i.test(detail)) {
                    if (upstreamRunning) {
                        if (boundedDml) {
                            throw new Error("AudioSR stopped during bounded GPU processing. " +
                                            "Saved stage checkpoints can resume with the same selection. " + detail);
                        }
                        throw new Error("AudioSR stopped while loading or processing on the GPU. " +
                                        "This backend has no resumable checkpoints; check the job log and GPU memory before retrying. " + detail);
                    }
                    throw new Error("AudioSR stopped a stalled or overlong chunk; checkpoints were kept. " +
                                    "Run the same selection and steps again to resume. " + detail);
                }
                throw new Error(detail);
            });
        },
        poll: function (task) {
            if (!running || !lib) return;
            const line = invoke(lib, "progress", []);
            const progress = /bridge_progress=([0-9.]+)/.exec(line);
            if (progress) {
                const next = Number(progress[1]);
                if (isFinite(next)) {
                    fraction = Math.max(fraction, Math.min(WORK_COMPLETE, next));
                }
            }
            const chunks = /chunks_done=(\d+) chunks_total=(\d+) measured_chunks=(\d+) measured_seconds=([0-9.]+)/.exec(line);
            const tiles = /tile_samples=(\d+) tile_seconds=([0-9.]+) tiles_done=(\d+)/.exec(line);
            const memory = /memory_wait_seconds=([0-9.]+) memory_waiting=([01])/.exec(line);
            if (chunks) eta.update(Number(chunks[1]), Number(chunks[2]), Number(chunks[3]), Number(chunks[4]),
                                   tiles ? Number(tiles[1]) : undefined,
                                   tiles ? Number(tiles[2]) : undefined,
                                   tiles ? Number(tiles[3]) : undefined,
                                   memory ? Number(memory[1]) : undefined,
                                   memory ? Number(memory[2]) : undefined);
            const sleepStarting = /bridge=job-power.*event=(wsl_launch|startup_wait)/.test(line);
            const status = sleepStarting ? "Starting Windows sleep protection..."
                : boundedDml ? "Processing on GPU..."
                : upstreamRunning && /stage=upstream-model-load-start/.test(line)
                    ? "Loading AudioSR model..." : eta.text();
            const sleepStatus = preventSleep && !sleepStarting
                ? " Preventing sleep while AudioSR is running." : "";
            if (!task.report(fraction, status + sleepStatus)) {
                invoke(lib, "cancel", []);
                running = false;
            }
        }
    };
};
