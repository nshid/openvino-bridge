const Project = require("Audacity.Project");
const Native = require("MuseApi.Native");

const CHUNK = 65536;
const STEMS = ["drums", "bass", "other", "vocals"];

function invoke(lib, name, args) { return lib.dispatch(name, args); }

function pathJoin(root, name) {
    return root.replace(/[\\/]$/, "") + (root.indexOf("\\") >= 0 ? "\\" : "/") + name;
}

function configuration(lib) {
    const root = invoke(lib, "bundle_root", []);
    const path = pathJoin(root, "bridge_config.json");
    return { root: root, path: path, value: JSON.parse(invoke(lib, "read_text", [path])) };
}

exports.createEffect = function () {
    let lib = null;
    let running = false;
    let progress = 0.08;
    return {
        parameters: function () {
            const choices = [{ token: "CPU", name: "CPU" }];
            try {
                const native = Native.open("openvino_bridge_native");
                const ms = configuration(native).value.music_separation || {};
                if (ms.onnx_model_dml && ms.onnx_python_dml) {
                    choices.push({ token: "DML", name: "AMD GPU" });
                }
                if (ms.openvino_model_root && ms.openvino_python && ms.openvino_gpu_available !== false) {
                    choices.push({ token: "GPU", name: "Intel GPU" });
                }
            } catch (_) { /* Process reports installation errors with detail. */ }
            return [
                { id: "device", name: "Inference device", type: "enum",
                  defaultValue: "CPU", choices: choices,
                  description: "Choose an installed inference route." },
                { id: "preventSystemSleep", name: "Prevent system sleep", type: "bool",
                  defaultValue: true, description: "Keep the computer awake while this job runs." }
            ];
        },
        validate: function () { return ""; },
        process: function (settings, session, task) {
            lib = Native.open("openvino_bridge_native");
            if (!lib) throw new Error("OpenVINO Bridge native library is missing.");
            const installed = configuration(lib);
            const root = installed.root;
            const config = installed.value;
            const ms = config.music_separation || {};
            const python = ms.torch_python;
            const device = settings.device || "CPU";
            if (!python) throw new Error("Music separation PyTorch environment is not configured.");
            if (device !== "CPU" && device !== "DML" && device !== "GPU") {
                throw new Error("Choose CPU, AMD GPU, or Intel GPU.");
            }
            if (device === "DML" && (!ms.onnx_model_dml || !ms.onnx_python_dml)) {
                throw new Error("The Windows DirectML model and runtime are not installed.");
            }
            if (device === "GPU" && (ms.openvino_gpu_available === false ||
                !ms.openvino_model_root || !ms.openvino_python)) {
                throw new Error("The Intel GPU model and OpenVINO runtime are not configured.");
            }
            const edit = Project.beginEdit("OpenVINO Music Separation", session);
            const selected = edit.selection.audioTracks;
            if (!selected || selected.length !== 1) {
                throw new Error("Select exactly one audio track.");
            }
            const track = selected[0];
            const rate = Number(track.sampleRate);
            const channels = Number(track.channelCount);
            if ((channels !== 1 && channels !== 2) || rate !== 44100) {
                throw new Error("Music separation requires a 44.1 kHz mono or stereo track. Resample the track first.");
            }
            const start = Number(edit.selection.start);
            const end = Number(edit.selection.end);
            const frames = Math.round((end - start) * rate);
            if (!isFinite(start) || !isFinite(end) || frames <= 0) {
                throw new Error("Select a nonzero audio range before running music separation.");
            }
            const jobRoot = ms.job_root || (config.super_resolution || {}).job_root;
            const jobDir = invoke(lib, "job_dir", jobRoot ? [jobRoot] : []);
            const inputPath = pathJoin(jobDir, "input.wav");
            const outputPath = pathJoin(jobDir, "drums.wav");
            const logPath = pathJoin(jobDir, "process-" + Date.now() + ".log");
            const reader = track.openReader({ channelCount: channels, sampleRate: rate,
                                              start: start, end: end });
            const input = invoke(lib, "writer_open", [inputPath, 2, rate]);
            let written = 0;
            try {
                while (written < frames) {
                    const chunk = reader.read(Math.min(CHUNK, frames - written));
                    if (!chunk) break;
                    const left = chunk.channels[0];
                    const right = channels === 2 ? chunk.channels[1] : left;
                    invoke(lib, "writer_write", [input, left, right]);
                    written += chunk.sampleCount;
                    chunk.release();
                    if (!task.report(0.08 * written / frames, "Preparing input...")) {
                        throw new Error("Cancelled");
                    }
                }
            } finally {
                invoke(lib, "writer_close", [input]);
            }
            if (written !== frames) throw new Error("Could not read the full selection.");
            const hours = Number(ms.max_job_duration_hours || 12);
            if (!isFinite(hours) || hours <= 0 || hours > 168) {
                throw new Error("Invalid music separation maximum job duration.");
            }
            const args = [python, pathJoin(root, "ov_bridge.py"), installed.path,
                          inputPath, outputPath, logPath, 1, invoke(lib, "safe_threads", []),
                          7200, 0, "auto", "music", "off", 0, 1,
                          settings.preventSystemSleep !== false ? 1 : 0, hours, device];
            running = true;
            return lib.dispatchWorker("run", args).then(function () {
                running = false;
                for (let index = 0; index < STEMS.length; ++index) {
                    const stem = STEMS[index];
                    const result = invoke(lib, "reader_open", [pathJoin(jobDir, stem + ".wav")]);
                    try {
                        const info = JSON.parse(invoke(lib, "reader_info", [result]));
                        if (info.channels !== 2 || info.rate !== rate || info.frames !== frames) {
                            throw new Error("Unexpected " + stem + " stem format: " + JSON.stringify(info));
                        }
                        const writer = edit.createAudioWriter({ channelCount: 2, sampleRate: rate });
                        let done = 0;
                        while (done < frames) {
                            const want = Math.min(CHUNK, frames - done);
                            const out = writer.createChunk(want);
                            const got = invoke(lib, "reader_read", [result, out.channels[0], out.channels[1]]);
                            if (got !== want || !writer.write(out)) {
                                throw new Error("Could not import the " + stem + " stem.");
                            }
                            done += got;
                            if (!task.report(0.92 + 0.08 * (index + done / frames) / STEMS.length,
                                             "Adding " + stem + " track...")) {
                                throw new Error("Cancelled");
                            }
                        }
                        const label = stem.charAt(0).toUpperCase() + stem.slice(1);
                        if (!writer.addTrack(track.name + " - " + label, start)) {
                            throw new Error("Could not add the " + stem + " track.");
                        }
                    } finally {
                        invoke(lib, "reader_close", [result]);
                    }
                }
                edit.commit();
                return true;
            }, function (reason) {
                running = false;
                throw reason;
            });
        },
        poll: function (task) {
            if (!running || !lib) return;
            const line = invoke(lib, "progress", []);
            const match = /bridge_progress=([0-9.]+)/.exec(line);
            if (match) progress = Math.max(progress, Math.min(0.91, Number(match[1])));
            if (!task.report(progress, "Separating drums, bass, other, and vocals...")) {
                invoke(lib, "cancel", []);
                running = false;
            }
        }
    };
};
