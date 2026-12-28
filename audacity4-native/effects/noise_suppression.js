const Project = require("Audacity.Project");
const Native = require("MuseApi.Native");

const CHUNK = 65536;

function invoke(lib, name, args) { return lib.dispatch(name, args); }

function pathJoin(root, name) {
    return root.replace(/[\\/]$/, "") + (root.indexOf("\\") >= 0 ? "\\" : "/") + name;
}

exports.createEffect = function () {
    let lib = null;
    let running = false;
    let progress = 0.08;
    return {
        parameters: function () {
            let models = ["deepfilternet3"];
            let devices = ["CPU", "GPU"];
            let gpuName = "Intel GPU";
            try {
                const native = Native.open("openvino_bridge_native");
                const root = invoke(native, "bundle_root", []);
                const config = JSON.parse(invoke(native, "read_text", [pathJoin(root, "bridge_config.json")]));
                const installed = config.noise_suppression || {};
                if (installed.gpu_backend === "mps") gpuName = "Apple GPU";
                if (Array.isArray(installed.available_models) && installed.available_models.length)
                    models = installed.available_models;
                if (Array.isArray(installed.available_devices) && installed.available_devices.length)
                    devices = installed.available_devices.filter(function (device) {
                        return device === "CPU" || device === "GPU";
                    });
            } catch (_) { /* The process reports a missing installation. */ }
            const names = { deepfilternet3: "DeepFilterNet3", deepfilternet2: "DeepFilterNet2",
                            denseunet: "DenseUNet (legacy)" };
            const modelChoices = models.filter(function (model) { return !!names[model]; })
                .map(function (model) { return { token: model, name: names[model] }; });
            return [
                { id: "device", name: gpuName === "Apple GPU" ? "Inference device" : "OpenVINO device",
                  type: "enum", defaultValue: "CPU",
                  choices: devices.map(function (device) {
                      return { token: device, name: device === "GPU" ? gpuName : "CPU" };
                  }),
                  description: "Choose an installed inference device." },
                { id: "noiseModel", name: "Noise suppression model", type: "enum",
                  defaultValue: modelChoices[0] ? modelChoices[0].token : "deepfilternet3",
                  choices: modelChoices, description: "Choose an installed model." },
                { id: "preventSystemSleep", name: "Prevent system sleep", type: "bool",
                  defaultValue: true, description: "Keep the computer awake while this job runs." }
            ];
        },
        validate: function () { return ""; },
        process: function (settings, session, task) {
            lib = Native.open("openvino_bridge_native");
            if (!lib) throw new Error("OpenVINO Bridge native library is missing.");
            const root = invoke(lib, "bundle_root", []);
            const configPath = pathJoin(root, "bridge_config.json");
            const config = JSON.parse(invoke(lib, "read_text", [configPath]));
            const ns = config.noise_suppression || {};
            const sr = config.super_resolution || {};
            const python = ns.openvino_python || sr.openvino_python;
            if (!python) throw new Error("Configure an OpenVINO Python environment for noise suppression.");
            const edit = Project.beginEdit("OpenVINO Noise Suppression", session);
            const selected = edit.selection.audioTracks;
            if (!selected || selected.length !== 1) {
                throw new Error("Select exactly one mono or stereo audio track.");
            }
            const track = selected[0];
            const channels = Number(track.channelCount);
            if (channels !== 1 && channels !== 2) throw new Error("Only mono and stereo tracks are supported.");
            const start = Number(edit.selection.start);
            const end = Number(edit.selection.end);
            const rate = Number(track.sampleRate);
            const frames = Math.round((end - start) * rate);
            if (!isFinite(start) || !isFinite(end) || frames <= 0) {
                throw new Error("Select a nonzero audio range before running noise suppression.");
            }
            const jobRoot = ns.job_root || sr.job_root;
            const jobDir = invoke(lib, "job_dir", jobRoot ? [jobRoot] : []);
            const inputPath = pathJoin(jobDir, "input.wav");
            const outputPath = pathJoin(jobDir, "output.wav");
            const logPath = pathJoin(jobDir, "process-" + Date.now() + ".log");
            const reader = track.openReader({ channelCount: channels, sampleRate: rate,
                                              start: start, end: end });
            const input = invoke(lib, "writer_open", [inputPath, channels, rate]);
            let written = 0;
            try {
                while (written < frames) {
                    const chunk = reader.read(Math.min(CHUNK, frames - written));
                    if (!chunk) break;
                    invoke(lib, "writer_write", channels === 2
                        ? [input, chunk.channels[0], chunk.channels[1]]
                        : [input, chunk.channels[0]]);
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
            const hours = Number(ns.max_job_duration_hours || 12);
            if (!isFinite(hours) || hours <= 0 || hours > 168) {
                throw new Error("Invalid noise suppression maximum job duration.");
            }
            const device = settings.device || "CPU";
            if (device !== "CPU" && device !== "GPU") {
                throw new Error("Choose CPU or GPU for noise suppression.");
            }
            if (Array.isArray(ns.available_devices) && ns.available_devices.indexOf(device) < 0) {
                throw new Error("Selected inference device is not installed.");
            }
            const noiseModel = settings.noiseModel || "deepfilternet3";
            const available = Array.isArray(ns.available_models) && ns.available_models.length
                ? ns.available_models : ["deepfilternet3"];
            if (available.indexOf(noiseModel) < 0) throw new Error("Selected noise model is not installed.");
            const args = [python, pathJoin(root, "ov_bridge.py"), configPath,
                          inputPath, outputPath, logPath, 1, invoke(lib, "safe_threads", []),
                          7200, 0, "auto", "noise", "off", 0, 1,
                          settings.preventSystemSleep !== false ? 1 : 0, hours, device, noiseModel];
            running = true;
            return lib.dispatchWorker("run", args).then(function () {
                running = false;
                const result = invoke(lib, "reader_open", [outputPath]);
                try {
                    const info = JSON.parse(invoke(lib, "reader_info", [result]));
                    if (info.channels !== channels || info.rate !== rate || info.frames !== frames) {
                        throw new Error("Unexpected noise suppression output format: " + JSON.stringify(info));
                    }
                    const writer = edit.createAudioWriter({ channelCount: channels, sampleRate: rate });
                    let done = 0;
                    while (done < frames) {
                        const want = Math.min(CHUNK, frames - done);
                        const out = writer.createChunk(want);
                        const buffers = out.channels;
                        const got = invoke(lib, "reader_read", channels === 2
                            ? [result, buffers[0], buffers[1]] : [result, buffers[0]]);
                        if (got !== want || !writer.write(out)) {
                            throw new Error("Could not import the processed audio.");
                        }
                        done += got;
                        if (!task.report(0.92 + 0.08 * done / frames, "Adding processed track...")) {
                            throw new Error("Cancelled");
                        }
                    }
                    if (!writer.addTrack(track.name + " - Noise Suppressed", start)) {
                        throw new Error("Could not add the processed track.");
                    }
                    edit.commit();
                    return true;
                } finally {
                    invoke(lib, "reader_close", [result]);
                }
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
            if (!task.report(progress, "Applying DeepFilterNet3 noise suppression...")) {
                invoke(lib, "cancel", []);
                running = false;
            }
        }
    };
};
