const Project = require("Audacity.Project");
const Native = require("MuseApi.Native");

const CHUNK = 65536;
const WHISPER_NAMES = {
    "ggml-base.bin": "Base", "ggml-small.bin": "Small",
    "ggml-small.en-tdrz.bin": "Small English (tinydiarize)",
    "ggml-medium.bin": "Medium", "ggml-large-v1.bin": "Large v1",
    "ggml-large-v2.bin": "Large v2", "ggml-large-v3.bin": "Large v3"
};
function modelChoices(config) {
    const names = Array.isArray(config.available_models) ? config.available_models :
        [config.model_name || "ggml-base.bin"];
    const choices = names.filter(function (name) { return Object.prototype.hasOwnProperty.call(WHISPER_NAMES, name); })
        .map(function (name) { return { token: name, name: WHISPER_NAMES[name] }; });
    return choices.length ? choices : [{ token: "ggml-base.bin", name: "Base" }];
}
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
            let speakerAvailable = true;
            let installedModels = modelChoices({});
            try {
                const native = Native.open("openvino_bridge_native");
                const installed = configuration(native).value.transcription;
                speakerAvailable = installed.speaker_turns_available !== false;
                installedModels = modelChoices(installed);
                if (installed.openvino_gpu) {
                    choices.push({ token: "GPU", name: "Intel GPU" });
                }
            } catch (_) { /* Installation errors are reported when running. */ }
            const parameters = [
                { id: "whisperModel", name: "Whisper model", type: "enum",
                  defaultValue: installedModels[0].token, choices: installedModels },
                { id: "device", name: "Inference device", type: "enum",
                  defaultValue: "CPU", choices: choices },
                { id: "speakerLabels", name: "Speaker labels (experimental turns)", type: "bool",
                  defaultValue: false,
                  description: "Number detected turns as Speaker 1, Speaker 2, and so on. Returning voices may get a new number." },
                { id: "matchReturningSpeakers", name: "Match returning speakers", type: "bool",
                  defaultValue: false,
                  description: "Compare voices across turns. Uncertain or short turns are labeled Speaker ?." },
                { id: "speakerPrefix", name: "Speaker name prefix", type: "string",
                  defaultValue: "Speaker", description: "Used with either speaker option." },
                { id: "preventSystemSleep", name: "Prevent system sleep", type: "bool",
                  defaultValue: true, description: "Keep the computer awake while this job runs." }
            ];
            if (!speakerAvailable) parameters.splice(2, 3);
            return parameters;
        },
        validate: function (settings) {
            if ((settings.speakerLabels === true || settings.matchReturningSpeakers === true) &&
                settings.whisperModel !== "ggml-small.en-tdrz.bin") {
                return "Speaker labels require the Small English (tinydiarize) model.";
            }
            const prefix = String(settings.speakerPrefix || "Speaker").trim();
            if (prefix.length > 48 || /[\x00-\x1f]/.test(prefix)) {
                return "Speaker name prefix must be at most 48 printable characters.";
            }
            return "";
        },
        process: function (settings, session, task) {
            lib = Native.open("openvino_bridge_native");
            if (!lib) throw new Error("OpenVINO Bridge native library is missing.");
            const installed = configuration(lib);
            const root = installed.root;
            const ts = installed.value.transcription || {};
            const device = settings.device || "CPU";
            const selectedModel = settings.whisperModel || ts.model_name || "ggml-base.bin";
            if (!ts.python || !ts.model_root) throw new Error("Whisper runtime or model is not configured.");
            if (!modelChoices(ts).some(function (choice) { return choice.token === selectedModel; })) {
                throw new Error("Choose an installed Whisper model.");
            }
            if ((settings.speakerLabels === true || settings.matchReturningSpeakers === true) &&
                selectedModel !== "ggml-small.en-tdrz.bin") {
                throw new Error("Speaker labels require Small English (tinydiarize).");
            }
            if (ts.speaker_turns_available === false &&
                (settings.speakerLabels === true || settings.matchReturningSpeakers === true)) {
                throw new Error("Install the Whisper speaker-turn model to enable speaker labels.");
            }
            if (settings.matchReturningSpeakers === true && !ts.speaker_embedding_model) {
                throw new Error("The speaker matching model is not installed.");
            }
            if (device !== "CPU" && (device !== "GPU" || !ts.openvino_gpu)) {
                throw new Error("Choose an installed transcription device.");
            }
            const edit = Project.beginEdit("OpenVINO Whisper Transcription", session);
            const selected = edit.selection.audioTracks;
            if (!selected || selected.length !== 1) throw new Error("Select exactly one audio track.");
            const track = selected[0];
            const channels = Number(track.channelCount);
            const rate = Number(track.sampleRate);
            if ((channels !== 1 && channels !== 2) || rate < 8000) {
                throw new Error("Transcription requires a mono or stereo track at 8 kHz or above.");
            }
            const start = Number(edit.selection.start);
            const end = Number(edit.selection.end);
            const frames = Math.round((end - start) * rate);
            if (!isFinite(start) || !isFinite(end) || frames <= 0) {
                throw new Error("Select a nonzero audio range for transcription.");
            }
            const jobDir = invoke(lib, "job_dir", ts.job_root ? [ts.job_root] : []);
            const inputPath = pathJoin(jobDir, "input.wav");
            const outputPath = pathJoin(jobDir, "transcript.json");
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
                    if (!task.report(0.08 * written / frames, "Preparing audio...")) {
                        throw new Error("Cancelled");
                    }
                }
            } finally { invoke(lib, "writer_close", [input]); }
            if (written !== frames) throw new Error("Could not read the full selection.");
            const hours = Number(ts.max_job_duration_hours || 12);
            if (!isFinite(hours) || hours <= 0 || hours > 168) {
                throw new Error("Invalid transcription maximum job duration.");
            }
            const args = [ts.python, pathJoin(root, "ov_bridge.py"), installed.path,
                          inputPath, outputPath, logPath, 1, invoke(lib, "safe_threads", []),
                          7200, 0, "auto", "whisper", "off", 0, 1,
                          settings.preventSystemSleep !== false ? 1 : 0, hours, device,
                          String(settings.speakerPrefix || "Speaker"),
                          settings.speakerLabels === true ? 1 : 0,
                          settings.matchReturningSpeakers === true ? 1 : 0, selectedModel];
            running = true;
            return lib.dispatchWorker("run", args).then(function () {
                running = false;
                const result = JSON.parse(invoke(lib, "read_text", [outputPath]));
                if (result.schema !== 1 || !Array.isArray(result.segments)) {
                    throw new Error("Invalid Whisper transcript format.");
                }
                const labels = edit.createLabelTrack(track.name + " - Transcript");
                for (let i = 0; i < result.segments.length; ++i) {
                    const segment = result.segments[i];
                    const from = start + Number(segment.start);
                    const to = start + Number(segment.end);
                    if (!isFinite(from) || !isFinite(to) || from < start || to < from ||
                        to > end + 0.1 || typeof segment.text !== "string" ||
                        !labels.addLabel(from, to, segment.text)) {
                        throw new Error("Invalid Whisper label at segment " + i);
                    }
                }
                edit.commit();
                task.report(1, "Transcription complete.");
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
            if (match) progress = Math.max(progress, Math.min(0.95, Number(match[1])));
            if (!task.report(progress, "Transcribing audio...")) {
                invoke(lib, "cancel", []);
                running = false;
            }
        }
    };
};
