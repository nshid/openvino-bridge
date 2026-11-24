const Project = require("Audacity.Project");
const Native = require("MuseApi.Native");

const CHUNK = 65536;
function invoke(lib, name, args) { return lib.dispatch(name, args); }
function pathJoin(root, name) {
    return root.replace(/[\\/]$/, "") + (root.indexOf("\\") >= 0 ? "\\" : "/") + name;
}
function validateSettings(settings) {
    const prompt = String(settings.prompt || "").trim();
    if (!prompt || prompt.length > 512 || /[\x00-\x1f]/.test(prompt))
        return "Enter a printable music description of at most 512 characters.";
    if (!Number.isInteger(Number(settings.duration)) || Number(settings.duration) < 1 || Number(settings.duration) > 300)
        return "Duration must be 1–300 whole seconds.";
    if (!Number.isInteger(Number(settings.seed)) || Number(settings.seed) < 0 || Number(settings.seed) > 2147483647)
        return "Seed must be a whole number from 0 to 2147483647.";
    if (!isFinite(Number(settings.guidance)) || Number(settings.guidance) <= 1 || Number(settings.guidance) > 10)
        return "Guidance must be greater than 1 and at most 10.";
    if (!Number.isInteger(Number(settings.topK)) || Number(settings.topK) < 1 || Number(settings.topK) > 2048)
        return "Sampling top K must be a whole number from 1 to 2048.";
    return "";
}

exports.createEffect = function () {
    let lib = null;
    let running = false;
    let progress = 0.02;
    return {
        parameters: function () {
            return [
                { id: "prompt", name: "Music description", type: "string",
                  defaultValue: "Warm ambient piano with gentle drums",
                  description: "Describe the music to generate (up to 512 characters)." },
                { id: "duration", name: "Duration (seconds)", type: "double",
                  defaultValue: 5, max: 300, step: 1,
                  description: "1–300 seconds (5 minutes); mono at 32 kHz. Long CPU jobs can take many hours." },
                { id: "seed", name: "Seed", type: "double", defaultValue: 1, step: 1 },
                { id: "guidance", name: "Guidance scale", type: "double",
                  defaultValue: 3, step: 0.1, description: "Greater than 1 and at most 10." },
                { id: "topK", name: "Sampling top K", type: "double",
                  defaultValue: 250, step: 1 },
                { id: "preventSystemSleep", name: "Prevent system sleep", type: "bool",
                  defaultValue: true, description: "Keep the computer awake while this job runs." }
            ];
        },
        validate: validateSettings,
        process: function (settings, session, task) {
            const invalid = validateSettings(settings);
            if (invalid) throw new Error(invalid);
            lib = Native.open("openvino_bridge_native");
            if (!lib) throw new Error("OpenVINO Bridge native library is missing.");
            const root = invoke(lib, "bundle_root", []);
            const configPath = pathJoin(root, "bridge_config.json");
            const config = JSON.parse(invoke(lib, "read_text", [configPath]));
            const mg = config.music_generation || {};
            if (!mg.python || !mg.model_root) throw new Error("MusicGen Python or model is not configured.");
            const edit = Project.beginEdit("OpenVINO Music Generation", session);
            const start = Number(edit.selection.start);
            const jobDir = invoke(lib, "job_dir", mg.job_root ? [mg.job_root] : []);
            const outputPath = pathJoin(jobDir, "generated.wav");
            const logPath = pathJoin(jobDir, "process-" + Date.now() + ".log");
            const hours = Number(mg.max_job_duration_hours || 12);
            if (!isFinite(hours) || hours <= 0 || hours > 168)
                throw new Error("Invalid MusicGen maximum job duration.");
            const args = [mg.python, pathJoin(root, "ov_bridge.py"), configPath,
                          pathJoin(jobDir, "unused.wav"), outputPath, logPath,
                          1, invoke(lib, "safe_threads", []), 7200, 0, "auto", "musicgen",
                          "off", Number(settings.seed), Number(settings.guidance),
                          settings.preventSystemSleep !== false ? 1 : 0, hours, "CPU",
                          String(settings.prompt).trim(), Number(settings.duration) * 50,
                          Number(settings.topK)];
            running = true;
            progress = 0.02;
            return lib.dispatchWorker("run", args).then(function () {
                running = false;
                const reader = invoke(lib, "reader_open", [outputPath]);
                try {
                    const info = JSON.parse(invoke(lib, "reader_info", [reader]));
                    const expected = Number(settings.duration) * 32000;
                    if (info.channels !== 1 || info.rate !== 32000 || info.frames !== expected)
                        throw new Error("Unexpected MusicGen WAV format: " + JSON.stringify(info));
                    const writer = edit.createAudioWriter({ channelCount: 1, sampleRate: 32000 });
                    let done = 0;
                    while (done < expected) {
                        const want = Math.min(CHUNK, expected - done);
                        const chunk = writer.createChunk(want);
                        const got = invoke(lib, "reader_read", [reader, chunk.channels[0]]);
                        if (got !== want || !writer.write(chunk))
                            throw new Error("Could not import generated audio.");
                        done += got;
                        if (!task.report(0.92 + 0.08 * done / expected, "Adding music track..."))
                            throw new Error("Cancelled");
                    }
                    if (!writer.addTrack("MusicGen - " + String(settings.prompt).trim().slice(0, 48),
                                         isFinite(start) && start >= 0 ? start : 0))
                        throw new Error("Could not add the generated music track.");
                    edit.commit();
                    return true;
                } finally { invoke(lib, "reader_close", [reader]); }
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
            if (!task.report(progress, "Generating music...")) {
                invoke(lib, "cancel", []);
                running = false;
            }
        }
    };
};
