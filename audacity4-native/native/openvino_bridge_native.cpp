// Audacity 4 extension ABI: https://github.com/audacity/audacity/blob/Audacity-4.0.1/src/extensions/native/nativeextension.h
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>
#include <thread>
#include "nativeextension.h"

namespace fs = std::filesystem;
namespace {
thread_local std::string response;
std::mutex runMutex;
#ifdef _WIN32
HANDLE currentJob = nullptr;
#else
pid_t currentJob = -1;
#endif
fs::path currentLog;
void logJobEvent(const fs::path& log, const std::string& event, int code = 0) {
    if (log.empty()) return;
    std::ofstream note(log, std::ios::app);
    if (!note) return;
    const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    note << "bridge=job-event timestamp_epoch_ms=" << stamp
         << " job_id=" << log.parent_path().filename().u8string()
         << " event=" << event << " exit_code=" << code << "\n";
}
std::atomic<unsigned> nextJob{0};
std::atomic<bool> cancelRequested{false};
bool jobActive() {
#ifdef _WIN32
    return currentJob != nullptr;
#else
    return currentJob > 0;
#endif
}

#ifdef _WIN32
std::wstring widen(const char* text) {
    if (!text) return {};
    int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, nullptr, 0);
    if (size <= 0) return {};
    std::wstring out(static_cast<size_t>(size), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, out.data(), size);
    out.pop_back();
    return out;
}
#endif
fs::path pathFromUtf8(const char* text) {
    return fs::u8path(text ? text : "");
}
std::string pathUtf8(const fs::path& path) {
    return path.u8string();
}
#ifdef _WIN32
std::string narrow(const std::wstring& text) {
    int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (size <= 0) return {};
    std::string out(static_cast<size_t>(size), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, out.data(), size, nullptr, nullptr);
    out.pop_back();
    return out;
}
#endif
bool stringArg(const ext_value* a, uint32_t n, uint32_t i) {
    return i < n && a[i].type == EXT_VALUE_STRING && a[i].as_string;
}
bool numberArg(const ext_value* a, uint32_t n, uint32_t i) {
    return i < n && a[i].type == EXT_VALUE_NUMBER && std::isfinite(a[i].as_number);
}
int32_t error(ext_value* result, const std::string& message, int32_t code = EXT_STATUS_ERROR) {
    response = message;
    result->type = EXT_VALUE_STRING;
    result->as_string = response.c_str();
    return code;
}
int32_t okString(ext_value* result, const std::string& message) {
    response = message;
    result->type = EXT_VALUE_STRING;
    result->as_string = response.c_str();
    return EXT_STATUS_OK;
}
int32_t okNumber(ext_value* result, double value) {
    result->type = EXT_VALUE_NUMBER;
    result->as_number = value;
    return EXT_STATUS_OK;
}
int32_t okObject(ext_value* result, void* object) {
    result->type = EXT_VALUE_OBJECT;
    result->as_object = object;
    return EXT_STATUS_OK;
}
#ifdef _WIN32
std::wstring quote(const std::wstring& arg) {
    std::wstring result = L"\"";
    unsigned slashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') { ++slashes; continue; }
        if (c == L'\"') {
            result.append(slashes * 2 + 1, L'\\');
            result += c;
            slashes = 0;
            continue;
        }
        result.append(slashes, L'\\');
        slashes = 0;
        result += c;
    }
    result.append(slashes * 2, L'\\');
    result += L'\"';
    return result;
}
std::wstring winError(DWORD code) {
    return L"Windows error " + std::to_wstring(code);
}
#endif
fs::path bundleRoot() {
#ifdef _WIN32
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&bundleRoot), &module)) return {};
    std::wstring buffer(32768, L'\0');
    DWORD size = GetModuleFileNameW(module, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (!size || size >= buffer.size()) return {};
    buffer.resize(size);
    return fs::path(buffer).parent_path().parent_path().parent_path().parent_path();
#else
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&bundleRoot), &info) || !info.dli_fname) return {};
    return fs::canonical(fs::u8path(info.dli_fname)).parent_path()
        .parent_path().parent_path().parent_path();
#endif
}

template<class T> void put(std::ostream& file, T data) {
    file.write(reinterpret_cast<const char*>(&data), sizeof(data));
}
template<class T> T get(std::istream& file) {
    T value{};
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    return value;
}
struct Writer {
    std::ofstream file;
    uint16_t channels{};
    uint32_t rate{};
    uint64_t frames{};
};
struct Reader {
    std::ifstream file;
    uint16_t channels{};
    uint16_t bits{};
    uint16_t format{};
    uint32_t rate{};
    uint64_t frames{};
    uint64_t position{};
    uint64_t dataOffset{};
};
bool header(Writer& writer) {
    auto& f = writer.file;
    f.write("RIFF", 4); put<uint32_t>(f, 0);
    f.write("WAVEfmt ", 8); put<uint32_t>(f, 16);
    put<uint16_t>(f, 3); put<uint16_t>(f, writer.channels);
    put<uint32_t>(f, writer.rate);
    put<uint32_t>(f, writer.rate * writer.channels * 4);
    put<uint16_t>(f, writer.channels * 4); put<uint16_t>(f, 32);
    f.write("data", 4); put<uint32_t>(f, 0);
    return f.good();
}
bool parseHeader(Reader& r) {
    char tag[4];
    r.file.read(tag, 4);
    if (std::memcmp(tag, "RIFF", 4)) return false;
    get<uint32_t>(r.file);
    r.file.read(tag, 4);
    if (std::memcmp(tag, "WAVE", 4)) return false;
    bool fmt = false, data = false;
    for (unsigned i = 0; i < 128 && r.file; ++i) {
        r.file.read(tag, 4);
        if (!r.file) break;
        uint32_t size = get<uint32_t>(r.file);
        const auto position = r.file.tellg();
        if (!std::memcmp(tag, "fmt ", 4) && size >= 16) {
            r.format = get<uint16_t>(r.file);
            r.channels = get<uint16_t>(r.file);
            r.rate = get<uint32_t>(r.file);
            get<uint32_t>(r.file); get<uint16_t>(r.file);
            r.bits = get<uint16_t>(r.file);
            fmt = true;
        } else if (!std::memcmp(tag, "data", 4)) {
            r.dataOffset = static_cast<uint64_t>(position);
            if (r.channels && r.bits) r.frames = size / (r.channels * (r.bits / 8));
            data = true;
        }
        if (fmt && data) break;
        r.file.seekg(position + static_cast<std::streamoff>(size + (size & 1)));
    }
    if (!fmt || !data || (r.channels != 1 && r.channels != 2)
        || !((r.format == 1 && (r.bits == 16 || r.bits == 24 || r.bits == 32))
             || (r.format == 3 && r.bits == 32))) return false;
    r.file.clear();
    r.file.seekg(static_cast<std::streamoff>(r.dataOffset));
    return r.file.good() && r.frames > 0;
}
std::string lastProgress() {
    fs::path path;
    // A new effect may poll before its worker has started. Never serve the
    // previous job's final progress to that new effect instance.
    {
        std::lock_guard<std::mutex> lock(runMutex);
        if (jobActive()) path = currentLog;
    }
    if (path.empty()) return "Preparing AudioSR";
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return "Starting AudioSR";
    auto end = file.tellg();
    if (end > 32768) file.seekg(end - std::streamoff(32768));
    else file.seekg(0);
    std::string line, last, progress;
    while (std::getline(file, line)) {
        if (line.find("bridge_progress=") != std::string::npos) progress = line;
        if (line.find("bridge_progress=") != std::string::npos || line.find("stage=") != std::string::npos || line.find("DDIM ") != std::string::npos
            || line.find("bridge=heartbeat") != std::string::npos
            || (line.find("bridge=job-power") != std::string::npos
                && (line.find("event=wsl_launch") != std::string::npos
                    || line.find("event=startup_wait") != std::string::npos
                    || line.find("event=acquired") != std::string::npos))) last = line;
    }
    if (!progress.empty()) last = progress;
    if (last.size() > 250) last.resize(250);
    return last.empty() ? "AudioSR processing" : last;
}
fs::path jobRoot() {
#ifdef _WIN32
    wchar_t temp[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, temp)) throw std::runtime_error("No temporary directory");
    return fs::path(temp) / L"OpenVINOBridge";
#else
    return fs::temp_directory_path() / "OpenVINOBridge";
#endif
}
bool sameFile(const fs::path& left, const fs::path& right) {
    if (fs::file_size(left) != fs::file_size(right)) return false;
    std::ifstream a(left, std::ios::binary), b(right, std::ios::binary);
    if (!a || !b) return false;
    char first[65536], second[65536];
    do {
        a.read(first, sizeof(first));
        b.read(second, sizeof(second));
        if (a.gcount() != b.gcount() || std::memcmp(first, second, static_cast<size_t>(a.gcount()))) return false;
    } while (a.gcount() > 0);
    return true;
}
std::string resumableJob(const fs::path& fresh, int steps, int tileFrames,
                        const std::string& precision = {}) {
    const fs::path root = fresh.parent_path().parent_path();
    if (!fresh.is_absolute() || root.empty() || root == root.root_path()
        || fresh.filename() != "input.wav"
        || pathUtf8(fresh.parent_path().filename()).rfind("job-", 0) != 0
        || !fs::is_regular_file(fresh) || !fs::is_directory(root)) return {};
    fs::path best;
    fs::file_time_type newest{};
    const std::regex stepsField("\\\"steps\\\"\\s*:\\s*" + std::to_string(steps) + "(?:\\s*[,}])");
    const std::regex tileField("\\\"vocoder_tile_frames\\\"\\s*:\\s*" + std::to_string(tileFrames) + "(?:\\s*[,}])");
    const std::regex backendField("\\\"ddpm_backend\\\"\\s*:\\s*\\\""
                                  + std::string(precision == "fp32" ? "directml-fp32-experimental-v1"
                                                 : "directml-experimental-v1") + "\\\"");
    const std::regex boundedField("\\\"backend\\\"\\s*:\\s*\\\"linux-bounded-dml\\\"");
    for (const auto& entry : fs::directory_iterator(root)) {
        if (!entry.is_directory() || entry.path() == fresh.parent_path()
            || pathUtf8(entry.path().filename()).rfind("job-", 0) != 0) continue;
        const fs::path oldInput = entry.path() / "input.wav";
        const fs::path manifest = entry.path() / "output.wav.audiosr-work" / "run.json";
        if (!fs::is_regular_file(oldInput) || !fs::is_regular_file(manifest)
            || fs::exists(entry.path() / "output.wav") || fs::file_size(manifest) > 65536) continue;
        std::ifstream file(manifest);
        const std::string contents(std::istreambuf_iterator<char>{file}, {});
        const bool bounded = std::regex_search(contents, boundedField);
        if (!std::regex_search(contents, stepsField)
            || (!bounded && !std::regex_search(contents, tileField))
            || (!bounded && !precision.empty() && !std::regex_search(contents, backendField))
            || !sameFile(fresh, oldInput)) continue;
        const auto modified = fs::last_write_time(manifest);
        if (best.empty() || modified > newest) { best = entry.path(); newest = modified; }
    }
    return best.empty() ? std::string{} : pathUtf8(best);
}
int32_t run(const ext_value* a, uint32_t n, ext_value* result) {
    if (cancelRequested.load()) return error(result, "AudioSR was cancelled");
    if (n != 10 && n != 11 && n != 12 && n != 15 && n != 17 && n != 18 && n != 19 && n != 20 && n != 21 && n != 22)
        return error(result, "Invalid AudioSR run arguments", EXT_STATUS_INVALID_ARGUMENT);
    for (uint32_t i = 0; i < 6; ++i) if (!stringArg(a, n, i)) return error(result, "Invalid path", EXT_STATUS_INVALID_ARGUMENT);
    if (!numberArg(a, n, 6) || !numberArg(a, n, 7) || !numberArg(a, n, 8) || !numberArg(a, n, 9))
        return error(result, "Invalid run settings", EXT_STATUS_INVALID_ARGUMENT);
    if (n >= 11 && (!stringArg(a, n, 10) ||
                    (std::string(a[10].as_string) != "fp16" &&
                     std::string(a[10].as_string) != "fp32" &&
                     std::string(a[10].as_string) != "auto")))
        return error(result, "Invalid AudioSR precision", EXT_STATUS_INVALID_ARGUMENT);
    if (n >= 12 && (!stringArg(a, n, 11) ||
                    (std::string(a[11].as_string) != "basic" &&
                     std::string(a[11].as_string) != "speech" &&
                     std::string(a[11].as_string) != "noise" &&
                     std::string(a[11].as_string) != "music" &&
                     std::string(a[11].as_string) != "whisper" &&
                     std::string(a[11].as_string) != "musicgen")))
        return error(result, "Invalid Super Resolution model", EXT_STATUS_INVALID_ARGUMENT);
    if (n >= 15 && (!stringArg(a, n, 12) ||
                    (std::string(a[12].as_string) != "on" && std::string(a[12].as_string) != "off") ||
                    !numberArg(a, n, 13) || !numberArg(a, n, 14) ||
                    !std::isfinite(a[13].as_number) || !std::isfinite(a[14].as_number) ||
                    a[13].as_number < 0 || a[13].as_number > 2147483647 ||
                    std::floor(a[13].as_number) != a[13].as_number ||
                    a[14].as_number < 1 || a[14].as_number > 10))
        return error(result, "Invalid AudioSR level or sampling settings", EXT_STATUS_INVALID_ARGUMENT);
    if (n >= 17 && (!numberArg(a, n, 15) || !numberArg(a, n, 16)
        || (a[15].as_number != 0 && a[15].as_number != 1)
        || a[16].as_number <= 0 || a[16].as_number > 168))
        return error(result, "Invalid AudioSR sleep or maximum duration settings", EXT_STATUS_INVALID_ARGUMENT);
    if (n >= 18 && (!stringArg(a, n, 17) ||
                    (std::string(a[17].as_string) != "CPU" &&
                     std::string(a[17].as_string) != "GPU" &&
                     std::string(a[17].as_string) != "DML")))
        return error(result, "Invalid bridge device", EXT_STATUS_INVALID_ARGUMENT);
    const double maxSeconds = (n >= 17 ? a[16].as_number : 12.0) * 3600.0;
    const int steps = static_cast<int>(a[6].as_number), threads = static_cast<int>(a[7].as_number);
    const int chunkTimeout = static_cast<int>(a[8].as_number);
    const bool resume = a[9].as_number == 1;
    const bool noise = n >= 12 && std::string(a[11].as_string) == "noise";
    const bool music = n >= 12 && std::string(a[11].as_string) == "music";
    const bool whisper = n >= 12 && std::string(a[11].as_string) == "whisper";
    const bool musicgen = n >= 12 && std::string(a[11].as_string) == "musicgen";
    const std::string jobLabel = whisper ? "Whisper transcription" :
        musicgen ? "Music generation" : music ? "Music separation" : noise ? "Noise suppression" : "AudioSR";
    if (n >= 20 && !whisper && !musicgen)
        return error(result, "Unexpected transcription arguments", EXT_STATUS_INVALID_ARGUMENT);
    if (n >= 18 && !noise && !music && !whisper && !musicgen)
        return error(result, "Unexpected device override", EXT_STATUS_INVALID_ARGUMENT);
    if (whisper && ((n != 20 && n != 21 && n != 22) || resume || steps != 1 ||
                    std::string(a[17].as_string) == "DML" ||
                    !stringArg(a, n, 18) || !numberArg(a, n, 19) ||
                    (a[19].as_number != 0 && a[19].as_number != 1) ||
                    (n >= 21 && (!numberArg(a, n, 20) ||
                                 (a[20].as_number != 0 && a[20].as_number != 1))) ||
                    (n == 22 && (!stringArg(a, n, 21) ||
                       (std::string(a[21].as_string) != "ggml-base.bin" &&
                        std::string(a[21].as_string) != "ggml-small.bin" &&
                        std::string(a[21].as_string) != "ggml-small.en-tdrz.bin" &&
                        std::string(a[21].as_string) != "ggml-medium.bin" &&
                        std::string(a[21].as_string) != "ggml-large-v1.bin" &&
                        std::string(a[21].as_string) != "ggml-large-v2.bin" &&
                        std::string(a[21].as_string) != "ggml-large-v3.bin")))))
        return error(result, "Invalid transcription run settings", EXT_STATUS_INVALID_ARGUMENT);
    if (noise && (n != 19 || resume || steps != 1 || !stringArg(a, n, 18) ||
                  (std::string(a[18].as_string) != "deepfilternet2" &&
                   std::string(a[18].as_string) != "deepfilternet3" &&
                   std::string(a[18].as_string) != "denseunet")))
        return error(result, "Invalid noise suppression run settings", EXT_STATUS_INVALID_ARGUMENT);
    if (music && (n != 18 || resume || steps != 1))
        return error(result, "Invalid music separation run settings", EXT_STATUS_INVALID_ARGUMENT);
    if (musicgen && ((n != 21 && n != 22) || resume || steps != 1 ||
                     (std::string(a[17].as_string) != "CPU" &&
                      std::string(a[17].as_string) != "GPU" &&
                      std::string(a[17].as_string) != "DML") ||
                     !stringArg(a, n, 18) || !numberArg(a, n, 19) || !numberArg(a, n, 20) ||
                     std::strlen(a[18].as_string) == 0 || std::strlen(a[18].as_string) > 512 ||
                     a[19].as_number < 50 || a[19].as_number > 15000 ||
                     std::floor(a[19].as_number) != a[19].as_number ||
                     std::fmod(a[19].as_number, 50) != 0 ||
                     a[20].as_number < 1 || a[20].as_number > 2048 ||
                     std::floor(a[20].as_number) != a[20].as_number ||
                     (n == 22 && (!numberArg(a, n, 21) ||
                                  (a[21].as_number != 1 && a[21].as_number != 2))) ||
                     (std::string(a[17].as_string) == "DML" &&
                      (n != 22 || a[21].as_number != 2))))
        return error(result, "Invalid music generation run settings", EXT_STATUS_INVALID_ARGUMENT);
    if (noise && std::string(a[17].as_string) == "DML")
        return error(result, "Invalid noise suppression device", EXT_STATUS_INVALID_ARGUMENT);
    if (steps < 1 || steps > 100 || threads < 1 || threads > 32 || chunkTimeout < 1 || chunkTimeout > 86400)
        return error(result, "Run settings out of range", EXT_STATUS_INVALID_ARGUMENT);
    const fs::path python = pathFromUtf8(a[0].as_string), script = pathFromUtf8(a[1].as_string);
    const fs::path config = pathFromUtf8(a[2].as_string), input = pathFromUtf8(a[3].as_string);
    const fs::path output = pathFromUtf8(a[4].as_string), log = pathFromUtf8(a[5].as_string);
    if (!fs::is_regular_file(python) || !fs::is_regular_file(script) || !fs::is_regular_file(config)
        || (!musicgen && !fs::is_regular_file(input))) return error(result, "AudioSR installation or input is missing");
    if (fs::exists(output)) return error(result, "AudioSR output already exists; refusing overwrite");
    int code = 1;
    bool waitFailed = false;
#ifdef _WIN32
    std::wstring command = quote(python.wstring()) + L" " + quote(script.wstring()) + L" --config "
        + quote(config.wstring()) + (noise ? L" denoise --input " : music ? L" separate --input " : whisper ? L" transcribe --input " : musicgen ? L" generate-music --input " : L" super-resolve --input ") + quote(input.wstring())
        + L" --output " + quote(output.wstring()) + L" --steps " + std::to_wstring(steps)
        + L" --threads " + std::to_wstring(threads) + L" --chunk-timeout-seconds " + std::to_wstring(chunkTimeout)
        + (resume ? L" --resume" : L"")
        + (n >= 11 && std::string(a[10].as_string) != "auto"
           ? L" --precision " + widen(a[10].as_string) : L"")
        + (n >= 12 ? L" --model " + widen(a[11].as_string) : L"")
        + (n >= 15 ? L" --output-rms " + std::wstring(std::string(a[12].as_string) == "on"
             ? L"intel-per-channel" : L"off")
             + L" --seed " + std::to_wstring(static_cast<int64_t>(a[13].as_number))
             + L" --guidance " + std::to_wstring(a[14].as_number) : L"")
        + (n >= 17 ? L" --prevent-sleep-during-job "
             + std::wstring(a[15].as_number == 1 ? L"on" : L"off") : L"")
        + (noise || music || whisper || musicgen ? L" --device " + widen(a[17].as_string) : L"")
        + (noise ? L" --noise-model " + widen(a[18].as_string) : L"")
        + (musicgen ? L" --prompt " + quote(widen(a[18].as_string))
             + L" --tokens " + std::to_wstring(static_cast<int>(a[19].as_number))
             + L" --top-k " + std::to_wstring(static_cast<int>(a[20].as_number))
             + L" --channels " + std::to_wstring(n == 22 ? static_cast<int>(a[21].as_number) : 1) : L"")
        + (whisper ? L" --speaker-labels " + std::wstring(a[19].as_number == 1 ? L"on" : L"off")
             + L" --speaker-prefix " + quote(widen(a[18].as_string))
             + L" --match-speakers " + std::wstring(n >= 21 && a[20].as_number == 1 ? L"on" : L"off")
             + (n == 22 ? L" --whisper-model " + widen(a[21].as_string) : L"") : L"");
    std::vector<wchar_t> mutableCommand(command.begin(), command.end());
    mutableCommand.push_back(L'\0');
    SECURITY_ATTRIBUTES attributes{};
    attributes.nLength = sizeof(attributes);
    attributes.bInheritHandle = TRUE;
    // A cancelled worker may briefly retain the inherited log handle. Allow
    // its temporary job directory to be cleaned up while Windows reaps it.
    HANDLE logFile = CreateFileW(log.c_str(), GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                 &attributes, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (logFile == INVALID_HANDLE_VALUE) return error(result, "Could not create AudioSR progress log");
    HANDLE inputFile = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   &attributes, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (inputFile == INVALID_HANDLE_VALUE) { CloseHandle(logFile); return error(result, "Could not open null input"); }
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (!job) { CloseHandle(inputFile); CloseHandle(logFile); return error(result, "Could not create process job"); }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdOutput = logFile;
    startup.hStdError = logFile;
    startup.hStdInput = inputFile;
    PROCESS_INFORMATION process{};
    BOOL started = CreateProcessW(python.c_str(), mutableCommand.data(), nullptr, nullptr, TRUE,
                                  CREATE_NO_WINDOW | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS,
                                  nullptr, nullptr, &startup, &process);
    CloseHandle(inputFile);
    CloseHandle(logFile);
    if (!started) { CloseHandle(job); return error(result, "Could not start bridge Python: " + narrow(winError(GetLastError()))); }
    if (!AssignProcessToJobObject(job, process.hProcess)) {
        TerminateProcess(process.hProcess, 1);
        CloseHandle(process.hThread); CloseHandle(process.hProcess); CloseHandle(job);
        return error(result, "Could not attach bridge to cancellable process job");
    }
    {
        std::lock_guard<std::mutex> lock(runMutex);
        if (currentJob || cancelRequested.load()) {
            TerminateJobObject(job, 1);
            CloseHandle(process.hThread); CloseHandle(process.hProcess); CloseHandle(job);
            return error(result, cancelRequested.load() ? "AudioSR was cancelled" : "Another AudioSR job is already running");
        }
        currentJob = job;
        currentLog = log;
    }
    ResumeThread(process.hThread);
    logJobEvent(log, "start");
    const DWORD waitLimit = static_cast<DWORD>(maxSeconds * 1000);
    DWORD waited = WaitForSingleObject(process.hProcess, waitLimit);
    const bool timedOut = waited == WAIT_TIMEOUT;
    if (waited != WAIT_OBJECT_0) {
        TerminateJobObject(job, 1);
        WaitForSingleObject(process.hProcess, 10000);
    }
    DWORD winCode = 1;
    GetExitCodeProcess(process.hProcess, &winCode);
    code = static_cast<int>(winCode);
    CloseHandle(process.hThread); CloseHandle(process.hProcess);
    {
        std::lock_guard<std::mutex> lock(runMutex);
        currentJob = nullptr;
        currentLog.clear();
        CloseHandle(job);
    }
    waitFailed = waited != WAIT_OBJECT_0 && !timedOut;
#else
    std::vector<std::string> words = {
        pathUtf8(python), pathUtf8(script), "--config", pathUtf8(config),
        noise ? "denoise" : music ? "separate" : whisper ? "transcribe" : musicgen ? "generate-music" : "super-resolve", "--input", pathUtf8(input), "--output", pathUtf8(output),
        "--steps", std::to_string(steps), "--threads", std::to_string(threads),
        "--chunk-timeout-seconds", std::to_string(chunkTimeout)
    };
    if (resume) words.emplace_back("--resume");
    if (n >= 11 && std::string(a[10].as_string) != "auto") {
        words.emplace_back("--precision"); words.emplace_back(a[10].as_string);
    }
    if (n >= 12) { words.emplace_back("--model"); words.emplace_back(a[11].as_string); }
    if (n >= 15) {
        words.emplace_back("--output-rms");
        words.emplace_back(std::string(a[12].as_string) == "on" ? "intel-per-channel" : "off");
        words.emplace_back("--seed"); words.emplace_back(std::to_string(static_cast<int64_t>(a[13].as_number)));
        words.emplace_back("--guidance"); words.emplace_back(std::to_string(a[14].as_number));
    }
    if (n >= 17) {
        words.emplace_back("--prevent-sleep-during-job");
        words.emplace_back(a[15].as_number == 1 ? "on" : "off");
    }
    if (noise || music || whisper || musicgen) { words.emplace_back("--device"); words.emplace_back(a[17].as_string); }
    if (noise) { words.emplace_back("--noise-model"); words.emplace_back(a[18].as_string); }
    if (musicgen) {
        words.emplace_back("--prompt"); words.emplace_back(a[18].as_string);
        words.emplace_back("--tokens"); words.emplace_back(std::to_string(static_cast<int>(a[19].as_number)));
        words.emplace_back("--top-k"); words.emplace_back(std::to_string(static_cast<int>(a[20].as_number)));
        words.emplace_back("--channels"); words.emplace_back(std::to_string(n == 22 ? static_cast<int>(a[21].as_number) : 1));
    }
    if (whisper) {
        words.emplace_back("--speaker-labels"); words.emplace_back(a[19].as_number == 1 ? "on" : "off");
        words.emplace_back("--speaker-prefix"); words.emplace_back(a[18].as_string);
        words.emplace_back("--match-speakers"); words.emplace_back(n >= 21 && a[20].as_number == 1 ? "on" : "off");
        if (n == 22) { words.emplace_back("--whisper-model"); words.emplace_back(a[21].as_string); }
    }
    std::vector<char*> argv;
    for (auto& word : words) argv.push_back(word.data());
    argv.push_back(nullptr);
    const int logFd = open(log.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (logFd < 0) return error(result, "Could not create AudioSR progress log: " + std::string(std::strerror(errno)));
    posix_spawn_file_actions_t actions;
    posix_spawnattr_t attributes;
    posix_spawn_file_actions_init(&actions);
    posix_spawnattr_init(&attributes);
    posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, logFd, STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, logFd, STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, logFd);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
    posix_spawnattr_setpgroup(&attributes, 0);
    pid_t child = -1;
    int startCode = 0;
    {
        std::lock_guard<std::mutex> lock(runMutex);
        if (currentJob != -1 || cancelRequested.load()) {
            posix_spawnattr_destroy(&attributes);
            posix_spawn_file_actions_destroy(&actions);
            close(logFd);
            return error(result, cancelRequested.load() ? "AudioSR was cancelled" : "Another AudioSR job is already running");
        }
        startCode = posix_spawn(&child, python.c_str(), &actions, &attributes, argv.data(), environ);
        if (startCode == 0) { currentJob = child; currentLog = log; }
    }
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    close(logFd);
    if (startCode != 0) return error(result, "Could not start bridge Python: " + std::string(std::strerror(startCode)));
    logJobEvent(log, "start");
    int status = 0;
    pid_t waited = 0;
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(static_cast<int64_t>(maxSeconds * 1000));
    while (std::chrono::steady_clock::now() < deadline) {
        waited = waitpid(child, &status, WNOHANG);
        if (waited == child || (waited < 0 && errno != EINTR)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    const bool timedOut = waited == 0;
    if (timedOut) {
        kill(-child, SIGKILL);
        do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    }
    waitFailed = waited != child;
    if (waitFailed) kill(-child, SIGKILL);
    else code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 1);
    {
        std::lock_guard<std::mutex> lock(runMutex);
        currentJob = -1;
        currentLog.clear();
    }
#endif
    if (timedOut) {
        logJobEvent(log, "timeout", 124);
        return error(result, jobLabel + " exceeded the configured maximum job duration. See " + pathUtf8(log));
    }
    logJobEvent(log, waitFailed ? "wait_failure" : code == 0 ? "end" : code == 130 ? "cancel" : "failure", code);
    if (waitFailed) return error(result, jobLabel + " process wait failed. See " + pathUtf8(log));
    if (whisper && code == -1073741795)
        return error(result, "Whisper stopped on an unsupported CPU instruction. "
                             "Re-run the transcription installer to build a CPU-compatible runtime. See " + pathUtf8(log));
    if (code != 0) {
        std::ifstream failureLog(log, std::ios::binary | std::ios::ate);
        if (failureLog) {
            const auto end = failureLog.tellg();
            if (end > 8192) failureLog.seekg(end - std::streamoff(8192));
            else failureLog.seekg(0);
            const std::string tail(std::istreambuf_iterator<char>{failureLog}, {});
            if (tail.find("Hybrid vocoder worker exited with code 124") != std::string::npos)
                return error(result, "AudioSR vocoder tile timed out; completed tiles were saved. "
                                     "Reapply to the same selection and preset to resume. See " + pathUtf8(log));
            if (tail.find("Hybrid vocoder worker exited with code 125") != std::string::npos)
                return error(result, "AudioSR stopped because free memory fell too low; checkpoints were saved. "
                                     "See " + pathUtf8(log));
        }
    }
    if (code != 0 || !fs::is_regular_file(output)) {
        return error(result, jobLabel + " failed (exit " + std::to_string(code) + "). See " + pathUtf8(log));
    }
    return okString(result, pathUtf8(output));
}
} // namespace

extern "C" EXT_EXPORT int32_t extension_dispatch_v0(
    const char* call, const ext_value* args, uint32_t count, ext_value* result) {
    if (!call || !result) return EXT_STATUS_INVALID_ARGUMENT;
    try {
        const std::string name(call);
        if (name == "bundle_root") return okString(result, pathUtf8(bundleRoot()));
        if (name == "job_dir") {
            if (count != 0 && (count != 1 || !stringArg(args, count, 0)))
                return error(result, "Invalid AudioSR job root", EXT_STATUS_INVALID_ARGUMENT);
            cancelRequested = false;
            fs::path root = count == 1 ? pathFromUtf8(args[0].as_string) : jobRoot();
            if (!root.is_absolute() || root == root.root_path() || fs::is_symlink(root))
                return error(result, "AudioSR job root must be an ordinary absolute directory");
            fs::create_directories(root);
            for (int i = 0; i < 10; ++i) {
#ifdef _WIN32
                const auto processId = static_cast<uint64_t>(GetCurrentProcessId());
                const auto tick = static_cast<uint64_t>(GetTickCount64());
#else
                const auto processId = static_cast<uint64_t>(getpid());
                const auto tick = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
                fs::path path = root / ("job-" + std::to_string(processId) + "-"
                                         + std::to_string(tick) + "-" + std::to_string(++nextJob));
                if (fs::create_directory(path)) return okString(result, pathUtf8(path));
            }
            return error(result, "Could not allocate AudioSR job directory");
        }
        if (name == "safe_threads") {
#ifdef _WIN32
            const unsigned logical = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
#else
            const long online = sysconf(_SC_NPROCESSORS_ONLN);
            const unsigned logical = online > 0 ? static_cast<unsigned>(online) : 1u;
#endif
            // Leave at least one logical processor, or a quarter of a larger
            // machine, available to Audacity and the operating system.
            const unsigned reserved = std::max(1u, logical / 4);
            // The actual OpenVINO count is further limited to physical cores
            // by ov_bridge.py. Avoid a fixed eight-thread ceiling on larger PCs.
            unsigned threads = std::max(1u, std::min(32u, logical > reserved ? logical - reserved : 1u));
#ifdef _WIN32
            MEMORYSTATUSEX memory{};
            memory.dwLength = sizeof(memory);
            if (GlobalMemoryStatusEx(&memory)) {
                // Keep 4 GiB free for the OS, Audacity, and the separate
                // vocoder process. Budget another 1 GiB per CPU worker.
                constexpr ULONGLONG gib = 1024ull * 1024ull * 1024ull;
                const ULONGLONG available = memory.ullAvailPhys;
                const unsigned memoryThreads = available > 4 * gib
                    ? static_cast<unsigned>(std::min<ULONGLONG>(32, (available - 4 * gib) / gib))
                    : 1u;
                threads = std::max(1u, std::min(threads, memoryThreads));
            } else {
                // Preserve the old conservative ceiling if RAM cannot be read.
                threads = std::min(threads, 4u);
            }
#else
            std::ifstream memory("/proc/meminfo");
            std::string key, unit;
            uint64_t kib = 0, available = 0;
            while (memory >> key >> kib >> unit) {
                if (key == "MemAvailable:") { available = kib * 1024; break; }
            }
            constexpr uint64_t gib = 1024ull * 1024ull * 1024ull;
            const unsigned memoryThreads = available > 4 * gib
                ? static_cast<unsigned>(std::min<uint64_t>(32, (available - 4 * gib) / gib)) : 1u;
            threads = std::max(1u, std::min(threads, available ? memoryThreads : 4u));
#endif
            return okNumber(result, threads);
        }
        if (name == "resume_job") {
            if ((count != 3 && count != 4) || !stringArg(args, count, 0) || !numberArg(args, count, 1)
                || !numberArg(args, count, 2))
                return error(result, "Invalid resume lookup", EXT_STATUS_INVALID_ARGUMENT);
            if (count == 4 && (!stringArg(args, count, 3) ||
                               (std::string(args[3].as_string) != "fp16" &&
                                std::string(args[3].as_string) != "fp32")))
                return error(result, "Invalid resume precision", EXT_STATUS_INVALID_ARGUMENT);
            const int steps = static_cast<int>(args[1].as_number);
            if (steps < 1 || steps > 100) return error(result, "Invalid diffusion steps");
            return okString(result, resumableJob(pathFromUtf8(args[0].as_string), steps,
                                                 static_cast<int>(args[2].as_number),
                                                 count == 4 ? args[3].as_string : ""));
        }
        if (name == "read_text") {
            if (count != 1 || !stringArg(args, count, 0)) return error(result, "Invalid file path", EXT_STATUS_INVALID_ARGUMENT);
            fs::path path = pathFromUtf8(args[0].as_string);
            if (fs::file_size(path) > 1048576) return error(result, "Configuration is too large");
            std::ifstream file(path, std::ios::binary);
            if (!file) return error(result, "Cannot read bridge configuration");
            return okString(result, std::string(std::istreambuf_iterator<char>(file), {}));
        }
        if (name == "writer_open") {
            if (count != 3 || !stringArg(args, count, 0) || !numberArg(args, count, 1) || !numberArg(args, count, 2))
                return error(result, "Invalid writer arguments", EXT_STATUS_INVALID_ARGUMENT);
            int channels = static_cast<int>(args[1].as_number), rate = static_cast<int>(args[2].as_number);
            if ((channels != 1 && channels != 2) || rate < 8000 || rate > 384000) return error(result, "Unsupported input audio format");
            auto* writer = new Writer;
            writer->channels = static_cast<uint16_t>(channels);
            writer->rate = static_cast<uint32_t>(rate);
            writer->file.open(pathFromUtf8(args[0].as_string), std::ios::binary | std::ios::out | std::ios::trunc);
            if (!writer->file || !header(*writer)) { delete writer; return error(result, "Could not open input WAV"); }
            return okObject(result, writer);
        }
        if (name == "writer_write") {
            if (count < 2 || args[0].type != EXT_VALUE_OBJECT) return error(result, "Invalid writer handle");
            auto* writer = static_cast<Writer*>(args[0].as_object);
            if (!writer || count != static_cast<uint32_t>(writer->channels) + 1) return error(result, "Channel count mismatch");
            auto bytes = args[1].as_buffer.size;
            if (args[1].type != EXT_VALUE_BUFFER || bytes % 4) return error(result, "Invalid audio buffer");
            for (unsigned c = 1; c < count; ++c)
                if (args[c].type != EXT_VALUE_BUFFER || args[c].as_buffer.size != bytes) return error(result, "Buffer size mismatch");
            uint64_t frames = bytes / 4;
            if ((writer->frames + frames) * writer->channels * 4 > UINT32_MAX - 36)
                return error(result, "WAV exceeds 4 GiB limit");
            std::vector<float> interleaved(static_cast<size_t>(frames) * writer->channels);
            for (size_t i = 0; i < frames; ++i)
                for (unsigned c = 0; c < writer->channels; ++c)
                    interleaved[i * writer->channels + c] = static_cast<const float*>(args[c + 1].as_buffer.data)[i];
            writer->file.write(reinterpret_cast<const char*>(interleaved.data()), static_cast<std::streamsize>(interleaved.size() * 4));
            if (!writer->file) return error(result, "Input WAV write failed");
            writer->frames += frames;
            return okNumber(result, static_cast<double>(frames));
        }
        if (name == "writer_close") {
            if (count != 1 || args[0].type != EXT_VALUE_OBJECT) return error(result, "Invalid writer handle");
            auto* writer = static_cast<Writer*>(args[0].as_object);
            if (!writer) return error(result, "Invalid writer handle");
            uint32_t dataBytes = static_cast<uint32_t>(writer->frames * writer->channels * 4);
            writer->file.seekp(4); put<uint32_t>(writer->file, dataBytes + 36);
            writer->file.seekp(40); put<uint32_t>(writer->file, dataBytes);
            bool good = writer->file.good();
            writer->file.close();
            delete writer;
            if (!good) return error(result, "Could not finalize input WAV");
            return okNumber(result, dataBytes);
        }
        if (name == "reader_open") {
            if (count != 1 || !stringArg(args, count, 0)) return error(result, "Invalid reader arguments");
            auto* reader = new Reader;
            reader->file.open(pathFromUtf8(args[0].as_string), std::ios::binary);
            if (!reader->file || !parseHeader(*reader)) { delete reader; return error(result, "Invalid AudioSR output WAV"); }
            return okObject(result, reader);
        }
        if (name == "reader_info") {
            if (count != 1 || args[0].type != EXT_VALUE_OBJECT) return error(result, "Invalid reader handle");
            auto* reader = static_cast<Reader*>(args[0].as_object);
            return okString(result, "{\"channels\":" + std::to_string(reader->channels) + ",\"rate\":"
                + std::to_string(reader->rate) + ",\"frames\":" + std::to_string(reader->frames) + "}");
        }
        if (name == "reader_read") {
            if (count < 2 || args[0].type != EXT_VALUE_OBJECT) return error(result, "Invalid reader handle");
            auto* reader = static_cast<Reader*>(args[0].as_object);
            if (!reader || count != static_cast<uint32_t>(reader->channels) + 1) return error(result, "Channel count mismatch");
            if (args[1].type != EXT_VALUE_BUFFER || args[1].as_buffer.size % 4) return error(result, "Invalid output buffer");
            uint64_t want = args[1].as_buffer.size / 4;
            for (unsigned c = 1; c < count; ++c)
                if (args[c].type != EXT_VALUE_BUFFER || args[c].as_buffer.size != args[1].as_buffer.size)
                    return error(result, "Output buffer size mismatch");
            uint64_t got = std::min(want, reader->frames - reader->position);
            for (uint64_t i = 0; i < got; ++i) {
                for (unsigned c = 0; c < reader->channels; ++c) {
                    float sample = 0;
                    if (reader->format == 3) sample = get<float>(reader->file);
                    else if (reader->bits == 16) sample = get<int16_t>(reader->file) / 32768.0f;
                    else if (reader->bits == 32) sample = get<int32_t>(reader->file) / 2147483648.0f;
                    else {
                        unsigned char b[3]; reader->file.read(reinterpret_cast<char*>(b), 3);
                        int32_t v = static_cast<int32_t>(b[0]) | (static_cast<int32_t>(b[1]) << 8) | (static_cast<int32_t>(b[2]) << 16);
                        if (v & 0x800000) v |= ~0xffffff;
                        sample = v / 8388608.0f;
                    }
                    static_cast<float*>(args[c + 1].as_buffer.data)[i] = sample;
                }
            }
            if (!reader->file) return error(result, "AudioSR WAV read failed");
            reader->position += got;
            return okNumber(result, static_cast<double>(got));
        }
        if (name == "reader_close") {
            if (count != 1 || args[0].type != EXT_VALUE_OBJECT) return error(result, "Invalid reader handle");
            delete static_cast<Reader*>(args[0].as_object);
            return okNumber(result, 1);
        }
        if (name == "progress") return okString(result, lastProgress());
        if (name == "cancel") {
            cancelRequested = true;
            std::lock_guard<std::mutex> lock(runMutex);
            if (jobActive()) {
#ifdef _WIN32
                TerminateJobObject(currentJob, 130);
#else
                kill(-currentJob, SIGKILL);
#endif
                logJobEvent(currentLog, "cancel_requested", 130);
            }
            return okNumber(result, 1);
        }
        if (name == "run") return run(args, count, result);
        return error(result, "Unknown native call", EXT_STATUS_UNKNOWN_CALL);
    } catch (const std::exception& exc) {
        return error(result, exc.what());
    } catch (...) {
        return error(result, "Unknown native error");
    }
}
