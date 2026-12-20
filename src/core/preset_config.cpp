#include "navisalt/preset_config.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <sys/stat.h>

namespace navisalt {
namespace {

namespace fs = std::filesystem;

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

std::string strip_comment(const std::string& line) {
    bool in_single = false;
    bool in_double = false;
    bool escape = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (escape) {
            escape = false;
            continue;
        }
        if (in_double && c == '\\') {
            escape = true;
            continue;
        }
        if (!in_single && c == '"') {
            in_double = !in_double;
        } else if (!in_double && c == '\'') {
            in_single = !in_single;
        } else if (!in_single && !in_double && c == '#') {
            return line.substr(0, i);
        }
    }
    return line;
}

bool parse_toml_string(const std::string& raw, std::string& out, std::string* err, int lineno) {
    const std::string v = trim(raw);
    if (v.empty()) {
        out.clear();
        return true;
    }
    if (v.front() == '"') {
        if (v.size() < 2 || v.back() != '"') {
            set_err(err, "line " + std::to_string(lineno) + ": unterminated quoted string");
            return false;
        }
        std::string res;
        res.reserve(v.size() - 2);
        for (size_t i = 1; i + 1 < v.size(); ++i) {
            const char c = v[i];
            if (c == '\\') {
                if (i + 1 >= v.size() - 1) {
                    set_err(err, "line " + std::to_string(lineno) + ": trailing escape in string");
                    return false;
                }
                const char next = v[++i];
                if (next == 'n') res.push_back('\n');
                else if (next == 'r') res.push_back('\r');
                else if (next == 't') res.push_back('\t');
                else if (next == '\\' || next == '"') res.push_back(next);
                else {
                    set_err(err, "line " + std::to_string(lineno) + ": unsupported escape sequence");
                    return false;
                }
            } else {
                res.push_back(c);
            }
        }
        out = std::move(res);
        return true;
    }
    if (v.front() == '\'') {
        if (v.size() < 2 || v.back() != '\'') {
            set_err(err, "line " + std::to_string(lineno) + ": unterminated literal string");
            return false;
        }
        out = v.substr(1, v.size() - 2);
        return true;
    }
    out = v;
    return true;
}

bool parse_toml_bool(const std::string& raw, bool& out, std::string* err, int lineno) {
    const std::string v = trim(raw);
    if (v == "true") {
        out = true;
        return true;
    }
    if (v == "false") {
        out = false;
        return true;
    }
    set_err(err, "line " + std::to_string(lineno) + ": expected boolean (true/false), got '" + v + "'");
    return false;
}

bool parse_toml_i64(const std::string& raw, int64_t lo, int64_t hi, int64_t& out,
                    std::string* err, int lineno, const std::string& key) {
    const std::string v = trim(raw);
    int64_t val = 0;
    const char* end = v.data() + v.size();
    const auto res = std::from_chars(v.data(), end, val);
    if (v.empty() || res.ec != std::errc{} || res.ptr != end) {
        set_err(err, "line " + std::to_string(lineno) + ": invalid integer for '" + key + "': '" + v + "'");
        return false;
    }
    if (val < lo || val > hi) {
        set_err(err, "line " + std::to_string(lineno) + ": value out of range for '" + key + "'");
        return false;
    }
    out = val;
    return true;
}

bool parse_toml_size(const std::string& raw, size_t& out, std::string* err, int lineno,
                     const std::string& key) {
    const std::string v = trim(raw);
    uint64_t val = 0;
    const char* end = v.data() + v.size();
    const auto res = std::from_chars(v.data(), end, val);
    if (v.empty() || v[0] == '-' || res.ec != std::errc{} || res.ptr != end ||
        val > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        set_err(err, "line " + std::to_string(lineno) + ": invalid unsigned integer for '" + key + "'");
        return false;
    }
    out = static_cast<size_t>(val);
    return true;
}

bool parse_toml_float(const std::string& raw, float lo, bool lo_inclusive, float hi, float& out,
                      std::string* err, int lineno, const std::string& key) {
    const std::string v = trim(raw);
    if (v.empty()) {
        set_err(err, "line " + std::to_string(lineno) + ": invalid float for '" + key + "'");
        return false;
    }
    float val = 0.0f;
    const char* end = v.data() + v.size();
    const auto res = std::from_chars(v.data(), end, val);
    if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(val)) {
        set_err(err, "line " + std::to_string(lineno) + ": invalid float for '" + key + "': '" + v + "'");
        return false;
    }
    const bool lo_ok = lo_inclusive ? (val >= lo) : (val > lo);
    if (!lo_ok || val > hi) {
        set_err(err, "line " + std::to_string(lineno) + ": value out of range for '" + key + "'");
        return false;
    }
    out = val;
    return true;
}

std::string fmt_float(float v) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(2) << v;
    return oss.str();
}

std::string toml_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (const char c : s) {
        if (c == '\\' || c == '"') {
            out.push_back('\\');
            out.push_back(c);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

std::string shell_quote(const std::string& s) {
    if (s.empty()) return "''";
    bool safe = true;
    for (const char c : s) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.' ||
              c == '/' || c == ':' || c == '~')) {
            safe = false;
            break;
        }
    }
    if (safe) return s;
    std::string out = "'";
    for (const char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool dir_has_gguf(const fs::path& dir) {
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(
             dir, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        std::error_code file_ec;
        if (!entry.is_regular_file(file_ec) || file_ec) continue;
        const std::string ext = entry.path().extension().string();
        if (ext == ".gguf" || ext == ".gguf_file") return true;
    }
    return false;
}

} // namespace

std::string expand_user_path(const std::string& path) {
    if (path.empty()) return path;
    if (path == "~") {
        const char* home = std::getenv("HOME");
        return home ? std::string(home) : path;
    }
    if (path.rfind("~/", 0) == 0) {
        const char* home = std::getenv("HOME");
        if (home) return std::string(home) + path.substr(1);
    }
    return path;
}

std::string default_preset_dir() {
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0] != '\0') {
        return (fs::path(xdg) / "navisalt" / "presets").string();
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return (fs::path(home) / ".config" / "navisalt" / "presets").string();
    }
    return "presets";
}

std::string resolve_preset_path(const std::string& name_or_path) {
    if (name_or_path.empty()) return (fs::path(default_preset_dir()) / "default.toml").string();
    if (name_or_path.find('/') != std::string::npos || ends_with(name_or_path, ".toml")) {
        return expand_user_path(name_or_path);
    }
    return (fs::path(default_preset_dir()) / (name_or_path + ".toml")).string();
}

std::vector<std::string> list_preset_files() {
    std::vector<std::string> files;
    std::error_code ec;
    const fs::path dir(default_preset_dir());
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) return files;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        std::error_code file_ec;
        if (!entry.is_regular_file(file_ec) || file_ec) continue;
        if (entry.path().extension() == ".toml") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::vector<std::string> discover_model_dirs() {
    std::vector<std::string> dirs;
    const char* home = std::getenv("HOME");
    if (!home || home[0] == '\0') return dirs;
    const fs::path root = fs::path(home) / "models";
    std::error_code ec;
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) return dirs;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (ec) break;
        std::error_code dir_ec;
        if (!entry.is_directory(dir_ec) || dir_ec) continue;
        if (dir_has_gguf(entry.path())) {
            dirs.push_back(entry.path().string());
        }
    }
    std::sort(dirs.begin(), dirs.end());
    return dirs;
}

bool is_loopback_host(const std::string& host) {
    return host == "localhost" || host == "::1" || host.rfind("127.", 0) == 0;
}

std::string generate_api_key() {
    std::array<unsigned char, 24> bytes{};
    bool filled = false;
    std::ifstream urandom("/dev/urandom", std::ios::in | std::ios::binary);
    if (urandom) {
        urandom.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        filled = (urandom.gcount() == static_cast<std::streamsize>(bytes.size()));
    }
    if (!filled) {
        std::random_device rd;
        for (size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<unsigned char>(rd() & 0xFFu);
        }
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(3 + bytes.size() * 2);
    out += "ns_";
    for (unsigned char b : bytes) {
        out.push_back(kHex[(b >> 4) & 0x0Fu]);
        out.push_back(kHex[b & 0x0Fu]);
    }
    return out;
}

bool ensure_preset_api_key(ServePreset& preset) {
    if (is_loopback_host(preset.host)) return false;
    if (!preset.api_key.empty()) return false;
    const char* env_key = std::getenv("NAVISALT_API_KEY");
    if (env_key && env_key[0] != '\0') return false;
    preset.api_key = generate_api_key();
    return true;
}

bool validate_serve_preset(const ServePreset& preset, std::string* err) {
    if (preset.host.empty()) {
        set_err(err, "host must not be empty");
        return false;
    }
    if (preset.port < 0 || preset.port > 65535) {
        set_err(err, "port must be in 0..65535");
        return false;
    }
    if (preset.spec != "none" && preset.spec != "sam-only" && preset.spec != "mtp") {
        set_err(err, "spec must be one of: none, sam-only, mtp");
        return false;
    }
    if (!std::isfinite(preset.temp) || preset.temp < 0.0f || preset.temp > 2.0f) {
        set_err(err, "temp must be in 0.0..2.0");
        return false;
    }
    if (!std::isfinite(preset.top_p) || preset.top_p <= 0.0f || preset.top_p > 1.0f) {
        set_err(err, "top_p must be in (0.0, 1.0]");
        return false;
    }
    if (preset.top_k < 0) {
        set_err(err, "top_k must be >= 0");
        return false;
    }
    if (!std::isfinite(preset.presence_penalty) || preset.presence_penalty < 0.0f ||
        preset.presence_penalty > 2.0f) {
        set_err(err, "presence_penalty must be in 0.0..2.0");
        return false;
    }
    if (preset.max_seq < 1) {
        set_err(err, "max_seq must be >= 1");
        return false;
    }
    if (preset.max_tokens < 1 || preset.max_tokens > preset.max_seq) {
        set_err(err, "max_tokens must be in 1..max_seq");
        return false;
    }
    if (preset.reserve_mib < 0) {
        set_err(err, "reserve_mib must be >= 0");
        return false;
    }
    if (preset.threads < 1 || preset.threads > 256) {
        set_err(err, "threads must be in 1..256");
        return false;
    }
    if (preset.max_slots < 1) {
        set_err(err, "max_slots must be >= 1");
        return false;
    }
    if (preset.kv_blocks < 1) {
        set_err(err, "kv_blocks must be >= 1");
        return false;
    }
    const char* env_key = std::getenv("NAVISALT_API_KEY");
    const bool has_key = !preset.api_key.empty() || (env_key && env_key[0] != '\0');
    if (!is_loopback_host(preset.host) && !has_key) {
        set_err(err, "non-loopback host requires api_key or NAVISALT_API_KEY");
        return false;
    }
    return true;
}

bool save_serve_preset(const std::string& path, const ServePreset& preset, std::string* err) {
    if (!validate_serve_preset(preset, err)) return false;
    const fs::path target(expand_user_path(path));
    std::error_code ec;
    if (target.has_parent_path()) {
        fs::create_directories(target.parent_path(), ec);
        if (ec) {
            set_err(err, "failed to create preset directory: " + ec.message());
            return false;
        }
    }
    std::ofstream out(target, std::ios::out | std::ios::trunc);
    if (!out) {
        set_err(err, "failed to open preset for writing: " + target.string());
        return false;
    }
    out << "# navisalt server preset\n"
        << "name = " << toml_quote(preset.name) << "\n"
        << "model = " << toml_quote(preset.model) << "\n"
        << "host = " << toml_quote(preset.host) << "\n"
        << "port = " << preset.port << "\n"
        << "spec = " << toml_quote(preset.spec) << "  # none | sam-only | mtp\n"
        << "temp = " << fmt_float(preset.temp) << "\n"
        << "top_p = " << fmt_float(preset.top_p) << "\n"
        << "top_k = " << preset.top_k << "\n"
        << "presence_penalty = " << fmt_float(preset.presence_penalty) << "\n"
        << "max_seq = " << preset.max_seq << "\n"
        << "max_tokens = " << preset.max_tokens << "\n"
        << "reserve_mib = " << preset.reserve_mib << "\n"
        << "threads = " << preset.threads << "\n"
        << "no_think = " << (preset.no_think ? "true" : "false") << "\n"
        << "sieve = " << (preset.sieve ? "true" : "false") << "\n"
        << "max_slots = " << preset.max_slots << "\n"
        << "max_queue = " << preset.max_queue << "\n"
        << "kv_blocks = " << preset.kv_blocks << "\n";
    if (!preset.api_key.empty()) {
        out << "api_key = " << toml_quote(preset.api_key) << "\n";
    }
    out.close();
    if (!out) {
        set_err(err, "failed to write preset: " + target.string());
        return false;
    }
    if (!preset.api_key.empty()) {
        ::chmod(target.c_str(), 0600);
    }
    return true;
}

bool load_serve_preset(const std::string& path, ServePreset& out, std::string* err) {
    const fs::path target(expand_user_path(path));
    std::ifstream in(target);
    if (!in) {
        set_err(err, "failed to open preset: " + target.string());
        return false;
    }
    ServePreset parsed;
    parsed.name = target.stem().string();
    bool saw_max_tokens = false;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const std::string cleaned = trim(strip_comment(line));
        if (cleaned.empty()) continue;
        const size_t eq = cleaned.find('=');
        if (eq == std::string::npos) {
            set_err(err, "line " + std::to_string(lineno) + ": expected key = value");
            return false;
        }
        const std::string key = trim(cleaned.substr(0, eq));
        const std::string val = trim(cleaned.substr(eq + 1));
        int64_t i64 = 0;
        if (key == "name") {
            if (!parse_toml_string(val, parsed.name, err, lineno)) return false;
        } else if (key == "model") {
            if (!parse_toml_string(val, parsed.model, err, lineno)) return false;
        } else if (key == "host") {
            if (!parse_toml_string(val, parsed.host, err, lineno)) return false;
        } else if (key == "port") {
            if (!parse_toml_i64(val, 0, 65535, i64, err, lineno, key)) return false;
            parsed.port = static_cast<int>(i64);
        } else if (key == "spec") {
            if (!parse_toml_string(val, parsed.spec, err, lineno)) return false;
        } else if (key == "temp") {
            if (!parse_toml_float(val, 0.0f, true, 2.0f, parsed.temp, err, lineno, key))
                return false;
        } else if (key == "top_p") {
            if (!parse_toml_float(val, 0.0f, false, 1.0f, parsed.top_p, err, lineno, key))
                return false;
        } else if (key == "top_k") {
            if (!parse_toml_i64(val, 0, std::numeric_limits<int>::max(), i64, err, lineno, key))
                return false;
            parsed.top_k = static_cast<int>(i64);
        } else if (key == "presence_penalty") {
            if (!parse_toml_float(val, 0.0f, true, 2.0f, parsed.presence_penalty, err, lineno, key))
                return false;
        } else if (key == "max_seq") {
            if (!parse_toml_i64(val, 1, std::numeric_limits<int>::max(), i64, err, lineno, key))
                return false;
            parsed.max_seq = static_cast<int>(i64);
        } else if (key == "max_tokens") {
            if (!parse_toml_i64(val, 1, std::numeric_limits<int>::max(), i64, err, lineno, key))
                return false;
            parsed.max_tokens = static_cast<int>(i64);
            saw_max_tokens = true;
        } else if (key == "reserve_mib") {
            if (!parse_toml_i64(val, 0, std::numeric_limits<int>::max(), i64, err, lineno, key))
                return false;
            parsed.reserve_mib = static_cast<int>(i64);
        } else if (key == "threads") {
            if (!parse_toml_i64(val, 1, 256, i64, err, lineno, key)) return false;
            parsed.threads = static_cast<int>(i64);
        } else if (key == "no_think") {
            if (!parse_toml_bool(val, parsed.no_think, err, lineno)) return false;
        } else if (key == "sieve") {
            if (!parse_toml_bool(val, parsed.sieve, err, lineno)) return false;
        } else if (key == "max_slots") {
            if (!parse_toml_i64(val, 1, std::numeric_limits<int>::max(), i64, err, lineno, key))
                return false;
            parsed.max_slots = static_cast<int>(i64);
        } else if (key == "max_queue") {
            if (!parse_toml_size(val, parsed.max_queue, err, lineno, key)) return false;
        } else if (key == "kv_blocks") {
            if (!parse_toml_i64(val, 1, std::numeric_limits<int>::max(), i64, err, lineno, key))
                return false;
            parsed.kv_blocks = static_cast<int>(i64);
        } else if (key == "api_key") {
            if (!parse_toml_string(val, parsed.api_key, err, lineno)) return false;
        } else {
            set_err(err, "line " + std::to_string(lineno) + ": unknown key '" + key + "'");
            return false;
        }
    }
    if (!saw_max_tokens) {
        parsed.max_tokens = std::min(2048, parsed.max_seq);
    }
    ensure_preset_api_key(parsed);
    if (!validate_serve_preset(parsed, err)) return false;
    out = std::move(parsed);
    return true;
}

std::string format_serve_command(const ServePreset& preset, const std::string& preset_path) {
    std::ostringstream oss;
    if (!preset_path.empty()) {
        oss << "navisalt serve --preset " << shell_quote(preset_path);
        return oss.str();
    }
    oss << "navisalt serve";
    if (!preset.model.empty()) oss << " --model " << shell_quote(preset.model);
    oss << " --host " << shell_quote(preset.host)
        << " --port " << preset.port
        << " --temp " << fmt_float(preset.temp)
        << " --top-p " << fmt_float(preset.top_p)
        << " --top-k " << preset.top_k
        << " --presence-penalty " << fmt_float(preset.presence_penalty)
        << " --max-seq " << preset.max_seq
        << " --max-tokens " << preset.max_tokens
        << " --reserve-mib " << preset.reserve_mib
        << " --threads " << preset.threads
        << " --max-slots " << preset.max_slots
        << " --max-queue " << preset.max_queue
        << " --kv-blocks " << preset.kv_blocks;
    if (preset.spec == "mtp") oss << " --mtp";
    else if (preset.spec == "sam-only") oss << " --sam-only";
    else oss << " --no-spec";
    if (preset.no_think) oss << " --no-think";
    if (preset.sieve) oss << " --sieve";
    if (!preset.api_key.empty()) oss << " --api-key '***'";
    return oss.str();
}

} // namespace navisalt
