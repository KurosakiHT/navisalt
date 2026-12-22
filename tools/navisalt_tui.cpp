#include "navisalt_tui.hpp"

#include "navisalt/hardware_probe.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <charconv>
#include <clocale>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifdef NAVISALT_HAS_NCURSES
#include <langinfo.h>
#include <ncurses.h>
#endif

namespace navisalt {

namespace {

std::string running_server_state_path() {
    return "/tmp/navisalt_running_" + std::to_string(::getuid()) + ".state";
}

bool is_navisalt_pid_alive(pid_t pid) {
    if (pid <= 1) return false;
    if (::kill(pid, 0) != 0 && errno != EPERM) return false;
    std::ifstream in("/proc/" + std::to_string(pid) + "/cmdline", std::ios::binary);
    if (!in) return false;
    std::string cmdline((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return cmdline.find("navisalt") != std::string::npos;
}

void save_running_server_state(const RunningServerInfo& info) {
    const std::string path = running_server_state_path();
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return;
    std::ostringstream oss;
    oss << "pid=" << info.pid << "\n"
        << "host=" << info.host << "\n"
        << "port=" << info.port << "\n"
        << "log_path=" << info.log_path << "\n"
        << "model=" << info.model << "\n"
        << "spec=" << info.spec << "\n"
        << "api_key=" << info.api_key << "\n";
    const std::string data = oss.str();
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        off += static_cast<size_t>(n);
    }
    ::close(fd);
}

void clear_running_server_state(pid_t expected_pid) {
    const std::string path = running_server_state_path();
    if (expected_pid > 0) {
        std::ifstream in(path);
        if (!in) return;
        std::string line;
        pid_t recorded = 0;
        while (std::getline(in, line)) {
            if (line.rfind("pid=", 0) == 0) {
                recorded = static_cast<pid_t>(std::atoi(line.c_str() + 4));
                break;
            }
        }
        if (recorded > 0 && recorded != expected_pid) return;
    }
    ::unlink(path.c_str());
}

} // namespace

bool detect_running_server(RunningServerInfo* out) {
    const std::string path = running_server_state_path();
    std::ifstream in(path);
    if (!in) return false;
    RunningServerInfo info;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq);
        const std::string v = line.substr(eq + 1);
        if (k == "pid") info.pid = std::atoi(v.c_str());
        else if (k == "host") info.host = v;
        else if (k == "port") info.port = std::atoi(v.c_str());
        else if (k == "log_path") info.log_path = v;
        else if (k == "model") info.model = v;
        else if (k == "spec") info.spec = v;
        else if (k == "api_key") info.api_key = v;
    }
    if (!is_navisalt_pid_alive(static_cast<pid_t>(info.pid))) {
        ::unlink(path.c_str());
        return false;
    }
    if (out) *out = std::move(info);
    return true;
}

#ifndef NAVISALT_HAS_NCURSES

TuiResult run_navisalt_tui(const ServePreset& initial, const std::string& initial_preset_path) {
    (void)initial_preset_path;
    std::cerr << "error: navisalt was built without ncurses support; use 'navisalt serve --preset <file>'\n";
    TuiResult res;
    res.action = TuiAction::QUIT;
    res.preset = initial;
    return res;
}

void run_navisalt_monitor(const std::string& self_exe, const ServePreset& preset,
                          const std::string& saved_path, const std::string& api_key) {
    (void)self_exe;
    (void)preset;
    (void)saved_path;
    (void)api_key;
    std::cerr << "error: navisalt was built without ncurses support\n";
}

void run_navisalt_monitor_attach(const RunningServerInfo& info) {
    (void)info;
    std::cerr << "error: navisalt was built without ncurses support\n";
}

#else

namespace {

namespace fs = std::filesystem;

enum FieldId {
    F_NAME = 0,
    F_MODEL,
    F_SPEC,
    F_TEMP,
    F_TOP_P,
    F_TOP_K,
    F_PRESENCE,
    F_MAX_SEQ,
    F_MAX_TOKENS,
    F_HOST,
    F_PORT,
    F_RESERVE_MIB,
    F_THREADS,
    F_NO_THINK,
    F_SIEVE,
    F_MAX_SLOTS,
    F_MAX_QUEUE,
    F_KV_BLOCKS,
    F_API_KEY,
    F_COUNT
};

enum EditorButton {
    BTN_SAVE = 0,
    BTN_SAVE_RUN,
    BTN_RESET,
    BTN_DISCARD,
    BTN_COUNT
};

constexpr int kColorHeader = 1;
constexpr int kColorLabel = 2;
constexpr int kColorSelected = 3;
constexpr int kColorPreview = 4;
constexpr int kColorStatusOk = 5;
constexpr int kColorStatusErr = 6;
constexpr int kColorHint = 7;

struct NcursesSession {
    bool active = false;
    bool use_color = false;

    NcursesSession() {
        std::setlocale(LC_ALL, "");
        std::setlocale(LC_NUMERIC, "C");
        if (!::initscr()) return;
        active = true;
        ::cbreak();
        ::noecho();
        ::keypad(stdscr, TRUE);
        ::curs_set(0);
        if (::has_colors()) {
            use_color = true;
            ::start_color();
            ::use_default_colors();
            ::init_pair(kColorHeader, COLOR_CYAN, -1);
            ::init_pair(kColorLabel, COLOR_WHITE, -1);
            ::init_pair(kColorSelected, COLOR_BLACK, COLOR_CYAN);
            ::init_pair(kColorPreview, COLOR_GREEN, -1);
            ::init_pair(kColorStatusOk, COLOR_GREEN, -1);
            ::init_pair(kColorStatusErr, COLOR_RED, -1);
            ::init_pair(kColorHint, COLOR_YELLOW, -1);
        }
    }

    ~NcursesSession() {
        if (active) {
            ::curs_set(1);
            ::endwin();
        }
    }

    NcursesSession(const NcursesSession&) = delete;
    NcursesSession& operator=(const NcursesSession&) = delete;
};

struct PresetEntry {
    std::string path;
    std::string stem;
    bool valid = false;
    ServePreset preset;
    std::string load_error;
};

std::string fmt_gib(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1)
        << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
    return oss.str();
}

std::string fmt_float2(float v) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(2) << v;
    return oss.str();
}

std::string clip_text(const std::string& text, int max_width) {
    if (max_width <= 0) return "";
    if (static_cast<int>(text.size()) <= max_width) return text;
    if (max_width <= 3) return text.substr(0, static_cast<size_t>(max_width));
    return text.substr(0, static_cast<size_t>(max_width - 3)) + "...";
}

bool parse_int_range(const std::string& text, int lo, int hi, int& out) {
    if (text.empty()) return false;
    int val = 0;
    const char* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, val);
    if (res.ec != std::errc{} || res.ptr != end || val < lo || val > hi) return false;
    out = val;
    return true;
}

bool parse_size_val(const std::string& text, size_t& out) {
    if (text.empty() || text[0] == '-') return false;
    uint64_t val = 0;
    const char* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, val);
    if (res.ec != std::errc{} || res.ptr != end ||
        val > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    out = static_cast<size_t>(val);
    return true;
}

bool parse_float_range(const std::string& text, float lo, bool lo_inclusive, float hi, float& out) {
    if (text.empty()) return false;
    float val = 0.0f;
    const char* end = text.data() + text.size();
    const auto res = std::from_chars(text.data(), end, val);
    if (res.ec != std::errc{} || res.ptr != end || !std::isfinite(val)) return false;
    const bool lo_ok = lo_inclusive ? (val >= lo) : (val > lo);
    if (!lo_ok || val > hi) return false;
    out = val;
    return true;
}

float cycle_float(const std::vector<float>& choices, float current, int dir) {
    if (choices.empty()) return current;
    int idx = -1;
    for (size_t i = 0; i < choices.size(); ++i) {
        if (std::fabs(choices[i] - current) < 1e-4f) {
            idx = static_cast<int>(i);
            break;
        }
    }
    if (idx < 0) return dir >= 0 ? choices.front() : choices.back();
    const int n = static_cast<int>(choices.size());
    return choices[static_cast<size_t>((idx + dir + n) % n)];
}

int cycle_int(const std::vector<int>& choices, int current, int dir) {
    if (choices.empty()) return current;
    auto it = std::find(choices.begin(), choices.end(), current);
    if (it == choices.end()) {
        return dir >= 0 ? choices.front() : choices.back();
    }
    const int n = static_cast<int>(choices.size());
    const int idx = static_cast<int>(it - choices.begin());
    return choices[static_cast<size_t>((idx + dir + n) % n)];
}

std::string field_label(int id) {
    switch (id) {
        case F_NAME: return "Preset Name";
        case F_MODEL: return "Model Directory";
        case F_SPEC: return "Speculation Mode";
        case F_TEMP: return "Temperature";
        case F_TOP_P: return "Top-P";
        case F_TOP_K: return "Top-K";
        case F_PRESENCE: return "Presence Penalty";
        case F_MAX_SEQ: return "Input Context (max_seq)";
        case F_MAX_TOKENS: return "Output Limit (max_tokens)";
        case F_HOST: return "Bind Host";
        case F_PORT: return "Bind Port";
        case F_RESERVE_MIB: return "VRAM Reserve (MiB)";
        case F_THREADS: return "CPU Threads";
        case F_NO_THINK: return "Thinking Mode";
        case F_SIEVE: return "LM-Head Sieve";
        case F_MAX_SLOTS: return "Max Slots";
        case F_MAX_QUEUE: return "Max Queue";
        case F_KV_BLOCKS: return "KV Blocks";
        case F_API_KEY: return "API Key";
        default: return "";
    }
}

std::string field_value(const ServePreset& p, int id) {
    switch (id) {
        case F_NAME: return p.name;
        case F_MODEL: return p.model.empty() ? "(none - placeholder mode)" : p.model;
        case F_SPEC: return p.spec;
        case F_TEMP: return fmt_float2(p.temp);
        case F_TOP_P: return fmt_float2(p.top_p);
        case F_TOP_K: return std::to_string(p.top_k);
        case F_PRESENCE: return fmt_float2(p.presence_penalty);
        case F_MAX_SEQ: return std::to_string(p.max_seq);
        case F_MAX_TOKENS: return std::to_string(p.max_tokens);
        case F_HOST: return p.host;
        case F_PORT: return std::to_string(p.port);
        case F_RESERVE_MIB: return std::to_string(p.reserve_mib);
        case F_THREADS: return std::to_string(p.threads);
        case F_NO_THINK: return p.no_think ? "disabled (--no-think)" : "enabled";
        case F_SIEVE: return p.sieve ? "on (--sieve)" : "off";
        case F_MAX_SLOTS: return std::to_string(p.max_slots);
        case F_MAX_QUEUE: return std::to_string(p.max_queue);
        case F_KV_BLOCKS: return std::to_string(p.kv_blocks);
        case F_API_KEY: return p.api_key.empty() ? "(none)" : "********";
        default: return "";
    }
}

std::string field_hint(int id) {
    switch (id) {
        case F_NAME: return "Enter: edit preset name (saved as <name>.toml)";
        case F_MODEL: return "Left/Right/Space: cycle ~/models/*  |  Enter: edit path";
        case F_SPEC: return "Left/Right/Space: cycle mtp / sam-only / none";
        case F_TEMP: return "Left/Right/Space: cycle 0.00..1.20  |  Enter: custom (0.0..2.0)";
        case F_TOP_P: return "Left/Right/Space: cycle 0.50..1.00  |  Enter: custom (0.01..1.00)";
        case F_TOP_K: return "Left/Right/Space: cycle 0..100  |  Enter: custom (>= 0)";
        case F_PRESENCE: return "Left/Right/Space: cycle 0.00..2.00  |  Enter: custom (0.0..2.0)";
        case F_MAX_SEQ: return "Left/Right: cycle 2048..262144  |  Enter: custom integer";
        case F_MAX_TOKENS: return "Left/Right: cycle 256..32768  |  Enter: custom (1..max_seq)";
        case F_HOST: return "Enter: edit bind IP (non-loopback auto-generates API key)";
        case F_PORT: return "Left/Right: -1/+1  |  Enter: custom port (0..65535)";
        case F_RESERVE_MIB: return "Left/Right: cycle 256..2048  |  Enter: custom MiB";
        case F_THREADS: return "Left/Right: -1/+1  |  Enter: custom threads (1..256)";
        case F_NO_THINK: return "Left/Right/Space/Enter: toggle thinking block";
        case F_SIEVE: return "Left/Right/Space/Enter: toggle 1-bit sign shortlist";
        case F_MAX_SLOTS: return "Left/Right: -1/+1  |  Enter: custom slot count";
        case F_MAX_QUEUE: return "Left/Right: -16/+16  |  Enter: custom queue length";
        case F_KV_BLOCKS: return "Left/Right: -64/+64  |  Enter: custom KV block count";
        case F_API_KEY: return "Enter: edit API key (auto-generated for non-loopback; chmod 0600)";
        default: return "";
    }
}

const char* button_label(int b) {
    switch (b) {
        case BTN_SAVE: return "Save";
        case BTN_SAVE_RUN: return "Save & Run";
        case BTN_RESET: return "Reset";
        case BTN_DISCARD: return "Discard";
        default: return "";
    }
}

std::string button_hint(int b) {
    switch (b) {
        case BTN_SAVE: return "Save preset to .toml and return to presets menu";
        case BTN_SAVE_RUN: return "Save preset to .toml and start navisalt serve now";
        case BTN_RESET: return "Revert all fields to the values loaded into this editor";
        case BTN_DISCARD: return "Discard unsaved changes and return to presets menu";
        default: return "";
    }
}

void draw_hline(int row, int cols) {
    if (cols <= 0) return;
    mvhline(row, 0, ACS_HLINE, cols);
}

void draw_header(const HardwareInfo& hw, const std::string& title, int cols, bool use_color) {
    if (use_color) ::attron(COLOR_PAIR(kColorHeader) | A_BOLD);
    ::mvprintw(0, 1, "%s", clip_text(title, cols - 2).c_str());
    if (use_color) ::attroff(COLOR_PAIR(kColorHeader) | A_BOLD);

    std::ostringstream hw_line;
    hw_line << "CPU: " << hw.cpu.physical_cores << "C/" << hw.cpu.logical_cores << "T";
    hw_line << "  |  RAM: " << fmt_gib(hw.cpu.ram_total_kb * 1024ull);
    if (hw.gpu.available) {
        hw_line << "  |  GPU: " << hw.gpu.device_name
                << " (" << fmt_gib(hw.gpu.device_local_bytes) << ")";
    } else {
        hw_line << "  |  GPU: unavailable";
    }
    ::mvprintw(1, 1, "%s", clip_text(hw_line.str(), cols - 2).c_str());
    draw_hline(2, cols);
}

std::vector<PresetEntry> load_preset_entries() {
    std::vector<PresetEntry> entries;
    for (const std::string& path : list_preset_files()) {
        PresetEntry e;
        e.path = path;
        e.stem = fs::path(path).stem().string();
        e.valid = load_serve_preset(path, e.preset, &e.load_error);
        entries.push_back(std::move(e));
    }
    return entries;
}

bool confirm_delete_modal(const std::string& name, bool use_color) {
    int rows = 0;
    int cols = 0;
    getmaxyx(stdscr, rows, cols);
    const int win_w = std::max(36, std::min(cols - 4, 56));
    const int win_h = 7;
    const int win_y = std::max(0, (rows - win_h) / 2);
    const int win_x = std::max(0, (cols - win_w) / 2);

    WINDOW* win = ::newwin(win_h, win_w, win_y, win_x);
    if (!win) return false;
    ::keypad(win, TRUE);

    int sel = 0; // 0 = Cancel, 1 = Delete
    bool confirmed = false;
    for (;;) {
        ::werase(win);
        ::box(win, 0, 0);
        if (use_color) ::wattron(win, COLOR_PAIR(kColorStatusErr) | A_BOLD);
        ::mvwprintw(win, 0, 2, " Delete Preset ");
        if (use_color) ::wattroff(win, COLOR_PAIR(kColorStatusErr) | A_BOLD);

        ::mvwprintw(win, 2, 2, "%s",
                    clip_text("Delete preset '" + name + "'?", win_w - 4).c_str());

        const int cx = win_w / 2 - 12;
        if (sel == 0) {
            if (use_color) ::wattron(win, COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::wattron(win, A_REVERSE);
        }
        ::mvwprintw(win, 4, cx, " [ Cancel ] ");
        if (sel == 0) {
            if (use_color) ::wattroff(win, COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::wattroff(win, A_REVERSE);
        }

        if (sel == 1) {
            if (use_color) ::wattron(win, COLOR_PAIR(kColorStatusErr) | A_REVERSE | A_BOLD);
            else ::wattron(win, A_REVERSE);
        }
        ::mvwprintw(win, 4, cx + 14, " [ Delete ] ");
        if (sel == 1) {
            if (use_color) ::wattroff(win, COLOR_PAIR(kColorStatusErr) | A_REVERSE | A_BOLD);
            else ::wattroff(win, A_REVERSE);
        }

        ::wrefresh(win);
        const int ch = ::wgetch(win);
        if (ch == KEY_LEFT || ch == 'h' || ch == KEY_RIGHT || ch == 'l' || ch == '\t') {
            sel = 1 - sel;
        } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == ' ') {
            confirmed = (sel == 1);
            break;
        } else if (ch == 27) {
            confirmed = false;
            break;
        }
    }

    ::delwin(win);
    return confirmed;
}

int preset_action_menu_modal(const std::string& name, bool use_color) {
    static const std::array<const char*, 4> kActions = {
        "Run with Preset",
        "Edit Preset",
        "Delete Preset",
        "Back"
    };
    int rows = 0;
    int cols = 0;
    getmaxyx(stdscr, rows, cols);
    const int win_w = std::max(32, std::min(cols - 4, 42));
    const int win_h = static_cast<int>(kActions.size()) + 4;
    const int win_y = std::max(0, (rows - win_h) / 2);
    const int win_x = std::max(0, (cols - win_w) / 2);

    WINDOW* win = ::newwin(win_h, win_w, win_y, win_x);
    if (!win) return 3;
    ::keypad(win, TRUE);

    int sel = 0;
    int chosen = 3;
    for (;;) {
        ::werase(win);
        ::box(win, 0, 0);
        if (use_color) ::wattron(win, COLOR_PAIR(kColorHeader) | A_BOLD);
        ::mvwprintw(win, 0, 2, " %s ", clip_text(name, win_w - 6).c_str());
        if (use_color) ::wattroff(win, COLOR_PAIR(kColorHeader) | A_BOLD);

        for (int i = 0; i < static_cast<int>(kActions.size()); ++i) {
            if (i == sel) {
                if (use_color) {
                    if (i == 2) ::wattron(win, COLOR_PAIR(kColorStatusErr) | A_REVERSE | A_BOLD);
                    else ::wattron(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                } else {
                    ::wattron(win, A_REVERSE);
                }
            }
            ::mvwprintw(win, 2 + i, 2, "%-*s", win_w - 4, kActions[static_cast<size_t>(i)]);
            if (i == sel) {
                if (use_color) {
                    if (i == 2) ::wattroff(win, COLOR_PAIR(kColorStatusErr) | A_REVERSE | A_BOLD);
                    else ::wattroff(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                } else {
                    ::wattroff(win, A_REVERSE);
                }
            }
        }
        ::wrefresh(win);

        const int ch = ::wgetch(win);
        if (ch == KEY_UP || ch == 'k') {
            sel = (sel - 1 + static_cast<int>(kActions.size())) % static_cast<int>(kActions.size());
        } else if (ch == KEY_DOWN || ch == 'j') {
            sel = (sel + 1) % static_cast<int>(kActions.size());
        } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == ' ') {
            chosen = sel;
            break;
        } else if (ch == 27) {
            chosen = 3;
            break;
        }
    }

    ::delwin(win);
    return chosen;
}

void cycle_field(ServePreset& p, int id, int dir, const std::vector<std::string>& models) {
    static const std::array<const char*, 3> kSpecs = {"mtp", "sam-only", "none"};
    static const std::vector<float> kTemps = {0.0f, 0.2f, 0.4f, 0.6f, 0.7f, 0.8f, 1.0f, 1.2f};
    static const std::vector<float> kTopPs = {0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 1.00f};
    static const std::vector<float> kPresence = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f};
    static const std::vector<int> kTopKs = {0, 10, 20, 40, 50, 80, 100};
    static const std::vector<int> kContexts = {2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144};
    static const std::vector<int> kMaxTokens = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    static const std::vector<int> kReserves = {256, 512, 768, 1024, 2048};

    switch (id) {
        case F_MODEL: {
            if (models.empty()) break;
            const std::string cur = expand_user_path(p.model);
            int idx = -1;
            for (size_t i = 0; i < models.size(); ++i) {
                if (models[i] == cur) {
                    idx = static_cast<int>(i);
                    break;
                }
            }
            const int n = static_cast<int>(models.size());
            if (idx < 0) idx = (dir >= 0) ? 0 : (n - 1);
            else idx = (idx + dir + n) % n;
            p.model = models[static_cast<size_t>(idx)];
            break;
        }
        case F_SPEC: {
            int idx = 0;
            for (int i = 0; i < 3; ++i) {
                if (p.spec == kSpecs[static_cast<size_t>(i)]) {
                    idx = i;
                    break;
                }
            }
            p.spec = kSpecs[static_cast<size_t>((idx + dir + 3) % 3)];
            break;
        }
        case F_TEMP:
            p.temp = cycle_float(kTemps, p.temp, dir);
            break;
        case F_TOP_P:
            p.top_p = cycle_float(kTopPs, p.top_p, dir);
            break;
        case F_TOP_K:
            p.top_k = cycle_int(kTopKs, p.top_k, dir);
            break;
        case F_PRESENCE:
            p.presence_penalty = cycle_float(kPresence, p.presence_penalty, dir);
            break;
        case F_MAX_SEQ:
            p.max_seq = cycle_int(kContexts, p.max_seq, dir);
            if (p.max_tokens > p.max_seq) p.max_tokens = p.max_seq;
            break;
        case F_MAX_TOKENS: {
            std::vector<int> choices;
            for (int v : kMaxTokens) {
                if (v <= p.max_seq) choices.push_back(v);
            }
            if (choices.empty()) choices.push_back(p.max_seq);
            p.max_tokens = cycle_int(choices, p.max_tokens, dir);
            break;
        }
        case F_PORT:
            p.port = std::clamp(p.port + dir, 0, 65535);
            break;
        case F_RESERVE_MIB:
            p.reserve_mib = cycle_int(kReserves, p.reserve_mib, dir);
            break;
        case F_THREADS:
            p.threads = std::clamp(p.threads + dir, 1, 256);
            break;
        case F_NO_THINK:
            p.no_think = !p.no_think;
            break;
        case F_SIEVE:
            p.sieve = !p.sieve;
            break;
        case F_MAX_SLOTS:
            p.max_slots = std::max(1, p.max_slots + dir);
            break;
        case F_MAX_QUEUE: {
            const int delta = dir * 16;
            if (delta < 0 && p.max_queue < static_cast<size_t>(-delta)) p.max_queue = 0;
            else p.max_queue += static_cast<size_t>(delta);
            break;
        }
        case F_KV_BLOCKS:
            p.kv_blocks = std::max(1, p.kv_blocks + dir * 64);
            break;
        default:
            break;
    }
}

void apply_field_value(ServePreset& p, int id, const std::string& input,
                       std::string& status, bool& status_err) {
    status_err = false;
    int ival = 0;
    size_t sval = 0;
    switch (id) {
        case F_NAME:
            if (input.empty()) {
                status = "Preset name cannot be empty";
                status_err = true;
            } else {
                p.name = input;
                status = "Preset name updated";
            }
            break;
        case F_MODEL:
            p.model = input;
            status = input.empty() ? "Model cleared (placeholder mode)" : "Model path updated";
            break;
        case F_HOST:
            if (input.empty()) {
                status = "Host cannot be empty";
                status_err = true;
            } else {
                p.host = input;
                if (ensure_preset_api_key(p)) {
                    status = "Host updated — auto-generated API key: " + p.api_key;
                } else {
                    status = "Bind host updated";
                }
            }
            break;
        case F_PORT:
            if (parse_int_range(input, 0, 65535, ival)) {
                p.port = ival;
                status = "Port updated";
            } else {
                status = "Invalid port (expected 0..65535)";
                status_err = true;
            }
            break;
        case F_TEMP: {
            float fval = 0.0f;
            if (parse_float_range(input, 0.0f, true, 2.0f, fval)) {
                p.temp = fval;
                status = "Temperature updated";
            } else {
                status = "Invalid temperature (expected 0.0..2.0)";
                status_err = true;
            }
            break;
        }
        case F_TOP_P: {
            float fval = 0.0f;
            if (parse_float_range(input, 0.0f, false, 1.0f, fval)) {
                p.top_p = fval;
                status = "Top-P updated";
            } else {
                status = "Invalid top_p (expected (0.0, 1.0])";
                status_err = true;
            }
            break;
        }
        case F_TOP_K:
            if (parse_int_range(input, 0, std::numeric_limits<int>::max(), ival)) {
                p.top_k = ival;
                status = "Top-K updated";
            } else {
                status = "Invalid top_k (expected >= 0)";
                status_err = true;
            }
            break;
        case F_PRESENCE: {
            float fval = 0.0f;
            if (parse_float_range(input, 0.0f, true, 2.0f, fval)) {
                p.presence_penalty = fval;
                status = "Presence penalty updated";
            } else {
                status = "Invalid presence_penalty (expected 0.0..2.0)";
                status_err = true;
            }
            break;
        }
        case F_MAX_SEQ:
            if (parse_int_range(input, 1, std::numeric_limits<int>::max(), ival)) {
                p.max_seq = ival;
                if (p.max_tokens > p.max_seq) {
                    p.max_tokens = p.max_seq;
                    status = "Input context updated (max_tokens clamped to " +
                             std::to_string(p.max_tokens) + ")";
                } else {
                    status = "Input context updated";
                }
            } else {
                status = "Invalid max_seq (expected >= 1)";
                status_err = true;
            }
            break;
        case F_MAX_TOKENS:
            if (parse_int_range(input, 1, p.max_seq, ival)) {
                p.max_tokens = ival;
                status = "Output limit updated";
            } else {
                status = "Invalid max_tokens (expected 1.." + std::to_string(p.max_seq) + ")";
                status_err = true;
            }
            break;
        case F_RESERVE_MIB:
            if (parse_int_range(input, 0, std::numeric_limits<int>::max(), ival)) {
                p.reserve_mib = ival;
                status = "VRAM reserve updated";
            } else {
                status = "Invalid reserve_mib (expected >= 0)";
                status_err = true;
            }
            break;
        case F_THREADS:
            if (parse_int_range(input, 1, 256, ival)) {
                p.threads = ival;
                status = "CPU threads updated";
            } else {
                status = "Invalid threads (expected 1..256)";
                status_err = true;
            }
            break;
        case F_MAX_SLOTS:
            if (parse_int_range(input, 1, std::numeric_limits<int>::max(), ival)) {
                p.max_slots = ival;
                status = "Max slots updated";
            } else {
                status = "Invalid max_slots (expected >= 1)";
                status_err = true;
            }
            break;
        case F_MAX_QUEUE:
            if (parse_size_val(input, sval)) {
                p.max_queue = sval;
                status = "Max queue updated";
            } else {
                status = "Invalid max_queue (expected >= 0)";
                status_err = true;
            }
            break;
        case F_KV_BLOCKS:
            if (parse_int_range(input, 1, std::numeric_limits<int>::max(), ival)) {
                p.kv_blocks = ival;
                status = "KV blocks updated";
            } else {
                status = "Invalid kv_blocks (expected >= 1)";
                status_err = true;
            }
            break;
        case F_API_KEY:
            if (input.empty() && !is_loopback_host(p.host)) {
                p.api_key = generate_api_key();
                status = "Non-loopback requires key — generated: " + p.api_key;
            } else {
                p.api_key = input;
                status = input.empty() ? "API key cleared" : "API key set (will save chmod 0600)";
            }
            break;
        default:
            break;
    }
}

enum class EditorExit {
    BACK_SAVED,
    BACK_DISCARDED,
    RUN_SERVER
};

EditorExit run_preset_editor(const HardwareInfo& hw, const std::vector<std::string>& models,
                             bool is_new, ServePreset& preset, std::string& active_path,
                             bool use_color, std::string& out_status, bool& out_err) {
    const ServePreset snapshot = preset;
    std::string status = is_new ? "Create new preset — edit fields or use buttons below"
                                : "Editing preset — use [ Save ], [ Save & Run ], [ Reset ], or [ Discard ]";
    bool status_err = false;
    int selected = 0;
    int scroll = 0;
    bool focus_buttons = false;
    int btn_sel = BTN_SAVE;
    bool inline_editing = false;
    std::string edit_buf;

    for (;;) {
        int rows = 0;
        int cols = 0;
        getmaxyx(stdscr, rows, cols);
        ::erase();

        const std::string title =
            is_new ? "navisalt — Create New Preset" : ("navisalt — Edit Preset: " + preset.name);
        draw_header(hw, title, cols, use_color);

        const int footer_rows = 7;
        const int list_top = 3;
        const int list_height = std::max(1, rows - list_top - footer_rows);
        if (selected < scroll) scroll = selected;
        if (selected >= scroll + list_height) scroll = selected - list_height + 1;

        const int label_w = 22;
        const int val_x = label_w + 3;
        const int val_w = std::max(8, cols - val_x - 2);
        int cursor_y = -1;
        int cursor_x = -1;

        for (int i = 0; i < list_height && (scroll + i) < F_COUNT; ++i) {
            const int id = scroll + i;
            const int y = list_top + i;
            const bool is_sel = (!focus_buttons && id == selected);
            if (is_sel && inline_editing) {
                if (use_color) ::attron(COLOR_PAIR(kColorSelected) | A_BOLD);
                else ::attron(A_REVERSE | A_BOLD);
                ::mvprintw(y, 2, "%-*s", label_w, clip_text(field_label(id), label_w).c_str());
                if (use_color) ::attroff(COLOR_PAIR(kColorSelected) | A_BOLD);
                else ::attroff(A_REVERSE | A_BOLD);

                const std::string shown =
                    (id == F_API_KEY) ? std::string(edit_buf.size(), '*') : edit_buf;
                const int skip = static_cast<int>(shown.size()) >= val_w
                                     ? static_cast<int>(shown.size()) - val_w + 1
                                     : 0;
                const std::string vis = shown.substr(static_cast<size_t>(skip));
                ::attron(A_UNDERLINE);
                mvhline(y, val_x, ' ', val_w);
                ::mvprintw(y, val_x, "%s", vis.c_str());
                ::attroff(A_UNDERLINE);
                cursor_y = y;
                cursor_x = std::min(val_x + static_cast<int>(vis.size()), cols - 1);
            } else if (is_sel) {
                if (use_color) ::attron(COLOR_PAIR(kColorSelected) | A_BOLD);
                else ::attron(A_REVERSE);
                mvhline(y, 1, ' ', std::max(1, cols - 2));
                ::mvprintw(y, 2, "%-*s %s", label_w,
                           clip_text(field_label(id), label_w).c_str(),
                           clip_text(field_value(preset, id), val_w).c_str());
                if (use_color) ::attroff(COLOR_PAIR(kColorSelected) | A_BOLD);
                else ::attroff(A_REVERSE);
            } else {
                if (use_color) ::attron(COLOR_PAIR(kColorLabel));
                ::mvprintw(y, 2, "%-*s", label_w, clip_text(field_label(id), label_w).c_str());
                if (use_color) ::attroff(COLOR_PAIR(kColorLabel));
                ::mvprintw(y, val_x, "%s", clip_text(field_value(preset, id), val_w).c_str());
            }
        }

        const int sep_y = std::max(list_top + 1, rows - footer_rows);
        draw_hline(sep_y, cols);

        // Action button row
        if (sep_y + 1 < rows) {
            int bx = 2;
            for (int b = 0; b < BTN_COUNT; ++b) {
                const bool active = (focus_buttons && b == btn_sel);
                const std::string lbl = std::string(" [ ") + button_label(b) + " ] ";
                if (active) {
                    if (use_color) ::attron(COLOR_PAIR(kColorSelected) | A_BOLD);
                    else ::attron(A_REVERSE | A_BOLD);
                } else {
                    ::attron(A_BOLD);
                }
                if (bx + static_cast<int>(lbl.size()) < cols) {
                    ::mvprintw(sep_y + 1, bx, "%s", lbl.c_str());
                }
                if (active) {
                    if (use_color) ::attroff(COLOR_PAIR(kColorSelected) | A_BOLD);
                    else ::attroff(A_REVERSE | A_BOLD);
                } else {
                    ::attroff(A_BOLD);
                }
                bx += static_cast<int>(lbl.size()) + 2;
            }
        }
        draw_hline(sep_y + 2, cols);

        if (sep_y + 3 < rows) {
            if (use_color) ::attron(COLOR_PAIR(kColorHint));
            const std::string hint = focus_buttons ? button_hint(btn_sel) : field_hint(selected);
            ::mvprintw(sep_y + 3, 1, "%s", clip_text(hint, cols - 2).c_str());
            if (use_color) ::attroff(COLOR_PAIR(kColorHint));
        }
        const std::string target_path =
            active_path.empty() ? resolve_preset_path(preset.name) : active_path;
        if (sep_y + 4 < rows) {
            if (use_color) ::attron(COLOR_PAIR(kColorPreview));
            ::mvprintw(sep_y + 4, 1, "%s",
                       clip_text("Preset: " + format_serve_command(preset, target_path), cols - 2)
                           .c_str());
            if (use_color) ::attroff(COLOR_PAIR(kColorPreview));
        }
        if (sep_y + 5 < rows) {
            if (use_color) ::attron(COLOR_PAIR(status_err ? kColorStatusErr : kColorStatusOk));
            ::mvprintw(sep_y + 5, 1, "%s", clip_text(status, cols - 2).c_str());
            if (use_color) ::attroff(COLOR_PAIR(status_err ? kColorStatusErr : kColorStatusOk));
        }
        if (sep_y + 6 < rows) {
            ::attron(A_BOLD);
            const char* nav = inline_editing
                ? "[Type] Edit inline   [Backspace] Delete   [Ctrl+U] Clear   [Enter] Confirm   [Esc] Cancel"
                : "[Up/Down] Move   [Left/Right/Space] Change   [Enter] Edit / Select   [Tab] Buttons";
            ::mvprintw(sep_y + 6, 1, "%s", clip_text(nav, cols - 2).c_str());
            ::attroff(A_BOLD);
        }

        if (inline_editing && cursor_y >= 0 && cursor_x >= 0) {
            ::move(cursor_y, cursor_x);
        }
        ::refresh();

        const int ch = ::getch();
        if (ch == KEY_RESIZE) continue;
        if (inline_editing) {
            if (ch == '\n' || ch == '\r' || ch == KEY_ENTER) {
                const std::string prev_name = preset.name;
                apply_field_value(preset, selected, edit_buf, status, status_err);
                if (preset.name != prev_name) active_path.clear();
                inline_editing = false;
                ::curs_set(0);
            } else if (ch == 27) {
                inline_editing = false;
                ::curs_set(0);
                status = "Edit cancelled";
                status_err = false;
            } else if (ch == 21) {
                edit_buf.clear();
            } else if (ch == KEY_BACKSPACE || ch == 127 || ch == 8) {
                if (!edit_buf.empty()) edit_buf.pop_back();
            } else if (ch >= 32 && ch <= 126) {
                edit_buf.push_back(static_cast<char>(ch));
            }
            continue;
        }
        if (ch == '\t') {
            focus_buttons = !focus_buttons;
            continue;
        }
        if (focus_buttons) {
            if (ch == KEY_UP || ch == 'k') {
                focus_buttons = false;
                selected = F_COUNT - 1;
            } else if (ch == KEY_DOWN || ch == 'j') {
                focus_buttons = false;
                selected = 0;
            } else if (ch == KEY_LEFT || ch == 'h') {
                btn_sel = (btn_sel - 1 + BTN_COUNT) % BTN_COUNT;
            } else if (ch == KEY_RIGHT || ch == 'l') {
                btn_sel = (btn_sel + 1) % BTN_COUNT;
            } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == ' ') {
                if (btn_sel == BTN_SAVE || btn_sel == BTN_SAVE_RUN) {
                    const bool gen = ensure_preset_api_key(preset);
                    const std::string save_path =
                        active_path.empty() ? resolve_preset_path(preset.name) : active_path;
                    std::string err;
                    if (save_serve_preset(save_path, preset, &err)) {
                        active_path = save_path;
                        out_status = gen ? ("Saved preset '" + preset.name + "' (auto-generated API key)")
                                         : ("Saved preset '" + preset.name + "'");
                        out_err = false;
                        return btn_sel == BTN_SAVE_RUN ? EditorExit::RUN_SERVER
                                                       : EditorExit::BACK_SAVED;
                    }
                    status = "Save failed: " + err;
                    status_err = true;
                } else if (btn_sel == BTN_RESET) {
                    preset = snapshot;
                    status = "Values reset";
                    status_err = false;
                } else if (btn_sel == BTN_DISCARD) {
                    out_status = "Changes discarded";
                    out_err = false;
                    return EditorExit::BACK_DISCARDED;
                }
            }
            continue;
        }

        if (ch == KEY_UP || ch == 'k') {
            if (selected == 0) focus_buttons = true;
            else --selected;
        } else if (ch == KEY_DOWN || ch == 'j') {
            if (selected + 1 >= F_COUNT) focus_buttons = true;
            else ++selected;
        } else if (ch == KEY_LEFT || ch == 'h') {
            cycle_field(preset, selected, -1, models);
            status.clear();
            status_err = false;
        } else if (ch == KEY_RIGHT || ch == ' ') {
            cycle_field(preset, selected, 1, models);
            status.clear();
            status_err = false;
        } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == 'e') {
            if (selected == F_NO_THINK || selected == F_SIEVE || selected == F_SPEC) {
                cycle_field(preset, selected, 1, models);
                status.clear();
                status_err = false;
            } else {
                const std::string cur =
                    (selected == F_API_KEY) ? preset.api_key : field_value(preset, selected);
                edit_buf = (selected == F_MODEL && preset.model.empty()) ? "" : cur;
                inline_editing = true;
                status = "Editing " + field_label(selected) + " inline";
                status_err = false;
                ::curs_set(1);
            }
        }
    }
}

void draw_home_preview(const std::vector<PresetEntry>& entries, int sel, int top, int x, int w,
                       int h, bool use_color) {
    if (w < 16 || h < 3) return;
    for (int y = top; y < top + h; ++y) {
        mvaddch(y, x - 2, ACS_VLINE);
    }
    const int n = static_cast<int>(entries.size());
    int y = top;
    if (sel < n) {
        const PresetEntry& e = entries[static_cast<size_t>(sel)];
        if (use_color) ::attron(COLOR_PAIR(kColorHeader) | A_BOLD);
        ::mvprintw(y++, x, "%s", clip_text(e.stem, w).c_str());
        if (use_color) ::attroff(COLOR_PAIR(kColorHeader) | A_BOLD);
        ++y;
        if (!e.valid) {
            if (use_color) ::attron(COLOR_PAIR(kColorStatusErr));
            ::mvprintw(y++, x, "%s", clip_text("Invalid preset: " + e.load_error, w).c_str());
            if (use_color) ::attroff(COLOR_PAIR(kColorStatusErr));
            return;
        }
        const ServePreset& p = e.preset;
        const std::vector<std::string> rows = {
            "Model:    " + (p.model.empty() ? "(none)" : p.model),
            "Spec:     " + p.spec,
            "Sampling: temp=" + fmt_float2(p.temp) + "  top_p=" + fmt_float2(p.top_p) +
                "  top_k=" + std::to_string(p.top_k),
            "Context:  " + std::to_string(p.max_seq),
            "Output:   " + std::to_string(p.max_tokens),
            "Bind:     " + p.host + ":" + std::to_string(p.port),
            "VRAM res: " + std::to_string(p.reserve_mib) + " MiB",
            "Threads:  " + std::to_string(p.threads),
            "Thinking: " + std::string(p.no_think ? "disabled" : "enabled"),
            "Sieve:    " + std::string(p.sieve ? "on" : "off"),
            "Slots:    " + std::to_string(p.max_slots) + "  queue=" + std::to_string(p.max_queue) +
                "  kv=" + std::to_string(p.kv_blocks),
            "API key:  " + std::string(p.api_key.empty() ? "none" : "set")
        };
        for (const std::string& line : rows) {
            if (y >= top + h) break;
            ::mvprintw(y++, x, "%s", clip_text(line, w).c_str());
        }
    } else if (sel == n) {
        if (use_color) ::attron(COLOR_PAIR(kColorHeader) | A_BOLD);
        ::mvprintw(y++, x, "Create New Preset");
        if (use_color) ::attroff(COLOR_PAIR(kColorHeader) | A_BOLD);
        ++y;
        ::mvprintw(y++, x, "%s", clip_text("Open the preset editor to configure", w).c_str());
        ::mvprintw(y++, x, "%s", clip_text("model, speculation, sampling, and server", w).c_str());
        ::mvprintw(y++, x, "%s", clip_text("settings and save as a .toml preset.", w).c_str());
    } else {
        if (use_color) ::attron(COLOR_PAIR(kColorHeader) | A_BOLD);
        ::mvprintw(y++, x, "Quit");
        if (use_color) ::attroff(COLOR_PAIR(kColorHeader) | A_BOLD);
        ++y;
        ::mvprintw(y++, x, "%s", clip_text("Exit navisalt without starting the server.", w).c_str());
    }
}

} // namespace

TuiResult run_navisalt_tui(const ServePreset& initial, const std::string& initial_preset_path) {
    TuiResult result;
    result.preset = initial;
    if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) {
        std::cerr << "error: 'navisalt tui' requires an interactive terminal (TTY)\n";
        return result;
    }

    const HardwareInfo hw = probe_hardware();
    const std::vector<std::string> models = discover_model_dirs();
    std::string status = "Select a preset or choose [ + Create New Preset ]";
    bool status_err = false;

    NcursesSession session;
    if (!session.active) {
        std::cerr << "error: failed to initialize ncurses terminal\n";
        return result;
    }

    // If --preset was passed explicitly, open straight into the editor;
    // pressing Discard returns to the Home preset list.
    if (!initial_preset_path.empty()) {
        std::string active_path = initial_preset_path;
        std::error_code ec;
        const bool is_new = !fs::exists(active_path, ec);
        ServePreset editing = initial;
        const EditorExit ex = run_preset_editor(hw, models, is_new, editing, active_path,
                                                session.use_color, status, status_err);
        if (ex == EditorExit::RUN_SERVER) {
            result.preset = std::move(editing);
            result.saved_path = active_path;
            result.action = TuiAction::RUN_SERVER;
            return result;
        }
    }

    std::vector<PresetEntry> entries = load_preset_entries();
    int sel = 0;
    int scroll = 0;

    for (;;) {
        const int n_presets = static_cast<int>(entries.size());
        const int total_items = n_presets + 2; // + Create New Preset, + Quit
        sel = std::clamp(sel, 0, total_items - 1);

        int rows = 0;
        int cols = 0;
        getmaxyx(stdscr, rows, cols);
        ::erase();

        draw_header(hw, "navisalt — Server Presets", cols, session.use_color);

        const int footer_rows = 3;
        const int body_top = 3;
        const int body_h = std::max(3, rows - body_top - footer_rows);
        const bool split = (cols >= 74);
        const int left_w = split ? 30 : std::max(20, cols - 4);

        const int max_list_rows = std::max(1, body_h - 4);
        if (sel < n_presets) {
            if (sel < scroll) scroll = sel;
            if (sel >= scroll + max_list_rows) scroll = sel - max_list_rows + 1;
        }

        int y = body_top;
        if (n_presets == 0) {
            if (session.use_color) ::attron(COLOR_PAIR(kColorHint));
            ::mvprintw(y++, 2, "%s", clip_text("(no saved presets yet)", left_w).c_str());
            if (session.use_color) ::attroff(COLOR_PAIR(kColorHint));
        } else {
            for (int i = 0; i < max_list_rows && (scroll + i) < n_presets; ++i) {
                const int idx = scroll + i;
                const bool is_sel = (sel == idx);
                if (is_sel) {
                    if (session.use_color) ::attron(COLOR_PAIR(kColorSelected) | A_BOLD);
                    else ::attron(A_REVERSE | A_BOLD);
                }
                std::string label = entries[static_cast<size_t>(idx)].stem;
                if (!entries[static_cast<size_t>(idx)].valid) label += " (!)";
                ::mvprintw(y, 2, "%-*s", left_w, clip_text(label, left_w).c_str());
                if (is_sel) {
                    if (session.use_color) ::attroff(COLOR_PAIR(kColorSelected) | A_BOLD);
                    else ::attroff(A_REVERSE | A_BOLD);
                }
                ++y;
            }
        }

        const int act_y = std::min(body_top + body_h - 2, y + 1);
        mvhline(act_y - 1, 2, ACS_HLINE, left_w);

        const bool create_sel = (sel == n_presets);
        if (create_sel) {
            if (session.use_color) ::attron(COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::attron(A_REVERSE | A_BOLD);
        }
        ::mvprintw(act_y, 2, "%-*s", left_w, clip_text("[ + Create New Preset ]", left_w).c_str());
        if (create_sel) {
            if (session.use_color) ::attroff(COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::attroff(A_REVERSE | A_BOLD);
        }

        const bool quit_sel = (sel == n_presets + 1);
        if (quit_sel) {
            if (session.use_color) ::attron(COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::attron(A_REVERSE | A_BOLD);
        }
        ::mvprintw(act_y + 1, 2, "%-*s", left_w, clip_text("[ Quit ]", left_w).c_str());
        if (quit_sel) {
            if (session.use_color) ::attroff(COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::attroff(A_REVERSE | A_BOLD);
        }

        if (split) {
            const int px = left_w + 5;
            const int pw = cols - px - 2;
            draw_home_preview(entries, sel, body_top, px, pw, body_h, session.use_color);
        }

        const int sep_y = std::max(body_top + 1, rows - footer_rows);
        draw_hline(sep_y, cols);
        if (sep_y + 1 < rows) {
            if (session.use_color) ::attron(COLOR_PAIR(status_err ? kColorStatusErr : kColorStatusOk));
            ::mvprintw(sep_y + 1, 1, "%s", clip_text(status, cols - 2).c_str());
            if (session.use_color) ::attroff(COLOR_PAIR(status_err ? kColorStatusErr : kColorStatusOk));
        }
        if (sep_y + 2 < rows) {
            ::attron(A_BOLD);
            ::mvprintw(sep_y + 2, 1, "%s",
                       clip_text("[Up/Down] Move   [Enter] Select   [q] Quit", cols - 2).c_str());
            ::attroff(A_BOLD);
        }

        ::refresh();

        const int ch = ::getch();
        if (ch == KEY_RESIZE) continue;
        if (ch == KEY_UP || ch == 'k') {
            sel = (sel - 1 + total_items) % total_items;
        } else if (ch == KEY_DOWN || ch == 'j') {
            sel = (sel + 1) % total_items;
        } else if (ch == 'q') {
            result.action = TuiAction::QUIT;
            break;
        } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == ' ') {
            if (sel == n_presets) {
                ServePreset fresh = initial;
                std::string active_path;
                const EditorExit ex = run_preset_editor(hw, models, true, fresh, active_path,
                                                        session.use_color, status, status_err);
                if (ex == EditorExit::RUN_SERVER) {
                    result.preset = std::move(fresh);
                    result.saved_path = active_path;
                    result.action = TuiAction::RUN_SERVER;
                    break;
                }
                entries = load_preset_entries();
            } else if (sel == n_presets + 1) {
                result.action = TuiAction::QUIT;
                break;
            } else {
                const PresetEntry entry = entries[static_cast<size_t>(sel)];
                for (;;) {
                    const int act = preset_action_menu_modal(entry.stem, session.use_color);
                    if (act == 0) {
                        // Run with Preset
                        if (!entry.valid) {
                            status = "Cannot run invalid preset: " + entry.load_error;
                            status_err = true;
                            break;
                        }
                        result.preset = entry.preset;
                        ensure_preset_api_key(result.preset);
                        result.saved_path = entry.path;
                        result.action = TuiAction::RUN_SERVER;
                        return result;
                    } else if (act == 1) {
                        // Edit Preset
                        ServePreset editing = entry.valid ? entry.preset : initial;
                        std::string active_path = entry.path;
                        const EditorExit ex = run_preset_editor(hw, models, false, editing,
                                                                active_path, session.use_color,
                                                                status, status_err);
                        if (ex == EditorExit::RUN_SERVER) {
                            result.preset = std::move(editing);
                            result.saved_path = active_path;
                            result.action = TuiAction::RUN_SERVER;
                            return result;
                        }
                        entries = load_preset_entries();
                        break;
                    } else if (act == 2) {
                        // Delete Preset
                        if (confirm_delete_modal(entry.stem, session.use_color)) {
                            std::error_code ec;
                            if (fs::remove(entry.path, ec) && !ec) {
                                status = "Deleted preset '" + entry.stem + "'";
                                status_err = false;
                                entries = load_preset_entries();
                                sel = std::clamp(sel, 0, static_cast<int>(entries.size()) + 1);
                            } else {
                                status = "Delete failed: " + ec.message();
                                status_err = true;
                            }
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
    }

    return result;
}

namespace {

bool http_loopback_req(int port, const std::string& method, const std::string& path,
                       const std::string& api_key, const std::string& body,
                       int& out_status, std::string& out_body) {
    out_status = 0;
    out_body.clear();
    if (port <= 0) return false;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct timeval tv {};
    tv.tv_sec = 1;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    struct sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return false;
    }
    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n";
    if (!api_key.empty()) {
        req << "Authorization: Bearer " << api_key << "\r\n";
    }
    if (!body.empty()) {
        req << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    req << "Connection: close\r\n\r\n" << body;
    const std::string raw = req.str();
    size_t sent = 0;
    while (sent < raw.size()) {
        const ssize_t n = ::send(fd, raw.data() + sent, raw.size() - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) {
            ::close(fd);
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    if (resp.rfind("HTTP/1.1 ", 0) != 0 && resp.rfind("HTTP/1.0 ", 0) != 0) return false;
    out_status = std::atoi(resp.c_str() + 9);
    const size_t sep = resp.find("\r\n\r\n");
    if (sep != std::string::npos) out_body = resp.substr(sep + 4);
    return true;
}

std::string json_raw_field(const std::string& json, const std::string& key) {
    const std::string pat = "\"" + key + "\":";
    const size_t pos = json.find(pat);
    if (pos == std::string::npos) return "";
    size_t i = pos + pat.size();
    while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) ++i;
    if (i >= json.size()) return "";
    if (json[i] == '"') {
        ++i;
        std::string out;
        while (i < json.size() && json[i] != '"') {
            if (json[i] == '\\' && i + 1 < json.size()) ++i;
            out.push_back(json[i++]);
        }
        return out;
    }
    size_t end = i;
    while (end < json.size() && json[end] != ',' && json[end] != '}' && json[end] != ' ') ++end;
    return json.substr(i, end - i);
}

std::string prom_metric(const std::string& text, const std::string& name) {
    const std::string prefix = name + " ";
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(pos, nl - pos);
        if (line.rfind(prefix, 0) == 0) {
            return line.substr(prefix.size());
        }
        pos = nl + 1;
    }
    return "-";
}

std::vector<std::string> read_log_lines(const std::string& path) {
    std::vector<std::string> lines;
    std::ifstream in(path);
    if (!in) return lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
    }
    return lines;
}

int parse_port_from_log(const std::vector<std::string>& lines) {
    static const std::string kMarker = "navisalt serve listening on http://";
    for (const std::string& line : lines) {
        const size_t pos = line.find(kMarker);
        if (pos == std::string::npos) continue;
        const size_t colon = line.rfind(':');
        if (colon == std::string::npos || colon <= pos + kMarker.size() - 1) continue;
        const int port = std::atoi(line.c_str() + colon + 1);
        if (port > 0 && port <= 65535) return port;
    }
    return 0;
}

pid_t spawn_serve_detached(const std::string& self_exe, const ServePreset& preset,
                           const std::string& saved_path, const std::string& api_key,
                           const std::string& log_path) {
    const int log_fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (log_fd < 0) return -1;

    std::vector<std::string> args;
    args.push_back(self_exe);
    args.push_back("serve");
    if (!saved_path.empty()) {
        args.push_back("--preset");
        args.push_back(saved_path);
    } else {
        if (!preset.model.empty()) {
            args.push_back("--model");
            args.push_back(preset.model);
        }
        args.push_back("--host");
        args.push_back(preset.host);
        args.push_back("--port");
        args.push_back(std::to_string(preset.port));
        args.push_back("--max-seq");
        args.push_back(std::to_string(preset.max_seq));
        args.push_back("--max-tokens");
        args.push_back(std::to_string(preset.max_tokens));
        args.push_back("--reserve-mib");
        args.push_back(std::to_string(preset.reserve_mib));
        args.push_back("--threads");
        args.push_back(std::to_string(preset.threads));
        args.push_back("--temp");
        args.push_back(fmt_float2(preset.temp));
        args.push_back("--top-p");
        args.push_back(fmt_float2(preset.top_p));
        args.push_back("--top-k");
        args.push_back(std::to_string(preset.top_k));
        args.push_back("--presence-penalty");
        args.push_back(fmt_float2(preset.presence_penalty));
        args.push_back("--max-slots");
        args.push_back(std::to_string(preset.max_slots));
        args.push_back("--max-queue");
        args.push_back(std::to_string(preset.max_queue));
        args.push_back("--kv-blocks");
        args.push_back(std::to_string(preset.kv_blocks));
        if (preset.spec == "mtp") args.push_back("--mtp");
        else if (preset.spec == "sam-only") args.push_back("--sam-only");
        else args.push_back("--no-spec");
        if (preset.no_think) args.push_back("--no-think");
        if (preset.sieve) args.push_back("--sieve");
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(log_fd);
        return -1;
    }
    if (pid == 0) {
        ::setsid();
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDIN_FILENO);
            ::close(devnull);
        }
        ::dup2(log_fd, STDOUT_FILENO);
        ::dup2(log_fd, STDERR_FILENO);
        ::close(log_fd);
        if (!api_key.empty()) ::setenv("NAVISALT_API_KEY", api_key.c_str(), 1);
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (std::string& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);
        ::execv(self_exe.c_str(), argv.data());
        _exit(127);
    }
    ::close(log_fd);
    return pid;
}

void view_logs_modal(const std::string& log_path, bool use_color) {
    bool follow = true;
    bool wrap = true;
    int scroll = 0;
    int h_scroll = 0;
    ::timeout(500);
    for (;;) {
        int rows = 0;
        int cols = 0;
        getmaxyx(stdscr, rows, cols);
        const std::vector<std::string> raw_lines = read_log_lines(log_path);
        const int body_h = std::max(1, rows - 4);
        const int max_w = std::max(1, cols - 2);

        std::vector<std::string> wrapped_lines;
        if (wrap) {
            wrapped_lines.reserve(raw_lines.size());
            const bool use_indent = max_w > 4;
            const size_t cont_w = static_cast<size_t>(use_indent ? (max_w - 2) : max_w);
            for (const std::string& line : raw_lines) {
                if (line.empty()) {
                    wrapped_lines.emplace_back();
                    continue;
                }
                if (line.size() <= static_cast<size_t>(max_w)) {
                    wrapped_lines.push_back(line);
                    continue;
                }
                wrapped_lines.push_back(line.substr(0, static_cast<size_t>(max_w)));
                size_t pos = static_cast<size_t>(max_w);
                while (pos < line.size()) {
                    const size_t take = std::min(cont_w, line.size() - pos);
                    if (use_indent) {
                        wrapped_lines.push_back("  " + line.substr(pos, take));
                    } else {
                        wrapped_lines.push_back(line.substr(pos, take));
                    }
                    pos += take;
                }
            }
        }

        const std::vector<std::string>& view_lines = wrap ? wrapped_lines : raw_lines;
        const int max_scroll = std::max(0, static_cast<int>(view_lines.size()) - body_h);
        if (follow) scroll = max_scroll;
        else scroll = std::clamp(scroll, 0, max_scroll);

        int max_h_scroll = 0;
        if (!wrap) {
            size_t max_len = 0;
            for (int i = 0; i < body_h && (scroll + i) < static_cast<int>(view_lines.size()); ++i) {
                max_len = std::max(max_len, view_lines[static_cast<size_t>(scroll + i)].size());
            }
            if (max_len > static_cast<size_t>(max_w)) {
                max_h_scroll = static_cast<int>(max_len - static_cast<size_t>(max_w));
            }
            h_scroll = std::clamp(h_scroll, 0, max_h_scroll);
        } else {
            h_scroll = 0;
        }

        ::erase();
        if (use_color) ::attron(COLOR_PAIR(kColorHeader) | A_BOLD);
        ::mvprintw(0, 1, "%s",
                   clip_text("navisalt — Server Logs (" + log_path + ")", max_w).c_str());
        if (use_color) ::attroff(COLOR_PAIR(kColorHeader) | A_BOLD);
        draw_hline(1, cols);

        if (view_lines.empty()) {
            ::mvprintw(2, 2, "(log file is empty)");
        } else {
            for (int i = 0; i < body_h && (scroll + i) < static_cast<int>(view_lines.size()); ++i) {
                const std::string& line = view_lines[static_cast<size_t>(scroll + i)];
                if (wrap) {
                    ::mvprintw(2 + i, 1, "%s", line.c_str());
                } else {
                    const size_t off = static_cast<size_t>(h_scroll);
                    const std::string slice =
                        (off < line.size()) ? line.substr(off, static_cast<size_t>(max_w)) : "";
                    ::mvprintw(2 + i, 1, "%s", slice.c_str());
                }
            }
        }

        draw_hline(rows - 2, cols);
        ::attron(A_BOLD);
        std::string bar =
            std::string("[Up/Down/PgUp/PgDn] Scroll   [g/G] Top/End   [w] Wrap: ") +
            (wrap ? "ON" : "OFF");
        if (!wrap) {
            bar += " (X+" + std::to_string(h_scroll) + ")   [Left/Right] Pan";
        }
        bar += std::string("   [f] Follow: ") + (follow ? "ON" : "OFF") + "   [Esc/Enter/q] Back";
        ::mvprintw(rows - 1, 1, "%s", clip_text(bar, max_w).c_str());
        ::attroff(A_BOLD);
        ::refresh();

        const int ch = ::getch();
        if (ch == ERR || ch == KEY_RESIZE) continue;
        if (ch == KEY_UP || ch == 'k') {
            follow = false;
            --scroll;
        } else if (ch == KEY_DOWN || ch == 'j') {
            follow = false;
            ++scroll;
        } else if (ch == KEY_PPAGE) {
            follow = false;
            scroll -= body_h;
        } else if (ch == KEY_NPAGE) {
            follow = false;
            scroll += body_h;
        } else if (ch == KEY_LEFT || ch == 'h') {
            if (!wrap) h_scroll = std::max(0, h_scroll - 8);
        } else if (ch == KEY_RIGHT || ch == 'l') {
            if (!wrap) h_scroll += 8;
        } else if (ch == 'g') {
            follow = false;
            scroll = 0;
        } else if (ch == 'G') {
            follow = true;
        } else if (ch == KEY_HOME || ch == '0') {
            if (!wrap) {
                h_scroll = 0;
            } else {
                follow = false;
                scroll = 0;
            }
        } else if (ch == KEY_END || ch == '$') {
            if (!wrap) {
                h_scroll = max_h_scroll;
            } else {
                follow = true;
            }
        } else if (ch == 'w') {
            wrap = !wrap;
            h_scroll = 0;
        } else if (ch == 'f') {
            follow = !follow;
        } else if (ch == 27 || ch == 'q' || ch == '\n' || ch == '\r' || ch == KEY_ENTER) {
            break;
        }
    }
}

struct LiveCfg {
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    float presence_penalty = 0.0f;
    int max_tokens = 256;
    int max_seq = 2048;
    bool no_think = false;
};

void runtime_settings_modal(int port, const std::string& api_key, LiveCfg& cfg, bool use_color,
                            std::string& mon_status, bool& mon_err) {
    static const std::vector<float> kTemps = {0.0f, 0.2f, 0.4f, 0.6f, 0.7f, 0.8f, 1.0f, 1.2f};
    static const std::vector<float> kTopPs = {0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 1.00f};
    static const std::vector<int> kTopKs = {0, 10, 20, 40, 50, 80, 100};
    static const std::vector<float> kPres = {0.0f, 0.2f, 0.5f, 0.8f, 1.0f, 1.2f, 1.5f, 2.0f};
    static const std::vector<int> kMaxToks = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    static const std::array<const char*, 6> kLabels = {
        "Temperature", "Top-P", "Top-K", "Presence Penalty", "Output Limit", "Thinking Mode"
    };

    LiveCfg draft = cfg;
    int sel = 0; // 0..5 fields, 6 = Apply, 7 = Cancel
    bool focus_btn = false;
    int btn = 0; // 0 = Apply, 1 = Cancel
    bool editing = false;
    std::string edit_buf;
    std::string note = "Edit values live — select [ Apply ] to push to running server";
    bool note_err = false;
    ::timeout(-1);

    for (;;) {
        int rows = 0;
        int cols = 0;
        getmaxyx(stdscr, rows, cols);
        const int win_w = std::max(46, std::min(cols - 4, 68));
        const int win_h = 14;
        const int win_y = std::max(0, (rows - win_h) / 2);
        const int win_x = std::max(0, (cols - win_w) / 2);
        WINDOW* win = ::newwin(win_h, win_w, win_y, win_x);
        if (!win) break;
        ::keypad(win, TRUE);

        ::werase(win);
        ::box(win, 0, 0);
        if (use_color) ::wattron(win, COLOR_PAIR(kColorHeader) | A_BOLD);
        ::mvwprintw(win, 0, 2, " Runtime Settings ");
        if (use_color) ::wattroff(win, COLOR_PAIR(kColorHeader) | A_BOLD);

        const std::array<std::string, 6> vals = {
            fmt_float2(draft.temp),
            fmt_float2(draft.top_p),
            std::to_string(draft.top_k),
            fmt_float2(draft.presence_penalty),
            std::to_string(draft.max_tokens),
            draft.no_think ? "disabled" : "enabled"
        };

        int cy = -1;
        int cx = -1;
        for (int i = 0; i < 6; ++i) {
            const bool active = (!focus_btn && sel == i);
            if (active && editing) {
                if (use_color) ::wattron(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                else ::wattron(win, A_REVERSE | A_BOLD);
                ::mvwprintw(win, 2 + i, 2, "%-19s", kLabels[static_cast<size_t>(i)]);
                if (use_color) ::wattroff(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                else ::wattroff(win, A_REVERSE | A_BOLD);
                ::wattron(win, A_UNDERLINE);
                ::mvwprintw(win, 2 + i, 22, "%-*s", win_w - 25,
                            clip_text(edit_buf, win_w - 25).c_str());
                ::wattroff(win, A_UNDERLINE);
                cy = 2 + i;
                cx = std::min(win_w - 2, 22 + static_cast<int>(edit_buf.size()));
            } else {
                if (active) {
                    if (use_color) ::wattron(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                    else ::wattron(win, A_REVERSE | A_BOLD);
                }
                ::mvwprintw(win, 2 + i, 2, "%-19s %-*s", kLabels[static_cast<size_t>(i)],
                            win_w - 24, clip_text(vals[static_cast<size_t>(i)], win_w - 24).c_str());
                if (active) {
                    if (use_color) ::wattroff(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                    else ::wattroff(win, A_REVERSE | A_BOLD);
                }
            }
        }

        // Buttons row
        const int bx = win_w / 2 - 12;
        if (focus_btn && btn == 0) {
            if (use_color) ::wattron(win, COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::wattron(win, A_REVERSE | A_BOLD);
        }
        ::mvwprintw(win, 9, bx, " [ Apply ] ");
        if (focus_btn && btn == 0) {
            if (use_color) ::wattroff(win, COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::wattroff(win, A_REVERSE | A_BOLD);
        }
        if (focus_btn && btn == 1) {
            if (use_color) ::wattron(win, COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::wattron(win, A_REVERSE | A_BOLD);
        }
        ::mvwprintw(win, 9, bx + 13, " [ Cancel ] ");
        if (focus_btn && btn == 1) {
            if (use_color) ::wattroff(win, COLOR_PAIR(kColorSelected) | A_BOLD);
            else ::wattroff(win, A_REVERSE | A_BOLD);
        }

        if (use_color) ::wattron(win, COLOR_PAIR(note_err ? kColorStatusErr : kColorHint));
        ::mvwprintw(win, 11, 2, "%s", clip_text(note, win_w - 4).c_str());
        if (use_color) ::wattroff(win, COLOR_PAIR(note_err ? kColorStatusErr : kColorHint));
        ::mvwprintw(win, 12, 2, "%s",
                    clip_text("[Up/Down] Move  [Left/Right] Change  [Enter] Edit/Select  [Tab] Buttons  [Esc] Cancel",
                              win_w - 4)
                        .c_str());
        if (editing && cy >= 0 && cx >= 0) ::wmove(win, cy, cx);
        ::wrefresh(win);

        const int ch = ::wgetch(win);
        ::delwin(win);

        if (editing) {
            if (ch == '\n' || ch == '\r' || ch == KEY_ENTER) {
                float fv = 0.0f;
                int iv = 0;
                note_err = false;
                if (sel == 0 && parse_float_range(edit_buf, 0.0f, true, 2.0f, fv)) draft.temp = fv;
                else if (sel == 1 && parse_float_range(edit_buf, 0.0f, false, 1.0f, fv)) draft.top_p = fv;
                else if (sel == 2 && parse_int_range(edit_buf, 0, std::numeric_limits<int>::max(), iv)) draft.top_k = iv;
                else if (sel == 3 && parse_float_range(edit_buf, 0.0f, true, 2.0f, fv)) draft.presence_penalty = fv;
                else if (sel == 4 && parse_int_range(edit_buf, 1, draft.max_seq, iv)) draft.max_tokens = iv;
                else {
                    note = "Value out of range";
                    note_err = true;
                }
                editing = false;
                ::curs_set(0);
            } else if (ch == 27) {
                editing = false;
                ::curs_set(0);
            } else if (ch == 21) {
                edit_buf.clear();
            } else if (ch == KEY_BACKSPACE || ch == 127 || ch == 8) {
                if (!edit_buf.empty()) edit_buf.pop_back();
            } else if (ch >= 32 && ch <= 126) {
                edit_buf.push_back(static_cast<char>(ch));
            }
            continue;
        }
        if (ch == 27) break;
        if (ch == '\t') {
            focus_btn = !focus_btn;
            continue;
        }
        if (focus_btn) {
            if (ch == KEY_UP || ch == 'k') {
                focus_btn = false;
                sel = 5;
            } else if (ch == KEY_DOWN || ch == 'j') {
                focus_btn = false;
                sel = 0;
            } else if (ch == KEY_LEFT || ch == 'h' || ch == KEY_RIGHT || ch == 'l') {
                btn = 1 - btn;
            } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == ' ') {
                if (btn == 1) break;
                std::ostringstream js;
                js.imbue(std::locale::classic());
                js << std::fixed << std::setprecision(2)
                   << "{\"default_temp\":" << draft.temp
                   << ",\"top_p\":" << draft.top_p
                   << ",\"top_k\":" << draft.top_k
                   << ",\"presence_penalty\":" << draft.presence_penalty
                   << ",\"max_tokens\":" << draft.max_tokens
                   << ",\"no_think\":" << (draft.no_think ? "true" : "false") << "}";
                int st = 0;
                std::string rb;
                if (http_loopback_req(port, "POST", "/v1/runtime/config", api_key, js.str(), st, rb) &&
                    st == 200) {
                    cfg = draft;
                    mon_status = "Runtime settings applied";
                    mon_err = false;
                    break;
                }
                note = st > 0 ? ("Apply failed (HTTP " + std::to_string(st) + ")")
                              : "Server not ready yet";
                note_err = true;
            }
            continue;
        }
        if (ch == KEY_UP || ch == 'k') {
            if (sel == 0) focus_btn = true;
            else --sel;
        } else if (ch == KEY_DOWN || ch == 'j') {
            if (sel == 5) focus_btn = true;
            else ++sel;
        } else if (ch == KEY_LEFT || ch == 'h' || ch == KEY_RIGHT || ch == ' ') {
            const int dir = (ch == KEY_LEFT || ch == 'h') ? -1 : 1;
            if (sel == 0) draft.temp = cycle_float(kTemps, draft.temp, dir);
            else if (sel == 1) draft.top_p = cycle_float(kTopPs, draft.top_p, dir);
            else if (sel == 2) draft.top_k = cycle_int(kTopKs, draft.top_k, dir);
            else if (sel == 3) draft.presence_penalty = cycle_float(kPres, draft.presence_penalty, dir);
            else if (sel == 4) {
                std::vector<int> choices;
                for (int v : kMaxToks) {
                    if (v <= draft.max_seq) choices.push_back(v);
                }
                if (choices.empty()) choices.push_back(draft.max_seq);
                draft.max_tokens = cycle_int(choices, draft.max_tokens, dir);
            } else if (sel == 5) {
                draft.no_think = !draft.no_think;
            }
        } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER) {
            if (sel == 5) {
                draft.no_think = !draft.no_think;
            } else {
                edit_buf = vals[static_cast<size_t>(sel)];
                editing = true;
                ::curs_set(1);
            }
        }
    }
    ::timeout(1000);
}

int exit_monitor_modal(bool server_alive, bool use_color) {
    static const std::array<const char*, 3> kOpts = {
        "Exit TUI & Stop Server",
        "Exit TUI (Keep Server Running)",
        "Stay in Monitor"
    };
    int rows = 0;
    int cols = 0;
    getmaxyx(stdscr, rows, cols);
    const int win_w = 40;
    const int win_h = 8;
    const int win_y = std::max(0, (rows - win_h) / 2);
    const int win_x = std::max(0, (cols - win_w) / 2);

    WINDOW* win = ::newwin(win_h, win_w, win_y, win_x);
    if (!win) return 2;
    ::keypad(win, TRUE);
    ::timeout(-1);

    int sel = server_alive ? 0 : 1;
    int chosen = 2;
    for (;;) {
        ::werase(win);
        ::box(win, 0, 0);
        if (use_color) ::wattron(win, COLOR_PAIR(kColorHeader) | A_BOLD);
        ::mvwprintw(win, 0, 2, " Exit Monitor ");
        if (use_color) ::wattroff(win, COLOR_PAIR(kColorHeader) | A_BOLD);

        for (int i = 0; i < 3; ++i) {
            if (i == sel) {
                if (use_color) {
                    if (i == 0) ::wattron(win, COLOR_PAIR(kColorStatusErr) | A_REVERSE | A_BOLD);
                    else ::wattron(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                } else {
                    ::wattron(win, A_REVERSE);
                }
            }
            ::mvwprintw(win, 2 + i, 2, "%-*s", win_w - 4, kOpts[static_cast<size_t>(i)]);
            if (i == sel) {
                if (use_color) {
                    if (i == 0) ::wattroff(win, COLOR_PAIR(kColorStatusErr) | A_REVERSE | A_BOLD);
                    else ::wattroff(win, COLOR_PAIR(kColorSelected) | A_BOLD);
                } else {
                    ::wattroff(win, A_REVERSE);
                }
            }
        }
        ::wrefresh(win);

        const int ch = ::wgetch(win);
        if (ch == KEY_UP || ch == 'k') sel = (sel + 2) % 3;
        else if (ch == KEY_DOWN || ch == 'j') sel = (sel + 1) % 3;
        else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == ' ') {
            chosen = sel;
            break;
        } else if (ch == 27) {
            chosen = 2;
            break;
        }
    }
    ::delwin(win);
    ::timeout(1000);
    return chosen;
}

std::string fmt_k(int n) {
    if (n >= 1000) {
        std::ostringstream oss;
        oss.imbue(std::locale::classic());
        oss << std::fixed << std::setprecision(1) << (static_cast<double>(n) / 1000.0) << "k";
        return oss.str();
    }
    return std::to_string(n);
}

bool read_sys_ram_mib(uint64_t* used_mib, uint64_t* total_mib) {
    std::ifstream in("/proc/meminfo");
    if (!in) return false;
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    std::string key;
    uint64_t val = 0;
    std::string unit;
    while (in >> key >> val) {
        if (key == "MemTotal:") mem_total_kb = val;
        else if (key == "MemAvailable:") mem_avail_kb = val;
        std::string rest;
        std::getline(in, rest);
    }
    if (mem_total_kb == 0) return false;
    const uint64_t used_kb = mem_total_kb > mem_avail_kb ? (mem_total_kb - mem_avail_kb) : 0;
    if (used_mib) *used_mib = used_kb / 1024ull;
    if (total_mib) *total_mib = mem_total_kb / 1024ull;
    return true;
}

bool tui_utf8_blocks() {
    const char* cs = ::nl_langinfo(CODESET);
    return cs && (std::strcmp(cs, "UTF-8") == 0 || std::strcmp(cs, "utf8") == 0);
}

void draw_dual_bar_row(int y, int cols, const char* label, double seg1_frac, double total_frac,
                       const std::string& detail, bool use_color, int seg1_pair, int seg2_pair) {
    if (cols < 20) return;
    if (seg1_frac < 0.0) seg1_frac = 0.0;
    if (seg1_frac > 1.0) seg1_frac = 1.0;
    if (total_frac < seg1_frac) total_frac = seg1_frac;
    if (total_frac > 1.0) total_frac = 1.0;
    const bool utf8 = tui_utf8_blocks();
    const char* fill = utf8 ? "\xe2\x96\x88" : "#";
    const char* empty = utf8 ? "\xe2\x96\x91" : "-";
    const int bar_w = std::clamp(cols / 4, 12, 26);
    const int total_filled =
        std::clamp(static_cast<int>(std::llround(total_frac * bar_w)), 0, bar_w);
    const int seg1_filled =
        std::clamp(static_cast<int>(std::llround(seg1_frac * bar_w)), 0, total_filled);
    const int pct = std::clamp(static_cast<int>(std::llround(total_frac * 100.0)), 0, 100);
    if (utf8) {
        ::mvprintw(y, 2, "%-9s ", label);
    } else {
        ::mvprintw(y, 2, "%-9s [", label);
    }
    int x = utf8 ? 12 : 13;
    if (seg1_filled > 0) {
        if (use_color && seg1_pair > 0) ::attron(COLOR_PAIR(seg1_pair) | A_BOLD);
        for (int i = 0; i < seg1_filled; ++i) mvaddstr(y, x++, fill);
        if (use_color && seg1_pair > 0) ::attroff(COLOR_PAIR(seg1_pair) | A_BOLD);
    }
    if (total_filled > seg1_filled) {
        if (use_color && seg2_pair > 0) ::attron(COLOR_PAIR(seg2_pair));
        for (int i = seg1_filled; i < total_filled; ++i) mvaddstr(y, x++, fill);
        if (use_color && seg2_pair > 0) ::attroff(COLOR_PAIR(seg2_pair));
    }
    for (int i = total_filled; i < bar_w; ++i) {
        mvaddstr(y, x++, empty);
    }
    char pbuf[16];
    std::snprintf(pbuf, sizeof(pbuf), utf8 ? " %3d%%  " : "] %3d%%  ", pct);
    mvaddstr(y, x, pbuf);
    x += static_cast<int>(std::strlen(pbuf));
    if (x < cols - 1) {
        mvaddstr(y, x, clip_text(detail, cols - 1 - x).c_str());
    }
}

void draw_bar_row(int y, int cols, const char* label, double frac, const std::string& detail,
                  bool use_color, int fill_color_pair) {
    if (cols < 20) return;
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    const bool utf8 = tui_utf8_blocks();
    const char* fill = utf8 ? "\xe2\x96\x88" : "#";
    const char* empty = utf8 ? "\xe2\x96\x91" : "-";
    const int bar_w = std::clamp(cols / 4, 12, 26);
    const int filled = std::clamp(static_cast<int>(std::llround(frac * bar_w)), 0, bar_w);
    const int pct = std::clamp(static_cast<int>(std::llround(frac * 100.0)), 0, 100);
    if (utf8) {
        ::mvprintw(y, 2, "%-9s ", label);
    } else {
        ::mvprintw(y, 2, "%-9s [", label);
    }
    int x = utf8 ? 12 : 13;
    if (use_color && fill_color_pair > 0) ::attron(COLOR_PAIR(fill_color_pair));
    for (int i = 0; i < filled; ++i) {
        mvaddstr(y, x++, fill);
    }
    if (use_color && fill_color_pair > 0) ::attroff(COLOR_PAIR(fill_color_pair));
    for (int i = filled; i < bar_w; ++i) {
        mvaddstr(y, x++, empty);
    }
    char pbuf[16];
    std::snprintf(pbuf, sizeof(pbuf), utf8 ? " %3d%%  " : "] %3d%%  ", pct);
    mvaddstr(y, x, pbuf);
    x += static_cast<int>(std::strlen(pbuf));
    if (x < cols - 1) {
        mvaddstr(y, x, clip_text(detail, cols - 1 - x).c_str());
    }
}

void run_monitor_loop(pid_t child_pid, bool attached, const std::string& host, int initial_port,
                      const std::string& log_path, const std::string& initial_model,
                      const std::string& spec, const std::string& api_key, LiveCfg live_cfg) {
    const HardwareInfo hw = probe_hardware();
    int bound_port = initial_port;
    bool child_alive = true;
    int child_exit_code = 0;
    bool keep_running = false;

    std::string model_name = initial_model.empty() ? "(placeholder)" : initial_model;
    std::string swap_str = "0 kB", evict_str = "0 KiB";
    uint64_t rss_mib = 0;
    const uint64_t ram_total_mib = hw.cpu.ram_total_kb / 1024ull;
    uint64_t vram_used_mib = 0, vram_total_mib = 0;
    int phase = 0, prefill_done = 0, prefill_total = 0, prefill_cached = 0;
    int decode_done = 0, decode_limit = 0, context_used = 0, kv_vram_cap = 102400;
    int vram_experts = 0;
    bool kv_spilled = false;
    float live_tok_s = 0.0f;
    std::string active_conns = "-", req_api = "0", req_err = "0";
    std::string prompt_tok = "0", comp_tok = "0";
    bool server_online = false;
    std::string status = attached ? "Attached to running server" : "Starting server...";
    bool status_err = false;
    int btn_sel = 0; // 0=Logs, 1=Runtime Settings, 2=Exit

    {
        NcursesSession session;
        if (!session.active) {
            std::cerr << "navisalt serve running (PID " << child_pid << "), log: " << log_path
                      << "\n";
            return;
        }
        ::timeout(1000);

        for (;;) {
            if (child_alive) {
                if (!attached) {
                    int st = 0;
                    const pid_t w = ::waitpid(child_pid, &st, WNOHANG);
                    if (w == child_pid) {
                        child_alive = false;
                        server_online = false;
                        child_exit_code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
                        clear_running_server_state(child_pid);
                        status = "Server exited (code " + std::to_string(child_exit_code) +
                                 ") — press [ View Logs ] for details";
                        status_err = (child_exit_code != 0);
                    }
                } else if (!is_navisalt_pid_alive(child_pid)) {
                    child_alive = false;
                    server_online = false;
                    child_exit_code = -1;
                    clear_running_server_state(child_pid);
                    status = "Server exited — press [ View Logs ] for details";
                    status_err = true;
                }
            }

            const std::vector<std::string> log_lines = read_log_lines(log_path);
            if (bound_port == 0) {
                const int parsed = parse_port_from_log(log_lines);
                if (parsed > 0) {
                    bound_port = parsed;
                    RunningServerInfo st_info{static_cast<int>(child_pid), host, bound_port,
                                              log_path, model_name, spec, api_key};
                    save_running_server_state(st_info);
                }
            }

            if (child_alive && bound_port > 0) {
                int hst = 0;
                std::string hbody;
                if (http_loopback_req(bound_port, "GET", "/health", api_key, "", hst, hbody) &&
                    hst == 200) {
                    server_online = true;
                    const std::string m = json_raw_field(hbody, "model");
                    if (!m.empty()) model_name = m;
                    const std::string rss = json_raw_field(hbody, "vm_rss_kb");
                    if (!rss.empty()) {
                        rss_mib = std::strtoull(rss.c_str(), nullptr, 10) / 1024ull;
                    }
                    const std::string sw = json_raw_field(hbody, "vm_swap_kb");
                    if (!sw.empty()) swap_str = sw + " kB";
                    const std::string ev = json_raw_field(hbody, "amd_evicted_vram_kib");
                    if (!ev.empty()) evict_str = ev + " KiB";
                    const std::string vu = json_raw_field(hbody, "vram_used_mib");
                    if (!vu.empty()) vram_used_mib = std::strtoull(vu.c_str(), nullptr, 10);
                    const std::string vt = json_raw_field(hbody, "vram_total_mib");
                    if (!vt.empty()) vram_total_mib = std::strtoull(vt.c_str(), nullptr, 10);
                    const std::string ph = json_raw_field(hbody, "phase");
                    if (!ph.empty()) phase = std::atoi(ph.c_str());
                    const std::string pd = json_raw_field(hbody, "prefill_done");
                    if (!pd.empty()) prefill_done = std::atoi(pd.c_str());
                    const std::string pt = json_raw_field(hbody, "prefill_total");
                    if (!pt.empty()) prefill_total = std::atoi(pt.c_str());
                    const std::string pc = json_raw_field(hbody, "prefill_cached");
                    if (!pc.empty()) prefill_cached = std::atoi(pc.c_str());
                    const std::string dd = json_raw_field(hbody, "decode_done");
                    if (!dd.empty()) decode_done = std::atoi(dd.c_str());
                    const std::string dl = json_raw_field(hbody, "decode_limit");
                    if (!dl.empty()) decode_limit = std::atoi(dl.c_str());
                    const std::string cu = json_raw_field(hbody, "context_used");
                    if (!cu.empty()) context_used = std::atoi(cu.c_str());
                    const std::string kc = json_raw_field(hbody, "kv_vram_cap");
                    if (!kc.empty()) kv_vram_cap = std::atoi(kc.c_str());
                    const std::string ks = json_raw_field(hbody, "kv_spilled");
                    if (ks == "true") kv_spilled = true;
                    else if (ks == "false") kv_spilled = false;
                    const std::string ve = json_raw_field(hbody, "vram_experts");
                    if (!ve.empty()) vram_experts = std::atoi(ve.c_str());
                    const std::string lt = json_raw_field(hbody, "live_tok_s");
                    if (!lt.empty()) parse_float_range(lt, 0.0f, true, 1e7f, live_tok_s);
                    const std::string dt = json_raw_field(hbody, "default_temp");
                    if (!dt.empty()) parse_float_range(dt, 0.0f, true, 2.0f, live_cfg.temp);
                    const std::string tp = json_raw_field(hbody, "top_p");
                    if (!tp.empty()) parse_float_range(tp, 0.0f, false, 1.0f, live_cfg.top_p);
                    const std::string tk = json_raw_field(hbody, "top_k");
                    if (!tk.empty()) parse_int_range(tk, 0, std::numeric_limits<int>::max(), live_cfg.top_k);
                    const std::string pp = json_raw_field(hbody, "presence_penalty");
                    if (!pp.empty()) parse_float_range(pp, 0.0f, true, 2.0f, live_cfg.presence_penalty);
                    const std::string ms = json_raw_field(hbody, "max_seq");
                    if (!ms.empty()) parse_int_range(ms, 1, std::numeric_limits<int>::max(), live_cfg.max_seq);
                    const std::string mt = json_raw_field(hbody, "max_tokens");
                    if (!mt.empty()) parse_int_range(mt, 1, live_cfg.max_seq, live_cfg.max_tokens);
                    const std::string nt = json_raw_field(hbody, "no_think");
                    if (nt == "true") live_cfg.no_think = true;
                    else if (nt == "false") live_cfg.no_think = false;

                    int mst = 0;
                    std::string mbody;
                    if (http_loopback_req(bound_port, "GET", "/metrics", api_key, "", mst, mbody) &&
                        mst == 200) {
                        const long long raw_active = std::strtoll(
                            prom_metric(mbody, "navisalt_active_connections").c_str(), nullptr, 10);
                        active_conns = std::to_string(std::max(0LL, raw_active - 1));
                        const unsigned long long oa = std::strtoull(
                            prom_metric(mbody, "navisalt_openai_requests_total").c_str(), nullptr, 10);
                        const unsigned long long an = std::strtoull(
                            prom_metric(mbody, "navisalt_anthropic_requests_total").c_str(), nullptr, 10);
                        req_api = std::to_string(oa + an);
                        req_err = prom_metric(mbody, "navisalt_requests_error_total");
                        prompt_tok = prom_metric(mbody, "navisalt_prompt_tokens_total");
                        comp_tok = prom_metric(mbody, "navisalt_completion_tokens_total");
                    }
                    if (status == "Starting server...") {
                        status = "Server online";
                        status_err = false;
                    }
                } else {
                    server_online = false;
                }
            }

            int rows = 0;
            int cols = 0;
            getmaxyx(stdscr, rows, cols);
            ::erase();
            draw_header(hw, "navisalt — Engine Monitor", cols, session.use_color);

            int y = 3;
            const std::string state_txt = !child_alive
                ? (child_exit_code >= 0 ? ("EXITED (code " + std::to_string(child_exit_code) + ")")
                                        : "EXITED")
                : (server_online ? ("ONLINE (PID " + std::to_string(child_pid) + ")")
                                 : ("LOADING MODEL... (PID " + std::to_string(child_pid) + ")"));
            if (session.use_color) {
                ::attron(COLOR_PAIR(!child_alive ? kColorStatusErr
                                                 : (server_online ? kColorStatusOk : kColorHint)) |
                         A_BOLD);
            }
            ::mvprintw(y++, 2, "Status:   %s", clip_text(state_txt, cols - 14).c_str());
            if (session.use_color) {
                ::attroff(COLOR_PAIR(!child_alive ? kColorStatusErr
                                                  : (server_online ? kColorStatusOk : kColorHint)) |
                          A_BOLD);
            }
            const std::string url = bound_port > 0
                ? ("http://" + host + ":" + std::to_string(bound_port) + "/")
                : "(binding...)";
            ::mvprintw(y++, 2, "WebUI:    %s", clip_text(url, cols - 14).c_str());
            ::mvprintw(y++, 2, "Model:    %s  (spec=%s, max_seq=%d)",
                       clip_text(model_name, std::max(8, cols - 40)).c_str(),
                       spec.c_str(), live_cfg.max_seq);

            // Live progress bars
            if (phase == 1) {
                const double frac = prefill_total > 0
                                        ? static_cast<double>(prefill_done) / prefill_total
                                        : 0.0;
                std::ostringstream ds;
                ds.imbue(std::locale::classic());
                ds << fmt_k(prefill_done) << "/" << fmt_k(prefill_total);
                if (prefill_cached > 0) ds << " (hit " << fmt_k(prefill_cached) << ")";
                ds << "  " << std::fixed << std::setprecision(1) << live_tok_s << " tok/s";
                draw_bar_row(y++, cols, "Prefill", frac, ds.str(), session.use_color, kColorHeader);
            } else if (phase == 2) {
                const double frac = decode_limit > 0
                                        ? static_cast<double>(decode_done) / decode_limit
                                        : 0.0;
                std::ostringstream ds;
                ds.imbue(std::locale::classic());
                ds << decode_done << "/" << decode_limit << " tok  "
                   << std::fixed << std::setprecision(1) << live_tok_s << " tok/s";
                draw_bar_row(y++, cols, "Decode", frac, ds.str(), session.use_color, kColorStatusOk);
            } else {
                ::mvprintw(y++, 2, "Activity: IDLE");
            }
            {
                const double cfrac = live_cfg.max_seq > 0
                                         ? static_cast<double>(context_used) / live_cfg.max_seq
                                         : 0.0;
                std::string cdet = fmt_k(context_used) + "/" + fmt_k(live_cfg.max_seq);
                if (kv_spilled) cdet += " [HOST SPILL >" + fmt_k(kv_vram_cap) + "]";
                else cdet += " [VRAM]";
                draw_bar_row(y++, cols, "Context", cfrac, cdet, session.use_color,
                             kv_spilled ? kColorHint : kColorStatusOk);
            }
            if (vram_experts > 0) {
                const double efrac = static_cast<double>(vram_experts) / 256.0;
                draw_bar_row(y++, cols, "Experts", efrac,
                             std::to_string(vram_experts) + "/256 VRAM", session.use_color,
                             vram_experts >= 180 ? kColorStatusOk : kColorHint);
            }
            if (vram_total_mib > 0) {
                const double vfrac = static_cast<double>(vram_used_mib) / vram_total_mib;
                std::ostringstream vs;
                vs.imbue(std::locale::classic());
                vs << std::fixed << std::setprecision(1)
                   << (static_cast<double>(vram_used_mib) / 1024.0) << "/"
                   << (static_cast<double>(vram_total_mib) / 1024.0)
                   << " GiB  evict=" << evict_str;
                draw_bar_row(y++, cols, "VRAM", vfrac, vs.str(), session.use_color,
                             vfrac > 0.96 ? kColorStatusErr
                                          : (vfrac > 0.90 ? kColorHint : kColorStatusOk));
            }
            {
                uint64_t sys_ram_used_mib = rss_mib;
                uint64_t sys_ram_total_mib = ram_total_mib;
                read_sys_ram_mib(&sys_ram_used_mib, &sys_ram_total_mib);
                if (sys_ram_total_mib > 0) {
                    const uint64_t display_used_mib = std::max(sys_ram_used_mib, rss_mib);
                    const double srv_frac =
                        static_cast<double>(rss_mib) / static_cast<double>(sys_ram_total_mib);
                    const double tot_frac =
                        static_cast<double>(display_used_mib) / static_cast<double>(sys_ram_total_mib);
                    std::ostringstream rs;
                    rs.imbue(std::locale::classic());
                    rs << std::fixed << std::setprecision(1)
                       << (static_cast<double>(display_used_mib) / 1024.0) << "/"
                       << (static_cast<double>(sys_ram_total_mib) / 1024.0)
                       << " GiB (srv " << (static_cast<double>(rss_mib) / 1024.0)
                       << ")  swap=" << swap_str;
                    const int other_pair =
                        tot_frac > 0.95 ? kColorStatusErr
                                        : (tot_frac > 0.85 ? kColorHint : kColorStatusOk);
                    draw_dual_bar_row(y++, cols, "RAM", srv_frac, tot_frac, rs.str(),
                                      session.use_color, kColorHeader, other_pair);
                }
            }

            ::mvprintw(y++, 2, "Traffic:  active=%s   api_req=%s (err=%s)   tok_in=%s   tok_out=%s",
                       active_conns.c_str(), req_api.c_str(), req_err.c_str(),
                       prompt_tok.c_str(), comp_tok.c_str());
            ::mvprintw(y++, 2, "Runtime:  temp=%s   top_p=%s   top_k=%d   pres=%s   max_tok=%d   think=%s",
                       fmt_float2(live_cfg.temp).c_str(), fmt_float2(live_cfg.top_p).c_str(),
                       live_cfg.top_k, fmt_float2(live_cfg.presence_penalty).c_str(),
                       live_cfg.max_tokens, live_cfg.no_think ? "off" : "on");
            ::mvprintw(y++, 2, "Log:      %s", clip_text(log_path, cols - 14).c_str());

            draw_hline(y++, cols);
            if (y < rows - 5) {
                if (session.use_color) ::attron(COLOR_PAIR(kColorHeader) | A_BOLD);
                ::mvprintw(y++, 2, "Recent Logs");
                if (session.use_color) ::attroff(COLOR_PAIR(kColorHeader) | A_BOLD);
                const int avail = std::max(0, std::min(5, rows - 5 - y));
                const int start = std::max(0, static_cast<int>(log_lines.size()) - avail);
                for (int i = 0; i < avail && (start + i) < static_cast<int>(log_lines.size()); ++i) {
                    ::mvprintw(y++, 2, "%s",
                               clip_text(log_lines[static_cast<size_t>(start + i)], cols - 4).c_str());
                }
            }

            const int sep_y = std::max(y, rows - 4);
            draw_hline(sep_y, cols);
            if (sep_y + 1 < rows) {
                static const std::array<const char*, 3> kBtns = {
                    "View Logs", "Runtime Settings", "Exit"
                };
                int bx = 2;
                for (int b = 0; b < 3; ++b) {
                    const std::string lbl = std::string(" [ ") + kBtns[static_cast<size_t>(b)] + " ] ";
                    if (b == btn_sel) {
                        if (session.use_color) ::attron(COLOR_PAIR(kColorSelected) | A_BOLD);
                        else ::attron(A_REVERSE | A_BOLD);
                    } else {
                        ::attron(A_BOLD);
                    }
                    if (bx + static_cast<int>(lbl.size()) < cols) {
                        ::mvprintw(sep_y + 1, bx, "%s", lbl.c_str());
                    }
                    if (b == btn_sel) {
                        if (session.use_color) ::attroff(COLOR_PAIR(kColorSelected) | A_BOLD);
                        else ::attroff(A_REVERSE | A_BOLD);
                    } else {
                        ::attroff(A_BOLD);
                    }
                    bx += static_cast<int>(lbl.size()) + 2;
                }
            }
            if (sep_y + 2 < rows) {
                if (session.use_color) ::attron(COLOR_PAIR(status_err ? kColorStatusErr : kColorStatusOk));
                ::mvprintw(sep_y + 2, 1, "%s", clip_text(status, cols - 2).c_str());
                if (session.use_color) ::attroff(COLOR_PAIR(status_err ? kColorStatusErr : kColorStatusOk));
            }
            if (sep_y + 3 < rows) {
                ::attron(A_BOLD);
                ::mvprintw(sep_y + 3, 1, "%s",
                           clip_text("[Left/Right/Tab] Select   [Enter] Open   [l] Logs   [s] Runtime Settings   [q] Exit",
                                     cols - 2)
                               .c_str());
                ::attroff(A_BOLD);
            }

            ::refresh();
            ::timeout(phase == 0 ? 1000 : 500);

            const int ch = ::getch();
            if (ch == ERR || ch == KEY_RESIZE) continue;
            if (ch == KEY_LEFT || ch == 'h') {
                btn_sel = (btn_sel + 2) % 3;
            } else if (ch == KEY_RIGHT || ch == '\t') {
                btn_sel = (btn_sel + 1) % 3;
            } else if (ch == 'l') {
                view_logs_modal(log_path, session.use_color);
                ::timeout(1000);
            } else if (ch == 's') {
                runtime_settings_modal(bound_port, api_key, live_cfg, session.use_color,
                                       status, status_err);
            } else if (ch == 'q') {
                const int ex = exit_monitor_modal(child_alive, session.use_color);
                if (ex == 0) {
                    keep_running = false;
                    break;
                }
                if (ex == 1) {
                    keep_running = true;
                    break;
                }
            } else if (ch == '\n' || ch == '\r' || ch == KEY_ENTER || ch == ' ') {
                if (btn_sel == 0) {
                    view_logs_modal(log_path, session.use_color);
                    ::timeout(1000);
                } else if (btn_sel == 1) {
                    runtime_settings_modal(bound_port, api_key, live_cfg, session.use_color,
                                           status, status_err);
                } else {
                    const int ex = exit_monitor_modal(child_alive, session.use_color);
                    if (ex == 0) {
                        keep_running = false;
                        break;
                    }
                    if (ex == 1) {
                        keep_running = true;
                        break;
                    }
                }
            }
        }
        ::timeout(-1);
    }

    if (!keep_running && child_alive) {
        ::kill(child_pid, SIGTERM);
        bool exited = false;
        for (int i = 0; i < 60; ++i) {
            if (!attached) {
                int st = 0;
                if (::waitpid(child_pid, &st, WNOHANG) == child_pid) {
                    exited = true;
                    break;
                }
            } else if (!is_navisalt_pid_alive(child_pid)) {
                exited = true;
                break;
            }
            ::usleep(50000);
        }
        if (!exited) {
            ::kill(child_pid, SIGKILL);
            if (!attached) {
                int st = 0;
                ::waitpid(child_pid, &st, 0);
            }
        }
        clear_running_server_state(child_pid);
        std::cout << "navisalt server stopped (PID " << child_pid << "). Log: " << log_path << "\n";
    } else if (keep_running && child_alive) {
        std::cout << "navisalt server still running in background (PID " << child_pid << ")\n";
        if (bound_port > 0) {
            std::cout << "  WebUI:     http://" << host << ":" << bound_port << "/\n";
        }
        std::cout << "  Log:       " << log_path << "\n"
                  << "  Re-attach: navisalt monitor\n"
                  << "  Stop:      kill " << child_pid << "\n";
    }
}

} // namespace

void run_navisalt_monitor(const std::string& self_exe, const ServePreset& preset,
                          const std::string& saved_path, const std::string& api_key) {
    const std::string log_path = "/tmp/navisalt_serve_" + std::to_string(::getpid()) + "_" +
                                 std::to_string(static_cast<long long>(::time(nullptr))) + ".log";
    const pid_t child_pid = spawn_serve_detached(self_exe, preset, saved_path, api_key, log_path);
    if (child_pid < 0) {
        std::cerr << "error: failed to spawn navisalt serve process\n";
        return;
    }

    RunningServerInfo st_info{static_cast<int>(child_pid), preset.host, preset.port,
                              log_path, preset.model, preset.spec, api_key};
    save_running_server_state(st_info);

    LiveCfg live_cfg;
    live_cfg.temp = preset.temp;
    live_cfg.top_p = preset.top_p;
    live_cfg.top_k = preset.top_k;
    live_cfg.presence_penalty = preset.presence_penalty;
    live_cfg.max_tokens = preset.max_tokens;
    live_cfg.max_seq = preset.max_seq;
    live_cfg.no_think = preset.no_think;

    run_monitor_loop(child_pid, false, preset.host, preset.port, log_path,
                     preset.model, preset.spec, api_key, live_cfg);
}

void run_navisalt_monitor_attach(const RunningServerInfo& info) {
    LiveCfg live_cfg;
    run_monitor_loop(static_cast<pid_t>(info.pid), true, info.host, info.port,
                     info.log_path, info.model, info.spec, info.api_key, live_cfg);
}

#endif // NAVISALT_HAS_NCURSES

} // namespace navisalt
