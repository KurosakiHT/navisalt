#include "navisalt_tui.hpp"

#include "navisalt/hardware_probe.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef NAVISALT_HAS_NCURSES
#include <ncurses.h>
#endif

namespace navisalt {

#ifndef NAVISALT_HAS_NCURSES

TuiResult run_navisalt_tui(const ServePreset& initial, const std::string& initial_preset_path) {
    (void)initial_preset_path;
    std::cerr << "error: navisalt was built without ncurses support; use 'navisalt serve --preset <file>'\n";
    TuiResult res;
    res.action = TuiAction::QUIT;
    res.preset = initial;
    return res;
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

#endif // NAVISALT_HAS_NCURSES

} // namespace navisalt
