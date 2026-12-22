#ifndef NAVISALT_TUI_HPP
#define NAVISALT_TUI_HPP

#include "navisalt/preset_config.hpp"

#include <string>

namespace navisalt {

enum class TuiAction { QUIT = 0, RUN_SERVER = 1 };

struct TuiResult {
    TuiAction action = TuiAction::QUIT;
    ServePreset preset;
    std::string saved_path;
};

struct RunningServerInfo {
    int pid = 0;
    std::string host = "127.0.0.1";
    int port = 0;
    std::string log_path;
    std::string model;
    std::string spec = "none";
    std::string api_key;
};

bool detect_running_server(RunningServerInfo* out);
TuiResult run_navisalt_tui(const ServePreset& initial, const std::string& initial_preset_path);
void run_navisalt_monitor(const std::string& self_exe, const ServePreset& preset,
                          const std::string& saved_path, const std::string& api_key);
void run_navisalt_monitor_attach(const RunningServerInfo& info);

} // namespace navisalt

#endif // NAVISALT_TUI_HPP
