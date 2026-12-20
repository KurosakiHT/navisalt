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

TuiResult run_navisalt_tui(const ServePreset& initial, const std::string& initial_preset_path);
void run_navisalt_monitor(const std::string& self_exe, const ServePreset& preset,
                          const std::string& saved_path, const std::string& api_key);

} // namespace navisalt

#endif // NAVISALT_TUI_HPP
