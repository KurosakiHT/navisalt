#ifndef NAVISALT_PRESET_CONFIG_HPP
#define NAVISALT_PRESET_CONFIG_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace navisalt {

struct ServePreset {
    std::string name = "default";
    std::string model = "~/models/Qwen4-35B-A3B";
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string spec = "mtp"; // "none", "sam-only", "mtp"
    float temp = 0.7f;
    float top_p = 0.95f;
    int top_k = 20;
    float presence_penalty = 0.0f;
    int max_seq = 2048;
    int max_tokens = 2048;
    int reserve_mib = 512;
    int threads = 6;
    bool no_think = false;
    bool sieve = false;
    int max_slots = 4;
    size_t max_queue = 64;
    int kv_blocks = 256;
    std::string api_key;
};

std::string expand_user_path(const std::string& path);
std::string default_preset_dir();
std::string resolve_preset_path(const std::string& name_or_path);
std::vector<std::string> list_preset_files();
std::vector<std::string> discover_model_dirs();
bool is_loopback_host(const std::string& host);
std::string generate_api_key();
bool ensure_preset_api_key(ServePreset& preset);
bool validate_serve_preset(const ServePreset& preset, std::string* err = nullptr);
bool save_serve_preset(const std::string& path, const ServePreset& preset, std::string* err = nullptr);
bool load_serve_preset(const std::string& path, ServePreset& out, std::string* err = nullptr);
std::string format_serve_command(const ServePreset& preset, const std::string& preset_path = "");

} // namespace navisalt

#endif // NAVISALT_PRESET_CONFIG_HPP
