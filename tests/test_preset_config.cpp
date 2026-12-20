#include "navisalt/preset_config.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

int expect_load_fail(const std::string& path, const std::string& content, const char* label) {
    {
        std::ofstream out(path, std::ios::out | std::ios::trunc);
        out << content;
    }
    navisalt::ServePreset p;
    std::string err;
    if (navisalt::load_serve_preset(path, p, &err)) {
        std::fprintf(stderr, "FAIL: expected load failure for %s\n", label);
        return 1;
    }
    if (err.empty()) {
        std::fprintf(stderr, "FAIL: expected non-empty error for %s\n", label);
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("navisalt_preset_test_" + std::to_string(::getpid()));
    fs::remove_all(tmp_dir);
    fs::create_directories(tmp_dir);

    // Round-trip save + load
    navisalt::ServePreset src;
    src.name = "qwen-32k";
    src.model = "~/models/Qwen4-35B-A3B";
    src.host = "0.0.0.0";
    src.port = 9090;
    src.spec = "sam-only";
    src.temp = 1.0f;
    src.top_p = 0.90f;
    src.top_k = 40;
    src.presence_penalty = 1.5f;
    src.max_seq = 32768;
    src.max_tokens = 4096;
    src.reserve_mib = 1024;
    src.threads = 8;
    src.no_think = true;
    src.sieve = true;
    src.max_slots = 2;
    src.max_queue = 32;
    src.kv_blocks = 512;
    src.api_key = "secret \"key\"\\1";

    const fs::path preset_path = tmp_dir / "qwen-32k.toml";
    std::string err;
    if (!navisalt::save_serve_preset(preset_path.string(), src, &err)) {
        std::fprintf(stderr, "FAIL: save_serve_preset: %s\n", err.c_str());
        fs::remove_all(tmp_dir);
        return 1;
    }

    struct stat st {};
    if (::stat(preset_path.c_str(), &st) != 0 || (st.st_mode & 0777) != 0600) {
        fs::remove_all(tmp_dir);
        return fail("preset with api_key must have mode 0600");
    }

    navisalt::ServePreset dst;
    if (!navisalt::load_serve_preset(preset_path.string(), dst, &err)) {
        std::fprintf(stderr, "FAIL: load_serve_preset: %s\n", err.c_str());
        fs::remove_all(tmp_dir);
        return 1;
    }
    if (dst.name != src.name || dst.model != src.model || dst.host != src.host ||
        dst.port != src.port || dst.spec != src.spec ||
        dst.temp != src.temp || dst.top_p != src.top_p || dst.top_k != src.top_k ||
        dst.presence_penalty != src.presence_penalty ||
        dst.max_seq != src.max_seq || dst.max_tokens != src.max_tokens ||
        dst.reserve_mib != src.reserve_mib || dst.threads != src.threads ||
        dst.no_think != src.no_think || dst.sieve != src.sieve ||
        dst.max_slots != src.max_slots || dst.max_queue != src.max_queue ||
        dst.kv_blocks != src.kv_blocks || dst.api_key != src.api_key) {
        fs::remove_all(tmp_dir);
        return fail("round-trip preset mismatch");
    }
    std::printf("PASS: preset save/load round-trip and 0600 permissions\n");

    // Inline comments, unquoted strings, and whitespace
    const fs::path messy_path = tmp_dir / "messy.toml";
    {
        std::ofstream out(messy_path);
        out << "  # leading comment\n"
            << "model = /tmp/my-model  # inline comment\n"
            << "host = '127.0.0.1'\n"
            << "port = 8123\n"
            << "spec = mtp\n"
            << "no_think = false\n"
            << "sieve = true\n"
            << "max_seq = 4096\n";
    }
    navisalt::ServePreset messy;
    if (!navisalt::load_serve_preset(messy_path.string(), messy, &err)) {
        std::fprintf(stderr, "FAIL: messy preset load: %s\n", err.c_str());
        fs::remove_all(tmp_dir);
        return 1;
    }
    if (messy.model != "/tmp/my-model" || messy.host != "127.0.0.1" || messy.port != 8123 ||
        messy.spec != "mtp" || messy.no_think || !messy.sieve || messy.max_seq != 4096) {
        fs::remove_all(tmp_dir);
        return fail("messy preset field mismatch");
    }
    std::printf("PASS: preset parser handles comments, quotes, and whitespace\n");

    // Invalid cases
    const fs::path bad_path = tmp_dir / "bad.toml";
    if (expect_load_fail(bad_path.string(), "spec = turbo\n", "invalid spec") != 0 ||
        expect_load_fail(bad_path.string(), "temp = 2.5\n", "temp out of range") != 0 ||
        expect_load_fail(bad_path.string(), "top_p = 0.0\n", "top_p out of range") != 0 ||
        expect_load_fail(bad_path.string(), "top_k = -1\n", "top_k out of range") != 0 ||
        expect_load_fail(bad_path.string(), "presence_penalty = 2.5\n", "presence_penalty out of range") != 0 ||
        expect_load_fail(bad_path.string(), "max_seq = 2048\nmax_tokens = 4096\n", "max_tokens > max_seq") != 0 ||
        expect_load_fail(bad_path.string(), "port = 70000\n", "port out of range") != 0 ||
        expect_load_fail(bad_path.string(), "threads = 0\n", "threads out of range") != 0 ||
        expect_load_fail(bad_path.string(), "unknown_key = 1\n", "unknown key") != 0 ||
        expect_load_fail(bad_path.string(), "no_think = maybe\n", "invalid bool") != 0) {
        fs::remove_all(tmp_dir);
        return 1;
    }
    // Non-loopback preset loaded without api_key auto-generates a key.
    {
        const char* old_env = std::getenv("NAVISALT_API_KEY");
        const std::string saved_env = old_env ? old_env : "";
        ::unsetenv("NAVISALT_API_KEY");
        const fs::path nl_path = tmp_dir / "nonloop.toml";
        {
            std::ofstream out(nl_path);
            out << "host = \"0.0.0.0\"\nport = 8080\n";
        }
        navisalt::ServePreset nl;
        const bool ok = navisalt::load_serve_preset(nl_path.string(), nl, &err);
        if (!saved_env.empty()) ::setenv("NAVISALT_API_KEY", saved_env.c_str(), 1);
        if (!ok || nl.api_key.rfind("ns_", 0) != 0 || nl.api_key.size() != 51) {
            fs::remove_all(tmp_dir);
            return fail("non-loopback preset load should auto-generate ns_ API key");
        }
    }
    // generate_api_key uniqueness and loopback helper checks.
    {
        const std::string k1 = navisalt::generate_api_key();
        const std::string k2 = navisalt::generate_api_key();
        if (k1.rfind("ns_", 0) != 0 || k1.size() != 51 || k1 == k2) {
            fs::remove_all(tmp_dir);
            return fail("generate_api_key produced invalid or duplicate key");
        }
        if (!navisalt::is_loopback_host("127.0.0.1") ||
            !navisalt::is_loopback_host("localhost") ||
            !navisalt::is_loopback_host("::1") ||
            navisalt::is_loopback_host("0.0.0.0") ||
            navisalt::is_loopback_host("192.168.1.5")) {
            fs::remove_all(tmp_dir);
            return fail("is_loopback_host classification mismatch");
        }
    }
    navisalt::ServePreset missing;
    if (navisalt::load_serve_preset((tmp_dir / "missing.toml").string(), missing, &err)) {
        fs::remove_all(tmp_dir);
        return fail("expected failure for missing preset file");
    }
    std::printf("PASS: invalid and missing presets rejected with errors\n");

    // resolve_preset_path
    const std::string by_name = navisalt::resolve_preset_path("fast");
    if (!contains(by_name, "navisalt/presets/fast.toml") && !contains(by_name, "presets/fast.toml")) {
        fs::remove_all(tmp_dir);
        return fail("resolve_preset_path by short name failed");
    }
    if (navisalt::resolve_preset_path("/tmp/custom.toml") != "/tmp/custom.toml") {
        fs::remove_all(tmp_dir);
        return fail("resolve_preset_path explicit path failed");
    }
    std::printf("PASS: resolve_preset_path works for names and explicit paths\n");

    // validate_serve_preset
    navisalt::ServePreset loop;
    loop.host = "127.0.0.1";
    if (!navisalt::validate_serve_preset(loop, &err)) {
        fs::remove_all(tmp_dir);
        return fail("loopback preset without api_key should validate");
    }
    loop.host = "0.0.0.0";
    const char* old_env = std::getenv("NAVISALT_API_KEY");
    const std::string saved_env = old_env ? old_env : "";
    ::unsetenv("NAVISALT_API_KEY");
    if (navisalt::validate_serve_preset(loop, &err)) {
        if (!saved_env.empty()) ::setenv("NAVISALT_API_KEY", saved_env.c_str(), 1);
        fs::remove_all(tmp_dir);
        return fail("non-loopback preset without api_key must fail validation");
    }
    if (!saved_env.empty()) ::setenv("NAVISALT_API_KEY", saved_env.c_str(), 1);
    std::printf("PASS: validate_serve_preset loopback/non-loopback checks\n");

    // format_serve_command
    const std::string preset_cmd = navisalt::format_serve_command(src, "/tmp/qwen-32k.toml");
    if (preset_cmd != "navisalt serve --preset /tmp/qwen-32k.toml") {
        fs::remove_all(tmp_dir);
        return fail("format_serve_command preset form mismatch");
    }
    const std::string direct_cmd = navisalt::format_serve_command(src);
    if (!contains(direct_cmd, "--port 9090") || !contains(direct_cmd, "--sam-only") ||
        !contains(direct_cmd, "--temp 1.00") || !contains(direct_cmd, "--top-p 0.90") ||
        !contains(direct_cmd, "--top-k 40") ||
        !contains(direct_cmd, "--presence-penalty 1.50") ||
        !contains(direct_cmd, "--max-seq 32768") || !contains(direct_cmd, "--max-tokens 4096") ||
        !contains(direct_cmd, "--no-think") ||
        !contains(direct_cmd, "--sieve") || contains(direct_cmd, "secret")) {
        fs::remove_all(tmp_dir);
        return fail("format_serve_command direct form mismatch or leaked secret");
    }
    std::printf("PASS: format_serve_command masks api_key and emits flags\n");

    fs::remove_all(tmp_dir);
    return 0;
}
