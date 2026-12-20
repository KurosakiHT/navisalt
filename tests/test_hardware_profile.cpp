#include "navisalt/calibrator.hpp"

#include <cstdio>
#include <exception>
#include <string>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

bool expect_rejected(const std::string& json, const char* label) {
    navisalt::HardwareProfile out;
    std::string err;
    bool result = true;
    try {
        result = navisalt::HardwareProfile::from_json(json, &out, &err);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s threw: %s\n", label, e.what());
        return false;
    } catch (...) {
        std::fprintf(stderr, "FAIL: %s threw unknown exception\n", label);
        return false;
    }
    if (result) {
        std::fprintf(stderr, "FAIL: %s was accepted\n", label);
        return false;
    }
    if (err.empty()) {
        std::fprintf(stderr, "FAIL: %s rejected without error message\n", label);
        return false;
    }
    return true;
}

} // namespace

int main() {
    // Round-trip strings with escapes handled by to_json.
    navisalt::HardwareProfile p1;
    p1.cpu_model = "Line\nBreak\rTab\t\"Quote\" \\Slash\\";
    p1.model_dir = "/models/dir\nwith\ttabs\r";
    p1.gpu_name = "GPU\bBack\fForm";
    p1.cpu_threads = 16;
    p1.dram_read_gbps = 42.25;
    p1.gpu_enabled = true;
    p1.vram_total_bytes = 17179869184ull;
    p1.total_experts = 512;
    p1.prefill_chunk_tokens = 1024;

    const std::string js = p1.to_json();
    navisalt::HardwareProfile p2;
    std::string err;
    try {
        if (!navisalt::HardwareProfile::from_json(js, &p2, &err)) {
            std::fprintf(stderr, "round-trip parse failed: %s\n", err.c_str());
            return fail("round-trip parse failed");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "e: %s\n", e.what());
        return fail("round-trip threw");
    }
    if (p2.cpu_model != p1.cpu_model || p2.model_dir != p1.model_dir ||
        p2.gpu_name != p1.gpu_name) {
        return fail("round-trip escaped string mismatch");
    }
    if (p2.cpu_threads != p1.cpu_threads || p2.dram_read_gbps != p1.dram_read_gbps ||
        p2.gpu_enabled != p1.gpu_enabled || p2.vram_total_bytes != p1.vram_total_bytes ||
        p2.total_experts != p1.total_experts ||
        p2.prefill_chunk_tokens != p1.prefill_chunk_tokens) {
        return fail("round-trip numeric mismatch");
    }

    // Unicode escapes, including surrogate pair for U+1F600.
    {
        const std::string json =
            "{\"cpu_model\": \"caf\\u00e9 \\u0041 \\uD83D\\uDE00\", "
            "\"model_dir\": \"a\\/b\\b\\f\\n\\r\\t\\\\\\\"\"}";
        navisalt::HardwareProfile p;
        std::string uerr;
        if (!navisalt::HardwareProfile::from_json(json, &p, &uerr)) {
            std::fprintf(stderr, "unicode parse failed: %s\n", uerr.c_str());
            return fail("unicode parse failed");
        }
        const std::string expected_cpu = std::string("caf") + "\xC3\xA9" + " A " +
                                         "\xF0\x9F\x98\x80";
        if (p.cpu_model != expected_cpu) return fail("unicode cpu_model mismatch");
        const std::string expected_dir = "a/b\b\f\n\r\t\\\"";
        if (p.model_dir != expected_dir) return fail("standard escape decode mismatch");
    }

    // Malformed or out-of-range numbers must return false without throwing.
    const struct {
        const char* json;
        const char* label;
    } bad_numbers[] = {
        {"{\"cpu_threads\": \"abc\"}", "non-numeric cpu_threads"},
        {"{\"cpu_threads\": -1}", "negative cpu_threads"},
        {"{\"cpu_threads\": 4294967296}", "cpu_threads uint32 overflow"},
        {"{\"cpu_threads\": 999999999999999999999999999999}", "cpu_threads huge overflow"},
        {"{\"cpu_threads\": 12abc}", "cpu_threads trailing junk"},
        {"{\"cpu_threads\": }", "cpu_threads empty token"},
        {"{\"cpu_threads\"}", "cpu_threads missing colon"},
        {"{\"cpu_threads\": ", "cpu_threads missing value"},
        {"{\"dram_read_gbps\": \"abc\"}", "non-numeric double"},
        {"{\"dram_read_gbps\": \"nan\"}", "nan double"},
        {"{\"dram_read_gbps\": \"inf\"}", "inf double"},
        {"{\"dram_read_gbps\": \"1e999\"}", "overflow double"},
        {"{\"vram_total_bytes\": 999999999999999999999999999999}", "uint64 overflow"},
        {"{\"gpu_vendor_id\": -5}", "negative gpu_vendor_id"},
        {"{\"prefill_chunk_tokens\": 4294967296}", "prefill_chunk_tokens uint32 overflow"},
        {"{\"gpu_enabled\": maybe}", "invalid boolean"},
    };
    for (const auto& tc : bad_numbers) {
        if (!expect_rejected(tc.json, tc.label)) return 1;
    }

    // Malformed strings and escapes must also fail cleanly.
    const struct {
        const char* json;
        const char* label;
    } bad_strings[] = {
        {"{\"cpu_model\": \"unterminated}", "unterminated string"},
        {"{\"cpu_model\": \"bad\\qescape\"}", "unknown escape"},
        {"{\"cpu_model\": \"bad\\u12\"}", "short \\u escape"},
        {"{\"cpu_model\": \"bad\\uZZZZ\"}", "non-hex \\u escape"},
        {"{\"cpu_model\": \"lone\\uDC00\"}", "lone low surrogate"},
        {"{\"cpu_model\": \"bad\\uD800x\"}", "incomplete surrogate pair"},
        {"{\"cpu_model\": 123}", "non-string cpu_model"},
        {"{\"cpu_model\": \"trailing\\\"", "unterminated after escape"},
    };
    for (const auto& tc : bad_strings) {
        if (!expect_rejected(tc.json, tc.label)) return 1;
    }

    // Missing fields keep defaults and map input does not throw.
    {
        navisalt::HardwareProfile p;
        if (!navisalt::HardwareProfile::from_json("{}", &p, nullptr)) {
            return fail("empty object should parse with defaults");
        }
    }

    std::printf("PASS: test_hardware_profile\n");
    return 0;
}
