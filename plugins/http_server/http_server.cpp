#include "http_server.hpp"
#include "webui_html.hpp"

#include "navisalt/hardware_probe.hpp"

#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <cfloat>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

namespace navisalt {
namespace {

// --- Minimal JSON value/parser -------------------------------------------------

struct JsonValue {
    enum Type { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT } type = NUL;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<JsonValue> array;
    std::map<std::string, JsonValue> object;

    const JsonValue* find(const std::string& key) const {
        if (type != OBJECT) return nullptr;
        const auto it = object.find(key);
        return it == object.end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : text_(text) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out, 0)) return false;
        skip_ws();
        return pos_ == text_.size();
    }

private:
    static constexpr size_t kMaxNodes = 32768;
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
            else break;
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out += static_cast<char>(cp);
        } else if (cp <= 0x7FF) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp <= 0xFFFF) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > text_.size()) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = text_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= text_.size() || text_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < text_.size()) {
            const unsigned char c = static_cast<unsigned char>(text_[pos_++]);
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= text_.size()) return false;
                const char e = text_[pos_++];
                switch (e) {
                    case '"': out += '"'; break;
                    case '\\': out += '\\'; break;
                    case '/': out += '/'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'n': out += '\n'; break;
                    case 'r': out += '\r'; break;
                    case 't': out += '\t'; break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 2 <= text_.size() &&
                            text_[pos_] == '\\' && text_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low)) return false;
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out += static_cast<char>(c);
            }
        }
        return false;
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
        size_t digits = 0;
        while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
            ++pos_;
            ++digits;
        }
        if (digits == 0) return false;
        if (pos_ < text_.size() && text_[pos_] == '.') {
            ++pos_;
            size_t frac = 0;
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
                ++pos_;
                ++frac;
            }
            if (frac == 0) return false;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
            size_t exp = 0;
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') {
                ++pos_;
                ++exp;
            }
            if (exp == 0) return false;
        }
        const std::string token = text_.substr(start, pos_ - start);
        out.type = JsonValue::NUMBER;
        out.number = std::strtod(token.c_str(), nullptr);
        return std::isfinite(out.number);
    }

    bool match_literal(const char* lit) {
        const size_t n = std::strlen(lit);
        if (text_.compare(pos_, n, lit) != 0) return false;
        pos_ += n;
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) return false;
        if (nodes_ >= kMaxNodes) return false;
        ++nodes_;
        skip_ws();
        if (pos_ >= text_.size()) return false;
        const char c = text_[pos_];
        if (c == '{') {
            ++pos_;
            out.type = JsonValue::OBJECT;
            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == '}') {
                ++pos_;
                return true;
            }
            for (;;) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos_ >= text_.size() || text_[pos_] != ':') return false;
                ++pos_;
                JsonValue value;
                if (!parse_value(value, depth + 1)) return false;
                out.object[key] = std::move(value);
                skip_ws();
                if (pos_ >= text_.size()) return false;
                if (text_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (text_[pos_] == '}') {
                    ++pos_;
                    return true;
                }
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            out.type = JsonValue::ARRAY;
            skip_ws();
            if (pos_ < text_.size() && text_[pos_] == ']') {
                ++pos_;
                return true;
            }
            for (;;) {
                JsonValue value;
                if (!parse_value(value, depth + 1)) return false;
                out.array.push_back(std::move(value));
                skip_ws();
                if (pos_ >= text_.size()) return false;
                if (text_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (text_[pos_] == ']') {
                    ++pos_;
                    return true;
                }
                return false;
            }
        }
        if (c == '"') {
            out.type = JsonValue::STRING;
            return parse_string(out.str);
        }
        if (c == 't') {
            if (!match_literal("true")) return false;
            out.type = JsonValue::BOOL;
            out.boolean = true;
            return true;
        }
        if (c == 'f') {
            if (!match_literal("false")) return false;
            out.type = JsonValue::BOOL;
            out.boolean = false;
            return true;
        }
        if (c == 'n') {
            if (!match_literal("null")) return false;
            out.type = JsonValue::NUL;
            return true;
        }
        return parse_number(out);
    }

    const std::string& text_;
    size_t pos_ = 0;
    size_t nodes_ = 0;
};

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (const char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

std::string json_stringify(const JsonValue& v) {
    switch (v.type) {
        case JsonValue::NUL:
            return "null";
        case JsonValue::BOOL:
            return v.boolean ? "true" : "false";
        case JsonValue::NUMBER: {
            if (!std::isfinite(v.number)) return "null";
            char buf[64];
            auto res = std::to_chars(buf, buf + sizeof(buf), v.number);
            if (res.ec == std::errc()) return std::string(buf, res.ptr);
            std::snprintf(buf, sizeof(buf), "%.17g", v.number);
            return std::string(buf);
        }
        case JsonValue::STRING:
            return "\"" + json_escape(v.str) + "\"";
        case JsonValue::ARRAY: {
            std::string out = "[";
            for (size_t i = 0; i < v.array.size(); ++i) {
                if (i > 0) out += ',';
                out += json_stringify(v.array[i]);
            }
            out += ']';
            return out;
        }
        case JsonValue::OBJECT: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.object) {
                if (!first) out += ',';
                first = false;
                out += "\"" + json_escape(kv.first) + "\":" + json_stringify(kv.second);
            }
            out += '}';
            return out;
        }
    }
    return "null";
}

std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string string_field(const JsonValue& obj, const char* key, const std::string& def = "") {
    const JsonValue* v = obj.find(key);
    if (!v || v->type != JsonValue::STRING) return def;
    return v->str;
}

bool int_field_in_range(const JsonValue& obj, const char* key, int min_value, int max_value,
                        int def, int* out) {
    if (out == nullptr) return false;
    const JsonValue* v = obj.find(key);
    if (!v || v->type == JsonValue::NUL) {
        if (def < min_value || def > max_value) return false;
        *out = def;
        return true;
    }
    if (v->type != JsonValue::NUMBER || !std::isfinite(v->number) ||
        std::floor(v->number) != v->number) {
        return false;
    }
    if (v->number < static_cast<double>(min_value) ||
        v->number > static_cast<double>(max_value)) {
        return false;
    }
    *out = static_cast<int>(v->number);
    return true;
}

bool float_field_in_range(const JsonValue& obj, const char* key, float def, float* out) {
    if (out == nullptr) return false;
    const JsonValue* v = obj.find(key);
    if (!v || v->type == JsonValue::NUL) {
        *out = def;
        return true;
    }
    if (v->type != JsonValue::NUMBER || !std::isfinite(v->number) ||
        v->number < -static_cast<double>(FLT_MAX) ||
        v->number > static_cast<double>(FLT_MAX)) {
        return false;
    }
    *out = static_cast<float>(v->number);
    return true;
}

bool bool_field(const JsonValue& obj, const char* key, bool def) {
    const JsonValue* v = obj.find(key);
    if (!v || v->type != JsonValue::BOOL) return def;
    return v->boolean;
}

std::string content_to_text(const JsonValue* v) {
    if (!v) return "";
    if (v->type == JsonValue::STRING) return v->str;
    if (v->type == JsonValue::ARRAY) {
        std::string out;
        for (const JsonValue& block : v->array) {
            if (block.type == JsonValue::STRING) {
                if (!out.empty()) out += '\n';
                out += block.str;
            } else if (block.type == JsonValue::OBJECT) {
                const JsonValue* text = block.find("text");
                if (text && text->type == JsonValue::STRING) {
                    if (!out.empty()) out += '\n';
                    out += text->str;
                }
            }
        }
        return out;
    }
    return "";
}

std::string flatten_prompt(const JsonValue& root, const std::vector<std::pair<std::string, std::string>>& prefix) {
    std::string prompt;
    auto append_part = [&prompt](const std::string& role, const std::string& text) {
        if (text.empty()) return;
        if (!prompt.empty()) prompt += '\n';
        if (!role.empty()) {
            prompt += role;
            prompt += ": ";
        }
        prompt += text;
    };

    for (const auto& part : prefix) append_part(part.first, part.second);

    const JsonValue* system = root.find("system");
    if (system) {
        const std::string sys_text = content_to_text(system);
        if (!sys_text.empty()) append_part("system", sys_text);
    }

    const JsonValue* messages = root.find("messages");
    if (messages && messages->type == JsonValue::ARRAY) {
        for (const JsonValue& msg : messages->array) {
            if (msg.type != JsonValue::OBJECT) continue;
            const std::string role = string_field(msg, "role", "user");
            const std::string text = content_to_text(msg.find("content"));
            append_part(role, text);
        }
    }
    return prompt;
}

bool parse_chat_request(const std::string& body, ChatRequest::ApiStyle style,
                        int max_tokens_limit, int default_max_tokens, float default_temp,
                        ChatRequest& req) {
    if (max_tokens_limit <= 0) return false;
    JsonValue root;
    JsonParser parser(body);
    if (!parser.parse(root) || root.type != JsonValue::OBJECT) return false;
    const JsonValue* messages = root.find("messages");
    if (!messages || messages->type != JsonValue::ARRAY) return false;

    req = ChatRequest{};
    req.api_style = style;
    req.model = string_field(root, "model");
    const JsonValue* mt = root.find("max_tokens");
    const bool has_mt = mt && mt->type != JsonValue::NUL;
    if (!int_field_in_range(root, has_mt ? "max_tokens" : "max_completion_tokens",
                            1, max_tokens_limit, default_max_tokens, &req.max_tokens)) {
        return false;
    }
    if (!float_field_in_range(root, "temperature", default_temp, &req.temperature)) return false;
    if (const JsonValue* eff = root.find("reasoning_effort")) {
        if (eff->type != JsonValue::NUL) {
            if (eff->type != JsonValue::STRING) return false;
            const std::string& e = eff->str;
            if (!e.empty() && e != "off" && e != "none" && e != "low" && e != "medium" &&
                e != "high") {
                return false;
            }
            req.reasoning_effort = e;
        }
    }
    req.stream = bool_field(root, "stream", false);
    req.prompt = flatten_prompt(root, {});

    if (const JsonValue* system = root.find("system")) {
        const std::string sys_text = content_to_text(system);
        if (!sys_text.empty()) {
            ChatMessage sm;
            sm.role = "system";
            sm.content = sys_text;
            req.messages.push_back(std::move(sm));
        }
    }
    for (const JsonValue& msg : messages->array) {
        if (msg.type != JsonValue::OBJECT) continue;
        ChatMessage cm;
        cm.role = string_field(msg, "role", "user");
        cm.content = content_to_text(msg.find("content"));
        cm.tool_call_id = string_field(msg, "tool_call_id");
        cm.name = string_field(msg, "name");
        if (const JsonValue* tcs = msg.find("tool_calls"); tcs && tcs->type == JsonValue::ARRAY) {
            for (const JsonValue& tc_val : tcs->array) {
                if (tc_val.type != JsonValue::OBJECT) continue;
                ToolCall tc;
                tc.id = string_field(tc_val, "id");
                if (const JsonValue* fn = tc_val.find("function"); fn && fn->type == JsonValue::OBJECT) {
                    tc.name = string_field(*fn, "name");
                    if (const JsonValue* args = fn->find("arguments")) {
                        if (args->type == JsonValue::STRING) tc.arguments = args->str;
                        else if (args->type != JsonValue::NUL) tc.arguments = json_stringify(*args);
                    }
                }
                if (tc.arguments.empty()) tc.arguments = "{}";
                if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
            }
        }
        req.messages.push_back(std::move(cm));
    }
    if (const JsonValue* tools = root.find("tools"); tools && tools->type == JsonValue::ARRAY && !tools->array.empty()) {
        req.has_tools = true;
        for (const JsonValue& tool : tools->array) {
            if (!req.tools_json.empty()) req.tools_json += '\n';
            req.tools_json += json_stringify(tool);
        }
    }
    return true;
}

int estimate_tokens(const std::string& text) {
    int count = 0;
    bool in_word = false;
    for (const char c : text) {
        const bool space = (c == ' ' || c == '\n' || c == '\t' || c == '\r');
        if (!space && !in_word) {
            ++count;
            in_word = true;
        } else if (space) {
            in_word = false;
        }
    }
    return count > 0 ? count : 1;
}

bool send_all(int fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

std::string anthropic_stop_reason(const std::string& stop) {
    if (stop.empty() || stop == "stop") return "end_turn";
    return stop;
}

bool constant_time_equal(const std::string& a, const std::string& b) {
    unsigned char diff = a.size() == b.size() ? 0 : 1;
    const size_t n = a.size() > b.size() ? a.size() : b.size();
    for (size_t i = 0; i < n; ++i) {
        const unsigned char ca =
            i < a.size() ? static_cast<unsigned char>(a[i]) : static_cast<unsigned char>(0);
        const unsigned char cb =
            i < b.size() ? static_cast<unsigned char>(b[i]) : static_cast<unsigned char>(0);
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0;
}

} // namespace

std::string format_qwen_chatml(const ChatRequest& req, bool enable_think,
                               const std::string& effort_hint) {
    std::string sys_combined;
    for (const ChatMessage& m : req.messages) {
        if (m.role != "system" || m.content.empty()) continue;
        if (!sys_combined.empty()) sys_combined += "\n\n";
        sys_combined += m.content;
    }
    if (req.has_tools && !req.tools_json.empty()) {
        if (!sys_combined.empty()) sys_combined += "\n\n";
        sys_combined +=
            "# Tools\n\n"
            "You have access to the following functions:\n\n"
            "<tools>\n" + req.tools_json + "\n</tools>\n\n"
            "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n"
            "<function=example_function_name>\n"
            "<parameter=example_parameter_1>\n"
            "value_1\n"
            "</parameter>\n"
            "<parameter=example_parameter_2>\n"
            "value_2\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>\n\n"
            "<IMPORTANT>\n"
            "Reminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
            "- Required parameters MUST be specified\n"
            "- When calling a tool, emit <tool_call> immediately after </think> with NO preceding prose, summary, or narration (never write \"Reading/Writing ... now.\" without emitting <tool_call>)\n"
            "- STOP immediately after </tool_call> and wait for <tool_response>. NEVER invent or write <tool_response> or <tool_results> yourself.\n"
            "</IMPORTANT>";
    }

    std::string out;
    out.reserve(req.prompt.size() + sys_combined.size() + 256);
    if (!sys_combined.empty()) {
        out += "<|im_start|>system\n";
        out += sys_combined;
        out += "<|im_end|>\n";
    }

    int last_user_idx = -1;
    for (size_t i = 0; i < req.messages.size(); ++i) {
        if (req.messages[i].role == "user") last_user_idx = static_cast<int>(i);
    }

    for (size_t i = 0; i < req.messages.size(); ++i) {
        const ChatMessage& m = req.messages[i];
        if (m.role == "system") continue;

        if (m.role == "tool") {
            out += "<|im_start|>user\n";
            bool first_tool = true;
            while (i < req.messages.size() && req.messages[i].role == "tool") {
                if (!first_tool) out += '\n';
                first_tool = false;
                out += "<tool_response>\n";
                out += req.messages[i].content;
                out += "\n</tool_response>";
                ++i;
            }
            out += "<|im_end|>\n";
            --i;
            continue;
        }

        if (m.role == "assistant") {
            out += "<|im_start|>assistant\n";
            out += m.content;
            for (const ToolCall& tc : m.tool_calls) {
                if (!m.content.empty() || out.back() != '\n') out += '\n';
                out += "<tool_call>\n<function=";
                out += tc.name;
                out += ">\n";
                JsonValue parsed_args;
                JsonParser parser(tc.arguments);
                if (parser.parse(parsed_args) && parsed_args.type == JsonValue::OBJECT) {
                    for (const auto& kv : parsed_args.object) {
                        out += "<parameter=";
                        out += kv.first;
                        out += ">\n";
                        if (kv.second.type == JsonValue::STRING) out += kv.second.str;
                        else out += json_stringify(kv.second);
                        out += "\n</parameter>\n";
                    }
                } else if (!tc.arguments.empty()) {
                    out += tc.arguments;
                    out += '\n';
                }
                out += "</function>\n</tool_call>";
            }
            out += "<|im_end|>\n";
            continue;
        }

        out += "<|im_start|>user\n";
        if (static_cast<int>(i) == last_user_idx && !effort_hint.empty()) {
            out += effort_hint;
        }
        out += m.content;
        out += "<|im_end|>\n";
    }

    out += "<|im_start|>assistant\n";
    out += enable_think ? "<think>" : "<think>\n\n</think>\n\n";
    return out;
}

bool parse_qwen_tool_call(const std::string& inner, ToolCall* out) {
    if (!out) return false;
    *out = ToolCall{};
    const std::string s = trim_ws(inner);
    if (s.empty()) return false;

    auto append_param = [](std::string& args_json, bool& first_param, const std::string& key,
                           std::string val) {
        if (!val.empty() && val.front() == '\r') val.erase(0, 1);
        if (!val.empty() && val.front() == '\n') val.erase(0, 1);
        if (!val.empty() && val.back() == '\n') val.pop_back();
        if (!val.empty() && val.back() == '\r') val.pop_back();
        if (key.empty()) return;
        if (!first_param) args_json += ',';
        first_param = false;
        args_json += "\"" + json_escape(key) + "\":";
        const std::string vt = trim_ws(val);
        bool emit_raw = false;
        if (!vt.empty() &&
            (vt.front() == '{' || vt.front() == '[' || vt == "true" || vt == "false" ||
             vt == "null")) {
            JsonValue jv;
            JsonParser jp(vt);
            if (jp.parse(jv)) {
                args_json += json_stringify(jv);
                emit_raw = true;
            }
        }
        if (!emit_raw) {
            args_json += "\"" + json_escape(val) + "\"";
        }
    };

    auto parse_eq_params = [&](const std::string& body, size_t start_pos, std::string& args_json,
                               bool& first_param) {
        size_t pos = start_pos;
        const std::string param_open = "<parameter=";
        const std::string param_close = "</parameter>";
        while (true) {
            const size_t p_pos = body.find(param_open, pos);
            if (p_pos == std::string::npos) break;
            const size_t key_start = p_pos + param_open.size();
            const size_t key_end = body.find('>', key_start);
            if (key_end == std::string::npos) break;
            const std::string key = trim_ws(body.substr(key_start, key_end - key_start));
            const size_t val_start = key_end + 1;
            const size_t val_end = body.find(param_close, val_start);
            if (val_end == std::string::npos) break;
            append_param(args_json, first_param, key, body.substr(val_start, val_end - val_start));
            pos = val_end + param_close.size();
        }
    };

    // Format A: Qwen XML <function=NAME>...<parameter=KEY>VAL</parameter>...</function>
    const std::string fn_open = "<function=";
    const size_t fn_pos = s.find(fn_open);
    if (fn_pos != std::string::npos) {
        const size_t name_start = fn_pos + fn_open.size();
        const size_t name_end = s.find('>', name_start);
        if (name_end == std::string::npos) return false;
        out->name = trim_ws(s.substr(name_start, name_end - name_start));
        if (out->name.empty()) return false;

        const size_t fn_close = s.find("</function>", name_end + 1);
        const std::string body =
            s.substr(name_end + 1,
                     fn_close == std::string::npos ? std::string::npos : (fn_close - name_end - 1));

        std::string args_json = "{";
        bool first_param = true;
        parse_eq_params(body, 0, args_json, first_param);
        args_json += '}';
        out->arguments = std::move(args_json);
        return true;
    }

    // Format A2: Missing <function= typo recovery: <parameter=TOOL>\nKEY>\nVAL</parameter>...
    const std::string param_open = "<parameter=";
    const std::string param_close = "</parameter>";
    const size_t first_p = s.find(param_open);
    if (first_p != std::string::npos) {
        const size_t name_start = first_p + param_open.size();
        const size_t name_end = s.find('>', name_start);
        if (name_end != std::string::npos) {
            const size_t val_start = name_end + 1;
            const size_t val_end = s.find(param_close, val_start);
            if (val_end != std::string::npos) {
                const std::string tool_name = trim_ws(s.substr(name_start, name_end - name_start));
                const std::string first_body = s.substr(val_start, val_end - val_start);
                size_t line_start = 0;
                while (line_start < first_body.size() &&
                       (first_body[line_start] == '\r' || first_body[line_start] == '\n' ||
                        first_body[line_start] == ' ' || first_body[line_start] == '\t')) {
                    ++line_start;
                }
                const size_t nl = first_body.find('\n', line_start);
                std::string first_line =
                    trim_ws(first_body.substr(line_start, nl == std::string::npos
                                                              ? std::string::npos
                                                              : (nl - line_start)));
                if (!tool_name.empty() && first_line.size() >= 2 && first_line.back() == '>') {
                    const std::string key = first_line.substr(0, first_line.size() - 1);
                    bool valid_key = true;
                    for (char ch : key) {
                        const unsigned char c = static_cast<unsigned char>(ch);
                        if (!std::isalnum(c) && ch != '_') {
                            valid_key = false;
                            break;
                        }
                    }
                    if (valid_key) {
                        out->name = tool_name;
                        const std::string first_val =
                            (nl == std::string::npos) ? "" : first_body.substr(nl + 1);
                        std::string args_json = "{";
                        bool first_param = true;
                        append_param(args_json, first_param, key, first_val);
                        parse_eq_params(s, val_end + param_close.size(), args_json, first_param);
                        args_json += '}';
                        out->arguments = std::move(args_json);
                        return true;
                    }
                }
            }
        }
    }

    // Format B: Anthropic-style <invoke name="TOOL"><parameter name="KEY">VAL</parameter></invoke>
    const size_t inv_pos = s.find("<invoke");
    if (inv_pos != std::string::npos) {
        const size_t inv_end = s.find('>', inv_pos);
        if (inv_end != std::string::npos) {
            const std::string hdr = s.substr(inv_pos, inv_end - inv_pos);
            const size_t name_attr = hdr.find("name=\"");
            if (name_attr != std::string::npos) {
                const size_t ns = name_attr + 6;
                const size_t ne = hdr.find('"', ns);
                if (ne != std::string::npos) {
                    out->name = trim_ws(hdr.substr(ns, ne - ns));
                    if (!out->name.empty()) {
                        const size_t inv_close = s.find("</invoke>", inv_end + 1);
                        const std::string body =
                            s.substr(inv_end + 1, inv_close == std::string::npos
                                                      ? std::string::npos
                                                      : (inv_close - inv_end - 1));
                        std::string args_json = "{";
                        bool first_param = true;
                        size_t pos = 0;
                        while (true) {
                            const size_t p_pos = body.find("<parameter", pos);
                            if (p_pos == std::string::npos) break;
                            const size_t p_end = body.find('>', p_pos);
                            if (p_end == std::string::npos) break;
                            const std::string phdr = body.substr(p_pos, p_end - p_pos);
                            const size_t kn = phdr.find("name=\"");
                            if (kn == std::string::npos) break;
                            const size_t ks = kn + 6;
                            const size_t ke = phdr.find('"', ks);
                            if (ke == std::string::npos) break;
                            const std::string key = trim_ws(phdr.substr(ks, ke - ks));
                            const size_t val_end = body.find(param_close, p_end + 1);
                            if (val_end == std::string::npos) break;
                            append_param(args_json, first_param, key,
                                         body.substr(p_end + 1, val_end - (p_end + 1)));
                            pos = val_end + param_close.size();
                        }
                        args_json += '}';
                        out->arguments = std::move(args_json);
                        return true;
                    }
                }
            }
        }
    }

    // Format C: JSON fallback {"name":"...","arguments":{...}}
    if (s.front() == '{') {
        JsonValue root;
        JsonParser parser(s);
        if (!parser.parse(root) || root.type != JsonValue::OBJECT) return false;
        out->name = string_field(root, "name");
        if (out->name.empty()) return false;
        if (const JsonValue* args = root.find("arguments")) {
            if (args->type == JsonValue::STRING) out->arguments = args->str;
            else if (args->type != JsonValue::NUL) out->arguments = json_stringify(*args);
        }
        if (out->arguments.empty()) out->arguments = "{}";
        return true;
    }
    return false;
}

HttpServer::HttpServer(std::string host, int port, std::string model_id, GenerateFn gen_fn,
                       std::string api_key, int max_tokens_limit,
                       float default_temp, float default_top_p, int default_top_k,
                       int default_max_tokens, bool default_no_think,
                       float default_presence_penalty)
    : host_(std::move(host)),
      port_(port),
      model_id_(std::move(model_id)),
      gen_fn_(std::move(gen_fn)),
      api_key_(std::move(api_key)),
      max_tokens_limit_(max_tokens_limit > 0 ? max_tokens_limit : 2048),
      default_max_tokens_(default_max_tokens > 0
                              ? (default_max_tokens < max_tokens_limit_ ? default_max_tokens
                                                                       : max_tokens_limit_)
                              : (max_tokens_limit_ < 256 ? max_tokens_limit_ : 256)),
      default_temp_(default_temp),
      default_top_p_(default_top_p),
      default_top_k_(default_top_k),
      default_presence_penalty_(default_presence_penalty),
      default_no_think_(default_no_think) {}

void HttpServer::set_runtime_config_callback(RuntimeConfigFn fn) {
    std::lock_guard<std::mutex> lock(cfg_mutex_);
    runtime_cfg_fn_ = std::move(fn);
}

void HttpServer::set_telemetry_callback(TelemetryFn fn) {
    std::lock_guard<std::mutex> lock(cfg_mutex_);
    telemetry_fn_ = std::move(fn);
}

HttpServer::~HttpServer() {
    stop();
}

bool HttpServer::start() {
    if (running_.load()) return true;

    struct addrinfo hints {};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port_str = std::to_string(port_);
    struct addrinfo* res = nullptr;
    const char* node = host_.empty() ? nullptr : host_.c_str();
    if (::getaddrinfo(node, port_str.c_str(), &hints, &res) != 0 || !res) return false;

    int fd = -1;
    for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) return false;

    struct sockaddr_in addr {};
    socklen_t addr_len = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&addr), &addr_len) != 0) {
        ::close(fd);
        return false;
    }
    const bool loopback_bind = ((ntohl(addr.sin_addr.s_addr) >> 24) == 127);
    if (api_key_.empty() && !loopback_bind) {
        ::close(fd);
        return false;
    }
    bound_port_ = static_cast<int>(ntohs(addr.sin_port));

    if (::listen(fd, 128) != 0) {
        ::close(fd);
        return false;
    }

    listen_fd_ = fd;
    running_.store(true);
    try {
        workers_.reserve(kWorkerThreads);
        for (size_t i = 0; i < kWorkerThreads; ++i) {
            workers_.emplace_back([this] { worker_loop(); });
        }
        accept_thread_ = std::thread([this] { accept_loop(); });
    } catch (const std::exception&) {
        running_.store(false);
        queue_cv_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
        workers_.clear();
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        return false;
    }
    return true;
}

void HttpServer::stop() {
    running_.store(false);
    if (accept_thread_.joinable()) accept_thread_.join();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        for (const int client : client_fds_) ::shutdown(client, SHUT_RDWR);
    }
    queue_cv_.notify_all();
    for (auto& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    workers_.clear();
    std::deque<int> leftover;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        leftover.swap(pending_fds_);
    }
    for (const int fd : leftover) {
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            if (client_fds_.erase(fd) > 0) {
                metrics_.active_connections.fetch_sub(1);
            }
        }
        ::close(fd);
    }
}

void HttpServer::accept_loop() {
    while (running_.load()) {
        struct pollfd pfd {};
        pfd.fd = listen_fd_;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 200);
        if (pr <= 0) continue;
        if ((pfd.revents & POLLIN) == 0) continue;

        struct sockaddr_in addr {};
        socklen_t addr_len = sizeof(addr);
        const int client = ::accept(listen_fd_, reinterpret_cast<struct sockaddr*>(&addr), &addr_len);
        if (client < 0) {
            if (errno == EINTR) continue;
            if (!running_.load()) break;
            continue;
        }
        struct timeval tv {};
        tv.tv_sec = 5;
        tv.tv_usec = 0;
        ::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        bool queued = false;
        {
            std::lock_guard<std::mutex> queue_lock(queue_mutex_);
            if (pending_fds_.size() < kMaxPendingConnections) {
                {
                    std::lock_guard<std::mutex> lock(clients_mutex_);
                    client_fds_.insert(client);
                }
                metrics_.active_connections.fetch_add(1);
                pending_fds_.push_back(client);
                queue_cv_.notify_one();
                queued = true;
            }
        }
        if (!queued) {
            send_error(client, 503, "Service Unavailable", "connection queue full");
            ::close(client);
        }
    }
}

void HttpServer::worker_loop() {
    for (;;) {
        int fd = -1;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this] {
                return !pending_fds_.empty() || !running_.load();
            });
            if (pending_fds_.empty()) {
                if (!running_.load()) return;
                continue;
            }
            fd = pending_fds_.front();
            pending_fds_.pop_front();
        }
        handle_client(fd);
    }
}

bool HttpServer::authorized(const std::map<std::string, std::string>& headers) const {
    if (api_key_.empty()) return true;
    const auto auth_it = headers.find("authorization");
    if (auth_it != headers.end()) {
        const std::string& value = auth_it->second;
        if (value.size() > 7 && value[6] == ' ') {
            static constexpr char kBearer[] = "bearer";
            bool bearer = true;
            for (size_t i = 0; i < 6; ++i) {
                char c = value[i];
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (c != kBearer[i]) {
                    bearer = false;
                    break;
                }
            }
            if (bearer && constant_time_equal(value.substr(7), api_key_)) return true;
        }
    }
    const auto key_it = headers.find("x-api-key");
    if (key_it != headers.end() && constant_time_equal(key_it->second, api_key_)) return true;
    return false;
}

void HttpServer::handle_client(int fd) {
    std::string buffer;
    char chunk[4096];
    size_t header_end = std::string::npos;
    bool bad = false;

    while ((header_end = buffer.find("\r\n\r\n")) == std::string::npos) {
        if (buffer.size() > 65536) {
            bad = true;
            break;
        }
        const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        buffer.append(chunk, static_cast<size_t>(n));
    }

    auto cleanup = [this, fd]() {
        {
            std::lock_guard<std::mutex> lock(clients_mutex_);
            client_fds_.erase(fd);
        }
        metrics_.active_connections.fetch_sub(1);
        ::close(fd);
    };

    if (bad) {
        send_error(fd, 400, "Bad Request", "request headers too large");
        cleanup();
        return;
    }
    if (header_end == std::string::npos) {
        cleanup();
        return;
    }

    const std::string headers = buffer.substr(0, header_end);
    const size_t line_end = headers.find("\r\n");
    const std::string request_line = line_end == std::string::npos ? headers : headers.substr(0, line_end);

    const size_t sp1 = request_line.find(' ');
    const size_t sp2 = sp1 == std::string::npos ? std::string::npos : request_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        send_error(fd, 400, "Bad Request", "malformed request line");
        cleanup();
        return;
    }
    const std::string method = request_line.substr(0, sp1);
    std::string target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string version = request_line.substr(sp2 + 1);
    if (method.empty() || target.empty() || version.rfind("HTTP/", 0) != 0) {
        send_error(fd, 400, "Bad Request", "malformed request line");
        cleanup();
        return;
    }
    const size_t qmark = target.find('?');
    if (qmark != std::string::npos) target.resize(qmark);

    std::map<std::string, std::string> header_map;
    size_t pos = line_end == std::string::npos ? headers.size() : line_end + 2;
    while (pos < headers.size()) {
        const size_t next = headers.find("\r\n", pos);
        const std::string line = next == std::string::npos ? headers.substr(pos)
                                                           : headers.substr(pos, next - pos);
        pos = next == std::string::npos ? headers.size() : next + 2;
        if (line.empty()) continue;
        const size_t colon = line.find(':');
        if (colon == std::string::npos) {
            send_error(fd, 400, "Bad Request", "malformed header");
            cleanup();
            return;
        }
        std::string key = line.substr(0, colon);
        for (char& c : key) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        std::string value = line.substr(colon + 1);
        size_t vstart = 0;
        while (vstart < value.size() && (value[vstart] == ' ' || value[vstart] == '\t')) ++vstart;
        size_t vend = value.size();
        while (vend > vstart && (value[vend - 1] == ' ' || value[vend - 1] == '\t')) --vend;
        header_map[key] = value.substr(vstart, vend - vstart);
    }

    // /, /index.html, and /health stay unauthenticated for browser UI and liveness
    // probes; every other endpoint requires the configured API key.
    const bool public_get =
        (method == "GET") && (target == "/health" || target == "/" || target == "/index.html");
    if (!api_key_.empty() && !public_get && !authorized(header_map)) {
        send_error(fd, 401, "Unauthorized", "invalid or missing API key");
        cleanup();
        return;
    }

    size_t content_length = 0;
    const auto cl_it = header_map.find("content-length");
    if (cl_it != header_map.end()) {
        if (cl_it->second.empty() || cl_it->second.size() > 12) {
            send_error(fd, 400, "Bad Request", "invalid Content-Length");
            cleanup();
            return;
        }
        for (const char c : cl_it->second) {
            if (c < '0' || c > '9') {
                send_error(fd, 400, "Bad Request", "invalid Content-Length");
                cleanup();
                return;
            }
            content_length = content_length * 10 + static_cast<size_t>(c - '0');
        }
    }
    if (content_length > 16u * 1024u * 1024u) {
        send_error(fd, 413, "Payload Too Large", "request body too large");
        cleanup();
        return;
    }

    std::string body = buffer.substr(header_end + 4);
    while (body.size() < content_length) {
        const ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        body.append(chunk, static_cast<size_t>(n));
    }
    if (body.size() < content_length) {
        send_error(fd, 400, "Bad Request", "incomplete request body");
        cleanup();
        return;
    }
    if (body.size() > content_length) body.resize(content_length);

    handle_request(fd, method, target, body);
    cleanup();
}

void HttpServer::finish_status(int status) {
    metrics_.requests_total.fetch_add(1);
    if (status >= 200 && status < 300) metrics_.requests_ok.fetch_add(1);
    else metrics_.requests_error.fetch_add(1);
}

void HttpServer::send_response(int fd, int status, const char* reason, const char* content_type,
                               const std::string& body) {
    std::string resp;
    resp.reserve(body.size() + 256);
    resp += "HTTP/1.1 ";
    resp += std::to_string(status);
    resp += " ";
    resp += reason;
    resp += "\r\nContent-Type: ";
    resp += content_type;
    resp += "\r\nContent-Length: ";
    resp += std::to_string(body.size());
    resp += "\r\nConnection: close\r\n\r\n";
    resp += body;
    send_all(fd, resp);
    finish_status(status);
}

void HttpServer::send_error(int fd, int status, const char* reason, const std::string& message) {
    const std::string body = std::string("{\"error\":{\"message\":\"") + json_escape(message) +
                             "\",\"type\":\"invalid_request_error\",\"code\":" +
                             std::to_string(status) + "}}";
    send_response(fd, status, reason, "application/json", body);
}

bool HttpServer::generate(const ChatRequest& req,
                          const std::function<bool(const GenerationChunk&)>& on_chunk,
                          std::string& out_text, int& prompt_tokens, int& completion_tokens,
                          std::string& stop_reason, std::string* out_reasoning,
                          std::vector<ToolCall>* out_tool_calls) {
    out_text.clear();
    if (out_reasoning) out_reasoning->clear();
    if (out_tool_calls) out_tool_calls->clear();
    prompt_tokens = 0;
    completion_tokens = 0;
    stop_reason.clear();
    if (!gen_fn_) return false;

    bool client_ok = true;
    auto emit = [&](const GenerationChunk& chunk) -> bool {
        if (!chunk.text.empty()) out_text += chunk.text;
        if (out_reasoning && !chunk.reasoning.empty()) *out_reasoning += chunk.reasoning;
        if (out_tool_calls && !chunk.tool_calls.empty()) {
            out_tool_calls->insert(out_tool_calls->end(), chunk.tool_calls.begin(),
                                   chunk.tool_calls.end());
        }
        if (chunk.prompt_tokens > 0) prompt_tokens = chunk.prompt_tokens;
        if (chunk.completion_tokens > 0) completion_tokens = chunk.completion_tokens;
        if (!chunk.stop_reason.empty()) stop_reason = chunk.stop_reason;
        if (!client_ok) return false;
        if (on_chunk && !on_chunk(chunk)) {
            client_ok = false;
            return false;
        }
        return true;
    };

    const bool ok = gen_fn_(req, emit);
    if (stop_reason.empty()) stop_reason = "stop";
    if (prompt_tokens <= 0) prompt_tokens = estimate_tokens(req.prompt);
    if (completion_tokens <= 0) {
        completion_tokens = estimate_tokens(out_reasoning ? (*out_reasoning + out_text) : out_text);
    }
    return ok && client_ok;
}

void HttpServer::handle_request(int fd, const std::string& method, const std::string& path,
                                const std::string& body) {
    if (path == "/" || path == "/index.html") {
        if (method != "GET") {
            send_error(fd, 405, "Method Not Allowed", "method not allowed");
            return;
        }
        send_response(fd, 200, "OK", "text/html; charset=utf-8", kWebUiHtml);
        return;
    }
    if (path == "/health") {
        if (method != "GET") {
            send_error(fd, 405, "Method Not Allowed", "method not allowed");
            return;
        }
        handle_health(fd);
        return;
    }
    if (path == "/metrics") {
        if (method != "GET") {
            send_error(fd, 405, "Method Not Allowed", "method not allowed");
            return;
        }
        handle_metrics(fd);
        return;
    }
    if (path == "/v1/models") {
        if (method != "GET") {
            send_error(fd, 405, "Method Not Allowed", "method not allowed");
            return;
        }
        handle_models(fd);
        return;
    }
    if (path == "/v1/runtime/config") {
        if (method != "POST") {
            send_error(fd, 405, "Method Not Allowed", "method not allowed");
            return;
        }
        handle_runtime_config(fd, body);
        return;
    }
    if (path == "/v1/chat/completions") {
        if (method != "POST") {
            send_error(fd, 405, "Method Not Allowed", "method not allowed");
            return;
        }
        metrics_.openai_requests.fetch_add(1);
        handle_chat_completions(fd, body);
        return;
    }
    if (path == "/v1/messages") {
        if (method != "POST") {
            send_error(fd, 405, "Method Not Allowed", "method not allowed");
            return;
        }
        metrics_.anthropic_requests.fetch_add(1);
        handle_messages(fd, body);
        return;
    }
    send_error(fd, 404, "Not Found", "unknown endpoint");
}

void HttpServer::handle_health(int fd) {
    const ProcessMemStats mem = probe_process_mem();
    uint64_t evicted_kib = 0;
    if (!read_amd_evicted_vram_kib(&evicted_kib)) evicted_kib = 0;
    uint64_t vram_used_mib = 0;
    uint64_t vram_total_mib = 0;
    {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
            const auto dev = entry.path() / "device";
            uint64_t u = 0, t = 0;
            std::ifstream fu(dev / "mem_info_vram_used");
            std::ifstream ft(dev / "mem_info_vram_total");
            if ((fu >> u) && (ft >> t) && t > 0) {
                vram_used_mib = u / (1024ull * 1024ull);
                vram_total_mib = t / (1024ull * 1024ull);
                break;
            }
        }
    }
    float d_temp = 0.0f, d_top_p = 0.95f, d_pres = 0.0f;
    int d_top_k = 20, d_max_tok = 256;
    bool d_no_think = false;
    TelemetryFn tf;
    {
        std::lock_guard<std::mutex> lock(cfg_mutex_);
        d_temp = default_temp_;
        d_top_p = default_top_p_;
        d_top_k = default_top_k_;
        d_pres = default_presence_penalty_;
        d_max_tok = default_max_tokens_;
        d_no_think = default_no_think_;
        tf = telemetry_fn_;
    }
    LiveTelemetry lt;
    if (tf) lt = tf();
    char tbuf[512];
    std::snprintf(tbuf, sizeof(tbuf),
                  ",\"default_temp\":%.2f,\"top_p\":%.2f,\"top_k\":%d,\"presence_penalty\":%.2f,"
                  "\"max_seq\":%d,\"max_tokens\":%d,\"no_think\":%s"
                  ",\"phase\":%d,\"prefill_done\":%d,\"prefill_total\":%d,\"prefill_cached\":%d"
                  ",\"decode_done\":%d,\"decode_limit\":%d,\"context_used\":%d"
                  ",\"kv_vram_cap\":%d,\"kv_spilled\":%s,\"vram_experts\":%d,\"live_tok_s\":%.1f"
                  ",\"vram_used_mib\":%llu,\"vram_total_mib\":%llu",
                  static_cast<double>(d_temp), static_cast<double>(d_top_p),
                  d_top_k, static_cast<double>(d_pres), max_tokens_limit_, d_max_tok,
                  d_no_think ? "true" : "false",
                  lt.phase, lt.prefill_done, lt.prefill_total, lt.prefill_cached,
                  lt.decode_done, lt.decode_limit, lt.context_used,
                  lt.kv_vram_cap, lt.kv_spilled ? "true" : "false",
                  lt.vram_experts, static_cast<double>(lt.live_tok_s),
                  static_cast<unsigned long long>(vram_used_mib),
                  static_cast<unsigned long long>(vram_total_mib));
    std::string body = "{\"status\":\"ok\",\"model\":\"" + json_escape(model_id_) +
                       "\",\"vm_rss_kb\":" + std::to_string(mem.vm_rss_kb) +
                       ",\"vm_swap_kb\":" + std::to_string(mem.vm_swap_kb) +
                       ",\"amd_evicted_vram_kib\":" + std::to_string(evicted_kib) + tbuf + "}";
    send_response(fd, 200, "OK", "application/json", body);
}

void HttpServer::handle_runtime_config(int fd, const std::string& body) {
    JsonValue root;
    JsonParser parser(body);
    if (!parser.parse(root) || root.type != JsonValue::OBJECT) {
        send_error(fd, 400, "Bad Request", "invalid JSON runtime config");
        return;
    }
    RuntimeConfig next;
    RuntimeConfigFn cb;
    {
        std::lock_guard<std::mutex> lock(cfg_mutex_);
        next.default_temp = default_temp_;
        next.top_p = default_top_p_;
        next.top_k = default_top_k_;
        next.presence_penalty = default_presence_penalty_;
        next.max_tokens = default_max_tokens_;
        next.no_think = default_no_think_;

        if (const JsonValue* v = root.find("default_temp")) {
            if (v->type != JsonValue::NUMBER || !std::isfinite(v->number) ||
                v->number < 0.0 || v->number > 2.0) {
                send_error(fd, 400, "Bad Request", "default_temp must be in 0.0..2.0");
                return;
            }
            next.default_temp = static_cast<float>(v->number);
        }
        if (const JsonValue* v = root.find("top_p")) {
            if (v->type != JsonValue::NUMBER || !std::isfinite(v->number) ||
                v->number <= 0.0 || v->number > 1.0) {
                send_error(fd, 400, "Bad Request", "top_p must be in (0.0, 1.0]");
                return;
            }
            next.top_p = static_cast<float>(v->number);
        }
        if (const JsonValue* v = root.find("top_k")) {
            if (v->type != JsonValue::NUMBER || !std::isfinite(v->number) ||
                std::floor(v->number) != v->number || v->number < 0.0 ||
                v->number > static_cast<double>(INT_MAX)) {
                send_error(fd, 400, "Bad Request", "top_k must be >= 0");
                return;
            }
            next.top_k = static_cast<int>(v->number);
        }
        if (const JsonValue* v = root.find("presence_penalty")) {
            if (v->type != JsonValue::NUMBER || !std::isfinite(v->number) ||
                v->number < 0.0 || v->number > 2.0) {
                send_error(fd, 400, "Bad Request", "presence_penalty must be in 0.0..2.0");
                return;
            }
            next.presence_penalty = static_cast<float>(v->number);
        }
        if (const JsonValue* v = root.find("max_tokens")) {
            if (v->type != JsonValue::NUMBER || !std::isfinite(v->number) ||
                std::floor(v->number) != v->number || v->number < 1.0 ||
                v->number > static_cast<double>(max_tokens_limit_)) {
                send_error(fd, 400, "Bad Request", "max_tokens must be in 1..max_seq");
                return;
            }
            next.max_tokens = static_cast<int>(v->number);
        }
        if (const JsonValue* v = root.find("no_think")) {
            if (v->type != JsonValue::BOOL) {
                send_error(fd, 400, "Bad Request", "no_think must be boolean");
                return;
            }
            next.no_think = v->boolean;
        }

        default_temp_ = next.default_temp;
        default_top_p_ = next.top_p;
        default_top_k_ = next.top_k;
        default_presence_penalty_ = next.presence_penalty;
        default_max_tokens_ = next.max_tokens;
        default_no_think_ = next.no_think;
        cb = runtime_cfg_fn_;
    }
    if (cb) cb(next);
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "{\"status\":\"ok\",\"default_temp\":%.2f,\"top_p\":%.2f,\"top_k\":%d,"
                  "\"presence_penalty\":%.2f,\"max_seq\":%d,\"max_tokens\":%d,\"no_think\":%s}",
                  static_cast<double>(next.default_temp), static_cast<double>(next.top_p),
                  next.top_k, static_cast<double>(next.presence_penalty),
                  max_tokens_limit_, next.max_tokens, next.no_think ? "true" : "false");
    send_response(fd, 200, "OK", "application/json", buf);
}

void HttpServer::handle_metrics(int fd) {
    const ProcessMemStats mem = probe_process_mem();
    uint64_t evicted_kib = 0;
    if (!read_amd_evicted_vram_kib(&evicted_kib)) evicted_kib = 0;
    auto gauge = [](const char* name, const char* help, uint64_t value) {
        return std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " gauge\n" +
               name + " " + std::to_string(value) + "\n";
    };
    auto counter = [](const char* name, const char* help, uint64_t value) {
        return std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " counter\n" +
               name + " " + std::to_string(value) + "\n";
    };
    std::string body;
    body += counter("navisalt_requests_total", "Total HTTP requests", metrics_.requests_total.load());
    body += counter("navisalt_requests_ok_total", "Successful HTTP requests", metrics_.requests_ok.load());
    body += counter("navisalt_requests_error_total", "Failed HTTP requests", metrics_.requests_error.load());
    body += counter("navisalt_stream_requests_total", "Streaming API requests", metrics_.stream_requests.load());
    body += gauge("navisalt_active_connections", "Active client connections", metrics_.active_connections.load());
    body += counter("navisalt_prompt_tokens_total", "Total prompt tokens", metrics_.prompt_tokens_total.load());
    body += counter("navisalt_completion_tokens_total", "Total completion tokens",
                    metrics_.completion_tokens_total.load());
    body += counter("navisalt_openai_requests_total", "OpenAI API requests", metrics_.openai_requests.load());
    body += counter("navisalt_anthropic_requests_total", "Anthropic API requests",
                    metrics_.anthropic_requests.load());
    body += gauge("navisalt_vm_rss_kb", "Process resident set size in kB", mem.vm_rss_kb);
    body += gauge("navisalt_vm_swap_kb", "Process swap usage in kB", mem.vm_swap_kb);
    body += gauge("navisalt_amd_evicted_vram_kib", "AMD evicted VRAM in KiB", evicted_kib);
    send_response(fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", body);
}

void HttpServer::handle_models(int fd) {
    const long long created = static_cast<long long>(::time(nullptr));
    const std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id_) +
                             "\",\"object\":\"model\",\"created\":" + std::to_string(created) +
                             ",\"owned_by\":\"navisalt\"}]}";
    send_response(fd, 200, "OK", "application/json", body);
}

void HttpServer::handle_chat_completions(int fd, const std::string& body) {
    int d_max_tok = 256;
    float d_temp = 0.0f;
    {
        std::lock_guard<std::mutex> lock(cfg_mutex_);
        d_max_tok = default_max_tokens_;
        d_temp = default_temp_;
    }
    ChatRequest req;
    if (!parse_chat_request(body, ChatRequest::OPENAI, max_tokens_limit_, d_max_tok, d_temp, req)) {
        send_error(fd, 400, "Bad Request", "invalid JSON chat completion request");
        return;
    }
    const std::string model = req.model.empty() ? model_id_ : req.model;
    const uint64_t id_num = next_id_.fetch_add(1);
    const std::string id = "chatcmpl-" + std::to_string(id_num);
    const long long created = static_cast<long long>(::time(nullptr));

    if (req.stream) {
        metrics_.stream_requests.fetch_add(1);
        const std::string headers =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(fd, headers)) {
            finish_status(200);
            return;
        }
        int tool_idx = 0;
        bool emitted_tools = false;
        auto on_chunk = [&](const GenerationChunk& chunk) -> bool {
            if (chunk.text.empty() && chunk.reasoning.empty() && chunk.tool_calls.empty()) {
                return true;
            }
            if (!chunk.text.empty() || !chunk.reasoning.empty()) {
                std::string delta = "{";
                if (!chunk.reasoning.empty()) {
                    delta += "\"reasoning_content\":\"" + json_escape(chunk.reasoning) + "\"";
                }
                if (!chunk.text.empty()) {
                    if (!chunk.reasoning.empty()) delta += ",";
                    delta += "\"content\":\"" + json_escape(chunk.text) + "\"";
                }
                delta += "}";
                std::string event = "data: {\"id\":\"" + id +
                                    "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                    std::to_string(created) + ",\"model\":\"" +
                                    json_escape(model) +
                                    "\",\"choices\":[{\"index\":0,\"delta\":" + delta +
                                    ",\"finish_reason\":null}]}\n\n";
                if (!send_all(fd, event)) return false;
            }
            for (const ToolCall& tc : chunk.tool_calls) {
                emitted_tools = true;
                const std::string tc_id =
                    tc.id.empty() ? ("call_" + std::to_string(id_num) + "_" +
                                     std::to_string(tool_idx))
                                  : tc.id;
                const std::string tc_args = tc.arguments.empty() ? "{}" : tc.arguments;
                std::string event =
                    "data: {\"id\":\"" + id +
                    "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(model) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(tool_idx++) + ",\"id\":\"" + json_escape(tc_id) +
                    "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.name) +
                    "\",\"arguments\":\"" + json_escape(tc_args) +
                    "\"}}]},\"finish_reason\":null}]}\n\n";
                if (!send_all(fd, event)) return false;
            }
            return true;
        };
        std::string out_text;
        std::string out_reasoning;
        std::vector<ToolCall> out_tool_calls;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        std::string stop_reason;
        const bool ok = generate(req, on_chunk, out_text, prompt_tokens, completion_tokens,
                                 stop_reason, &out_reasoning, &out_tool_calls);
        metrics_.prompt_tokens_total.fetch_add(static_cast<uint64_t>(prompt_tokens));
        metrics_.completion_tokens_total.fetch_add(static_cast<uint64_t>(completion_tokens));
        if (!ok) {
            send_all(fd, "data: {\"error\":{\"message\":\"generation failed\","
                         "\"type\":\"server_error\"}}\n\n");
            finish_status(500);
            return;
        }
        const int total_tokens = prompt_tokens + completion_tokens;
        const std::string final_reason =
            (emitted_tools || stop_reason == "tool_calls") ? "tool_calls" : stop_reason;
        const std::string final_event =
            "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(model) +
            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
            json_escape(final_reason) + "\"}],\"usage\":{\"prompt_tokens\":" +
            std::to_string(prompt_tokens) + ",\"completion_tokens\":" +
            std::to_string(completion_tokens) + ",\"total_tokens\":" +
            std::to_string(total_tokens) + "}}\n\n";
        send_all(fd, final_event);
        send_all(fd, "data: [DONE]\n\n");
        finish_status(200);
        return;
    }

    std::string out_text;
    std::string out_reasoning;
    std::vector<ToolCall> out_tool_calls;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::string stop_reason;
    const bool ok = generate(req, nullptr, out_text, prompt_tokens, completion_tokens,
                             stop_reason, &out_reasoning, &out_tool_calls);
    metrics_.prompt_tokens_total.fetch_add(static_cast<uint64_t>(prompt_tokens));
    metrics_.completion_tokens_total.fetch_add(static_cast<uint64_t>(completion_tokens));
    if (!ok) {
        send_error(fd, 500, "Internal Server Error", "generation failed");
        return;
    }
    const int total_tokens = prompt_tokens + completion_tokens;
    std::string message = "{\"role\":\"assistant\"";
    if (!out_reasoning.empty()) {
        message += ",\"reasoning_content\":\"" + json_escape(out_reasoning) + "\"";
    }
    if (!out_tool_calls.empty()) {
        if (out_text.empty()) {
            message += ",\"content\":null";
        } else {
            message += ",\"content\":\"" + json_escape(out_text) + "\"";
        }
        message += ",\"tool_calls\":[";
        for (size_t i = 0; i < out_tool_calls.size(); ++i) {
            if (i > 0) message += ',';
            const ToolCall& tc = out_tool_calls[i];
            const std::string tc_id =
                tc.id.empty() ? ("call_" + std::to_string(id_num) + "_" + std::to_string(i))
                              : tc.id;
            const std::string tc_args = tc.arguments.empty() ? "{}" : tc.arguments;
            message += "{\"id\":\"" + json_escape(tc_id) +
                       "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                       json_escape(tc.name) + "\",\"arguments\":\"" + json_escape(tc_args) +
                       "\"}}";
        }
        message += "]";
    } else {
        message += ",\"content\":\"" + json_escape(out_text) + "\"";
    }
    message += "}";
    const std::string final_reason =
        (!out_tool_calls.empty() || stop_reason == "tool_calls") ? "tool_calls" : stop_reason;
    const std::string response =
        "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"created\":" +
        std::to_string(created) + ",\"model\":\"" + json_escape(model) +
        "\",\"choices\":[{\"index\":0,\"message\":" + message +
        ",\"finish_reason\":\"" + json_escape(final_reason) +
        "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(total_tokens) + "}}";
    send_response(fd, 200, "OK", "application/json", response);
}

void HttpServer::handle_messages(int fd, const std::string& body) {
    int d_max_tok = 256;
    float d_temp = 0.0f;
    {
        std::lock_guard<std::mutex> lock(cfg_mutex_);
        d_max_tok = default_max_tokens_;
        d_temp = default_temp_;
    }
    ChatRequest req;
    if (!parse_chat_request(body, ChatRequest::ANTHROPIC, max_tokens_limit_, d_max_tok, d_temp,
                            req)) {
        send_error(fd, 400, "Bad Request", "invalid JSON messages request");
        return;
    }
    const std::string model = req.model.empty() ? model_id_ : req.model;
    const uint64_t id_num = next_id_.fetch_add(1);
    const std::string id = "msg_" + std::to_string(id_num);

    if (req.stream) {
        metrics_.stream_requests.fetch_add(1);
        const std::string headers =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all(fd, headers)) {
            finish_status(200);
            return;
        }
        const std::string start_event =
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
            json_escape(model) +
            "\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":0,"
            "\"output_tokens\":0}}}\n\n";
        send_all(fd, start_event);
        send_all(fd,
                 "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,"
                 "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");

        auto on_chunk = [&](const GenerationChunk& chunk) -> bool {
            if (chunk.text.empty()) return true;
            const std::string event =
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,"
                "\"delta\":{\"type\":\"text_delta\",\"text\":\"" +
                json_escape(chunk.text) + "\"}}\n\n";
            return send_all(fd, event);
        };
        std::string out_text;
        int prompt_tokens = 0;
        int completion_tokens = 0;
        std::string stop_reason;
        const bool ok = generate(req, on_chunk, out_text, prompt_tokens, completion_tokens, stop_reason);
        metrics_.prompt_tokens_total.fetch_add(static_cast<uint64_t>(prompt_tokens));
        metrics_.completion_tokens_total.fetch_add(static_cast<uint64_t>(completion_tokens));
        if (!ok) {
            send_all(fd,
                     "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\","
                     "\"message\":\"generation failed\"}}\n\n");
            finish_status(500);
            return;
        }
        send_all(fd,
                 "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n");
        const std::string delta_event =
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"" +
            json_escape(anthropic_stop_reason(stop_reason)) + "\"},\"usage\":{\"input_tokens\":" +
            std::to_string(prompt_tokens) + ",\"output_tokens\":" +
            std::to_string(completion_tokens) + "}}\n\n";
        send_all(fd, delta_event);
        send_all(fd, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        finish_status(200);
        return;
    }

    std::string out_text;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::string stop_reason;
    const bool ok = generate(req, nullptr, out_text, prompt_tokens, completion_tokens, stop_reason);
    metrics_.prompt_tokens_total.fetch_add(static_cast<uint64_t>(prompt_tokens));
    metrics_.completion_tokens_total.fetch_add(static_cast<uint64_t>(completion_tokens));
    if (!ok) {
        send_error(fd, 500, "Internal Server Error", "generation failed");
        return;
    }
    const std::string response =
        "{\"id\":\"" + id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" +
        json_escape(model) + "\",\"content\":[{\"type\":\"text\",\"text\":\"" +
        json_escape(out_text) + "\"}],\"stop_reason\":\"" +
        json_escape(anthropic_stop_reason(stop_reason)) +
        "\",\"usage\":{\"input_tokens\":" + std::to_string(prompt_tokens) +
        ",\"output_tokens\":" + std::to_string(completion_tokens) + "}}";
    send_response(fd, 200, "OK", "application/json", response);
}

} // namespace navisalt
