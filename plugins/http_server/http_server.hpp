#ifndef NAVISALT_HTTP_SERVER_HPP
#define NAVISALT_HTTP_SERVER_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace navisalt {

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string tool_call_id;
    std::string name;
    std::vector<ToolCall> tool_calls;
};

struct ChatRequest {
    enum ApiStyle { OPENAI, ANTHROPIC };
    std::string model;
    std::string prompt;
    std::vector<ChatMessage> messages;
    std::string tools_json;
    bool has_tools = false;
    int max_tokens = 256;
    float temperature = 0.0f;
    std::string reasoning_effort;
    bool stream = false;
    ApiStyle api_style = OPENAI;
};

struct GenerationChunk {
    std::string text;
    std::string reasoning;
    std::vector<ToolCall> tool_calls;
    bool done = false;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::string stop_reason = "stop";
};

std::string format_qwen_chatml(const ChatRequest& req, bool enable_think,
                               const std::string& effort_hint = "");
bool parse_qwen_tool_call(const std::string& inner, ToolCall* out);

using GenerateFn =
    std::function<bool(const ChatRequest& req, const std::function<bool(const GenerationChunk&)>& emit)>;

struct RuntimeConfig {
    float default_temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    float presence_penalty = 0.0f;
    int max_tokens = 256;
    bool no_think = false;
};

using RuntimeConfigFn = std::function<void(const RuntimeConfig&)>;

struct LiveTelemetry {
    int phase = 0; // 0=idle, 1=prefill, 2=decode
    int prefill_done = 0;
    int prefill_total = 0;
    int prefill_cached = 0;
    int decode_done = 0;
    int decode_limit = 0;
    int context_used = 0;
    int kv_vram_cap = 0;
    bool kv_spilled = false;
    int vram_experts = 0;
    float live_tok_s = 0.0f;
};

using TelemetryFn = std::function<LiveTelemetry()>;

struct ServerMetrics {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> requests_ok{0};
    std::atomic<uint64_t> requests_error{0};
    std::atomic<uint64_t> stream_requests{0};
    std::atomic<uint64_t> active_connections{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> completion_tokens_total{0};
    std::atomic<uint64_t> openai_requests{0};
    std::atomic<uint64_t> anthropic_requests{0};
};

class HttpServer {
public:
    HttpServer(std::string host, int port, std::string model_id, GenerateFn gen_fn,
               std::string api_key = "", int max_tokens_limit = 2048,
               float default_temp = 0.0f, float default_top_p = 0.95f, int default_top_k = 20,
               int default_max_tokens = 0, bool default_no_think = false,
               float default_presence_penalty = 0.0f);
    void set_runtime_config_callback(RuntimeConfigFn fn);
    void set_telemetry_callback(TelemetryFn fn);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    bool start();
    void stop();
    int bound_port() const { return bound_port_; }
    const ServerMetrics& metrics() const { return metrics_; }

private:
    void accept_loop();
    void worker_loop();
    void handle_client(int fd);
    bool authorized(const std::map<std::string, std::string>& headers) const;
    void handle_request(int fd, const std::string& method, const std::string& path,
                        const std::string& body);
    void send_response(int fd, int status, const char* reason, const char* content_type,
                       const std::string& body);
    void send_error(int fd, int status, const char* reason, const std::string& message);
    void finish_status(int status);

    bool generate(const ChatRequest& req,
                  const std::function<bool(const GenerationChunk&)>& on_chunk,
                  std::string& out_text, int& prompt_tokens, int& completion_tokens,
                  std::string& stop_reason, std::string* out_reasoning = nullptr,
                  std::vector<ToolCall>* out_tool_calls = nullptr);

    void handle_health(int fd);
    void handle_metrics(int fd);
    void handle_models(int fd);
    void handle_runtime_config(int fd, const std::string& body);
    void handle_chat_completions(int fd, const std::string& body);
    void handle_messages(int fd, const std::string& body);

    static constexpr size_t kWorkerThreads = 8;
    static constexpr size_t kMaxPendingConnections = 128;

    std::string host_;
    int port_ = 0;
    int bound_port_ = 0;
    std::string model_id_;
    GenerateFn gen_fn_;
    std::string api_key_;
    int max_tokens_limit_ = 2048;
    int default_max_tokens_ = 256;
    float default_temp_ = 0.0f;
    float default_top_p_ = 0.95f;
    int default_top_k_ = 20;
    float default_presence_penalty_ = 0.0f;
    bool default_no_think_ = false;
    mutable std::mutex cfg_mutex_;
    RuntimeConfigFn runtime_cfg_fn_;
    TelemetryFn telemetry_fn_;

    std::atomic<bool> running_{false};
    int listen_fd_ = -1;
    std::thread accept_thread_;
    std::vector<std::thread> workers_;
    std::deque<int> pending_fds_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::mutex clients_mutex_;
    std::set<int> client_fds_;
    std::atomic<uint64_t> next_id_{1};

    ServerMetrics metrics_;
};

} // namespace navisalt

#endif // NAVISALT_HTTP_SERVER_HPP
