#include "http_server.hpp"

#include "navisalt/hardware_probe.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    return 1;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

int status_of(const std::string& response) {
    if (response.rfind("HTTP/1.1 ", 0) != 0) return 0;
    return std::atoi(response.c_str() + 9);
}

std::string body_of(const std::string& response) {
    const size_t pos = response.find("\r\n\r\n");
    return pos == std::string::npos ? "" : response.substr(pos + 4);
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

bool raw_request(int port, const std::string& request, std::string& response) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct timeval tv {};
    tv.tv_sec = 10;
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
    if (!send_all(fd, request)) {
        ::close(fd);
        return false;
    }
    response.clear();
    char buf[4096];
    for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        response.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return true;
}

std::string get_request(const std::string& path) {
    return "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
}

std::string post_request(const std::string& path, const std::string& body) {
    return "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
           "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
}

std::string get_with_header(const std::string& path, const std::string& name,
                            const std::string& value) {
    return "GET " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + name + ": " + value +
           "\r\nConnection: close\r\n\r\n";
}

std::string post_with_header(const std::string& path, const std::string& body,
                             const std::string& name, const std::string& value) {
    return "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n" +
           name + ": " + value + "\r\nContent-Length: " + std::to_string(body.size()) +
           "\r\nConnection: close\r\n\r\n" + body;
}

int count_threads() {
    DIR* dir = ::opendir("/proc/self/task");
    if (dir == nullptr) return -1;
    int count = 0;
    while (struct dirent* ent = ::readdir(dir)) {
        if (ent->d_name[0] != '.') ++count;
    }
    ::closedir(dir);
    return count;
}

bool metric_equals(const std::string& body, const std::string& name, const std::string& value) {
    const std::string needle = name + " " + value + "\n";
    return body.find(needle) != std::string::npos;
}

} // namespace

int main() {
    const std::string model_id = "test-model";
    navisalt::GenerateFn gen = [](const navisalt::ChatRequest& req,
                                  const std::function<bool(const navisalt::GenerationChunk&)>& emit) {
        navisalt::GenerationChunk c1;
        c1.text = "Echo: ";
        c1.prompt_tokens = 7;
        c1.completion_tokens = 4;
        c1.stop_reason = "stop";
        if (!emit(c1)) return false;
        navisalt::GenerationChunk c2;
        c2.text = req.prompt;
        c2.done = true;
        c2.prompt_tokens = 7;
        c2.completion_tokens = 4;
        if (!emit(c2)) return false;
        return true;
    };

    navisalt::HttpServer server("127.0.0.1", 0, model_id, gen);
    if (!server.start()) return fail("server start failed on ephemeral port");
    const int port = server.bound_port();
    if (port <= 0) return fail("bound_port must be positive");
    std::printf("PASS: server listening on 127.0.0.1:%d\n", port);

    std::string resp;

    // 1. GET /health
    if (!raw_request(port, get_request("/health"), resp)) return fail("health request failed");
    if (status_of(resp) != 200) return fail("health status not 200");
    {
        const std::string body = body_of(resp);
        if (!contains(body, "\"status\":\"ok\"")) return fail("health missing status ok");
        if (!contains(body, "\"vm_swap_kb\":0")) return fail("health missing vm_swap_kb 0");
        if (!contains(body, "\"model\":\"" + model_id + "\"")) return fail("health missing model");
        if (!contains(body, "\"vm_rss_kb\":")) return fail("health missing vm_rss_kb");
        if (!contains(body, "\"amd_evicted_vram_kib\":")) return fail("health missing evicted vram");
        std::printf("PASS: GET /health 200 %s\n", body.c_str());
    }

    // 2. GET /v1/models
    if (!raw_request(port, get_request("/v1/models"), resp)) return fail("models request failed");
    if (status_of(resp) != 200) return fail("models status not 200");
    {
        const std::string body = body_of(resp);
        if (!contains(body, model_id)) return fail("models missing model id");
        if (!contains(body, "\"object\":\"list\"")) return fail("models missing object list");
        std::printf("PASS: GET /v1/models 200 %s\n", body.c_str());
    }

    // 3. POST /v1/chat/completions non-stream
    {
        const std::string req_body =
            R"({"model":"test-model","messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hello\nworld"}],"max_tokens":32,"temperature":0.5,"stream":false})";
        if (!raw_request(port, post_request("/v1/chat/completions", req_body), resp))
            return fail("chat non-stream request failed");
        if (status_of(resp) != 200) return fail("chat non-stream status not 200");
        const std::string body = body_of(resp);
        if (!contains(body, "\"object\":\"chat.completion\"")) return fail("chat missing object");
        if (!contains(body, "\"choices\"")) return fail("chat missing choices");
        if (!contains(body, "\"finish_reason\":\"stop\"")) return fail("chat missing finish_reason");
        if (!contains(body, "\"usage\"")) return fail("chat missing usage");
        if (!contains(body, "\"prompt_tokens\":7")) return fail("chat prompt_tokens mismatch");
        if (!contains(body, "\"completion_tokens\":4")) return fail("chat completion_tokens mismatch");
        if (!contains(body, "\"total_tokens\":11")) return fail("chat total_tokens mismatch");
        if (!contains(body, "be brief")) return fail("chat missing system prompt text");
        if (!contains(body, "hello\\nworld")) return fail("chat missing escaped user text");
        std::printf("PASS: POST /v1/chat/completions stream=false %s\n", body.c_str());
    }

    // 4. POST /v1/chat/completions stream
    {
        const std::string req_body =
            R"({"model":"test-model","messages":[{"role":"user","content":"stream me"}],"max_tokens":32,"stream":true})";
        if (!raw_request(port, post_request("/v1/chat/completions", req_body), resp))
            return fail("chat stream request failed");
        if (status_of(resp) != 200) return fail("chat stream status not 200");
        if (!contains(resp, "Content-Type: text/event-stream")) return fail("chat stream missing SSE type");
        if (!contains(resp, "data: {")) return fail("chat stream missing data events");
        if (!contains(resp, "\"delta\"")) return fail("chat stream missing delta");
        if (!contains(resp, "\"content\":\"Echo: \"")) return fail("chat stream missing chunk delta");
        if (!contains(resp, "stream me")) return fail("chat stream missing echoed prompt");
        if (resp.find("data: [DONE]\n\n") == std::string::npos) return fail("chat stream missing [DONE]");
        std::printf("PASS: POST /v1/chat/completions stream=true (SSE chunks + [DONE])\n");
    }

    // 5a. POST /v1/messages non-stream
    {
        const std::string req_body =
            R"({"model":"test-model","max_tokens":64,"system":[{"type":"text","text":"sys rules"}],"messages":[{"role":"user","content":[{"type":"text","text":"block one"},{"type":"text","text":"block two"}]}],"stream":false})";
        if (!raw_request(port, post_request("/v1/messages", req_body), resp))
            return fail("messages non-stream request failed");
        if (status_of(resp) != 200) return fail("messages non-stream status not 200");
        const std::string body = body_of(resp);
        if (!contains(body, "\"type\":\"message\"")) return fail("messages missing type message");
        if (!contains(body, "\"content\"")) return fail("messages missing content");
        if (!contains(body, "\"stop_reason\":\"end_turn\"")) return fail("messages missing stop_reason");
        if (!contains(body, "\"usage\"")) return fail("messages missing usage");
        if (!contains(body, "\"input_tokens\":7")) return fail("messages input_tokens mismatch");
        if (!contains(body, "\"output_tokens\":4")) return fail("messages output_tokens mismatch");
        if (!contains(body, "sys rules")) return fail("messages missing system block text");
        if (!contains(body, "block one") || !contains(body, "block two"))
            return fail("messages missing content block text");
        std::printf("PASS: POST /v1/messages stream=false %s\n", body.c_str());
    }

    // 5b. POST /v1/messages stream
    {
        const std::string req_body =
            R"({"model":"test-model","max_tokens":64,"system":"sys stream","messages":[{"role":"user","content":[{"type":"text","text":"hello stream"}]}],"stream":true})";
        if (!raw_request(port, post_request("/v1/messages", req_body), resp))
            return fail("messages stream request failed");
        if (status_of(resp) != 200) return fail("messages stream status not 200");
        if (!contains(resp, "Content-Type: text/event-stream")) return fail("messages stream missing SSE type");
        if (!contains(resp, "event: message_start")) return fail("messages stream missing message_start");
        if (!contains(resp, "event: content_block_delta"))
            return fail("messages stream missing content_block_delta");
        if (!contains(resp, "\"type\":\"text_delta\"")) return fail("messages stream missing text_delta");
        if (!contains(resp, "event: message_stop")) return fail("messages stream missing message_stop");
        if (!contains(resp, "hello stream")) return fail("messages stream missing echoed text");
        std::printf("PASS: POST /v1/messages stream=true (message_start/content_block_delta/message_stop)\n");
    }

    // 6. GET /metrics (counts the 6 completed prior requests) and 404.
    {
        if (!raw_request(port, get_request("/metrics"), resp)) return fail("metrics request failed");
        if (status_of(resp) != 200) return fail("metrics status not 200");
        const std::string body = body_of(resp);
        if (!metric_equals(body, "navisalt_requests_total", "6")) return fail("metrics requests_total mismatch");
        if (!metric_equals(body, "navisalt_requests_ok_total", "6")) return fail("metrics requests_ok mismatch");
        if (!metric_equals(body, "navisalt_requests_error_total", "0")) return fail("metrics error mismatch");
        if (!metric_equals(body, "navisalt_stream_requests_total", "2"))
            return fail("metrics stream_requests mismatch");
        if (!metric_equals(body, "navisalt_openai_requests_total", "2")) return fail("metrics openai mismatch");
        if (!metric_equals(body, "navisalt_anthropic_requests_total", "2"))
            return fail("metrics anthropic mismatch");
        if (!metric_equals(body, "navisalt_prompt_tokens_total", "28"))
            return fail("metrics prompt_tokens mismatch");
        if (!metric_equals(body, "navisalt_completion_tokens_total", "16"))
            return fail("metrics completion_tokens mismatch");
        if (!contains(body, "navisalt_vm_rss_kb ")) return fail("metrics missing vm_rss_kb");
        if (!metric_equals(body, "navisalt_vm_swap_kb", "0")) return fail("metrics missing vm_swap_kb 0");
        if (!contains(body, "navisalt_amd_evicted_vram_kib ")) return fail("metrics missing evicted vram");
        std::printf("PASS: GET /metrics counters match requests=6 ok=6 err=0 streams=2 openai=2 anthropic=2 tokens=28/16\n");

        if (!raw_request(port, get_request("/unknown"), resp)) return fail("unknown request failed");
        if (status_of(resp) != 404) return fail("unknown endpoint did not return 404");
        if (!contains(body_of(resp), "\"error\"")) return fail("404 response missing error JSON");
        std::printf("PASS: GET /unknown 404 %s\n", body_of(resp).c_str());

        if (!raw_request(port, get_request("/metrics"), resp)) return fail("post-404 metrics request failed");
        const std::string body2 = body_of(resp);
        if (!metric_equals(body2, "navisalt_requests_total", "8")) return fail("metrics total after 404 mismatch");
        if (!metric_equals(body2, "navisalt_requests_ok_total", "7")) return fail("metrics ok after 404 mismatch");
        if (!metric_equals(body2, "navisalt_requests_error_total", "1"))
            return fail("metrics error after 404 mismatch");
        std::printf("PASS: GET /metrics after 404 requests=8 ok=7 err=1\n");
    }

    // 7. Bounded worker pool: repeated completed requests do not grow threads.
    {
        const int threads_before = count_threads();
        if (threads_before <= 0) return fail("could not count threads before requests");
        for (int i = 0; i < 64; ++i) {
            if (!raw_request(port, get_request("/health"), resp))
                return fail("health request failed during thread-pool check");
            if (status_of(resp) != 200) return fail("health status during thread-pool check");
        }
        const int threads_after = count_threads();
        if (threads_after != threads_before || threads_after > threads_before + 1) {
            return fail("completed requests grew worker threads unbounded");
        }
        std::printf("PASS: bounded HTTP worker pool stable threads=%d after 64 requests\n",
                    threads_after);
    }

    // 8. Large/deep JSON is rejected by parser budgets without unbounded allocation.
    {
        std::string huge = "{\"messages\":[{\"role\":\"user\",\"content\":[";
        huge.reserve(200000);
        for (int i = 0; i < 39000; ++i) {
            if (i != 0) huge += ',';
            huge += '0';
        }
        huge += "]}],\"max_tokens\":8}";
        if (!raw_request(port, post_request("/v1/chat/completions", huge), resp))
            return fail("huge JSON request failed");
        if (status_of(resp) != 400) return fail("huge JSON body was not rejected with 400");

        std::string deep = "{\"messages\":[{\"role\":\"user\",\"content\":";
        deep.append(80, '[');
        deep += '0';
        deep.append(80, ']');
        deep += "}],\"max_tokens\":8}";
        if (!raw_request(port, post_request("/v1/chat/completions", deep), resp))
            return fail("deep JSON request failed");
        if (status_of(resp) != 400) return fail("deep JSON body was not rejected with 400");
        std::printf("PASS: JSON node/depth budgets reject huge array and deep nesting with 400\n");
    }

    // 9. max_tokens rejects non-finite, out-of-range, fractional, and non-numeric values.
    {
        const char* const bad_bodies[] = {
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1e999})",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":1e20})",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":0})",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":-1})",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2147483648})",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":32.5})",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":"32"})",
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2049})",
        };
        for (const char* bad : bad_bodies) {
            if (!raw_request(port, post_request("/v1/chat/completions", bad), resp))
                return fail("invalid max_tokens request failed");
            if (status_of(resp) != 400) {
                std::fprintf(stderr, "invalid max_tokens status=%d body=%s\n", status_of(resp),
                             bad);
                return fail("invalid max_tokens was not rejected with 400");
            }
        }
        const std::string max_ok_body =
            R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2048})";
        if (!raw_request(port, post_request("/v1/chat/completions", max_ok_body), resp))
            return fail("upper-bound max_tokens request failed");
        if (status_of(resp) != 200) return fail("max_tokens upper bound was not accepted");
        std::printf("PASS: max_tokens validation rejects non-finite/huge/negative/fractional and accepts boundary 2048\n");
    }

    // 10. Failing streaming generators emit error events, never success terminators.
    {
        navisalt::GenerateFn failing = [](const navisalt::ChatRequest&,
                                          const std::function<bool(const navisalt::GenerationChunk&)>&
                                              emit) {
            navisalt::GenerationChunk c;
            c.text = "partial";
            c.prompt_tokens = 3;
            c.completion_tokens = 1;
            c.stop_reason = "stop";
            if (!emit(c)) return false;
            return false;
        };
        navisalt::HttpServer fail_server("127.0.0.1", 0, "fail-model", failing);
        if (!fail_server.start()) return fail("failing server start failed");
        const int fail_port = fail_server.bound_port();

        const std::string openai_body =
            R"({"model":"fail-model","messages":[{"role":"user","content":"x"}],"max_tokens":8,"stream":true})";
        if (!raw_request(fail_port, post_request("/v1/chat/completions", openai_body), resp))
            return fail("failing OpenAI stream request failed");
        if (status_of(resp) != 200) return fail("failing OpenAI stream status not 200");
        if (!contains(resp, "\"error\"")) return fail("failing OpenAI stream missing error event");
        if (contains(resp, "data: [DONE]")) return fail("failing OpenAI stream sent [DONE]");
        if (contains(resp, "\"finish_reason\":\"stop\""))
            return fail("failing OpenAI stream sent finish_reason stop");

        const std::string anthropic_body =
            R"({"model":"fail-model","messages":[{"role":"user","content":"x"}],"max_tokens":8,"stream":true})";
        if (!raw_request(fail_port, post_request("/v1/messages", anthropic_body), resp))
            return fail("failing Anthropic stream request failed");
        if (status_of(resp) != 200) return fail("failing Anthropic stream status not 200");
        if (!contains(resp, "event: error")) return fail("failing Anthropic stream missing error event");
        if (contains(resp, "event: message_stop"))
            return fail("failing Anthropic stream sent message_stop");
        if (contains(resp, "event: message_delta"))
            return fail("failing Anthropic stream sent message_delta");
        if (contains(resp, "\"stop_reason\":\""))
            return fail("failing Anthropic stream sent success stop_reason");

        if (!raw_request(fail_port, get_request("/metrics"), resp))
            return fail("failing server metrics request failed");
        const std::string mbody = body_of(resp);
        if (!metric_equals(mbody, "navisalt_requests_error_total", "2"))
            return fail("failing streams did not record 2 error metrics");
        fail_server.stop();
        std::printf("PASS: failing OpenAI/Anthropic streams emit error events without [DONE]/message_stop and record errors\n");
    }

    // 11. Concurrent HTTP generation overlaps instead of serializing under a global lock.
    {
        std::atomic<int> active{0};
        std::atomic<int> max_active{0};
        navisalt::GenerateFn slow_gen =
            [&](const navisalt::ChatRequest&,
                const std::function<bool(const navisalt::GenerationChunk&)>& emit) {
                const int now = active.fetch_add(1) + 1;
                int seen = max_active.load();
                while (now > seen && !max_active.compare_exchange_weak(seen, now)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
                navisalt::GenerationChunk c;
                c.text = "ok";
                c.done = true;
                c.prompt_tokens = 1;
                c.completion_tokens = 1;
                c.stop_reason = "stop";
                const bool ok = emit(c);
                active.fetch_sub(1);
                return ok;
            };
        navisalt::HttpServer slow_server("127.0.0.1", 0, "slow-model", slow_gen);
        if (!slow_server.start()) return fail("slow server start failed");
        const int slow_port = slow_server.bound_port();
        std::atomic<int> ok_count{0};
        std::vector<std::thread> clients;
        for (int i = 0; i < 2; ++i) {
            clients.emplace_back([&] {
                std::string local_resp;
                const std::string body =
                    R"({"model":"slow-model","messages":[{"role":"user","content":"x"}],"max_tokens":8})";
                if (raw_request(slow_port, post_request("/v1/chat/completions", body),
                                local_resp) &&
                    status_of(local_resp) == 200) {
                    ok_count.fetch_add(1);
                }
            });
        }
        for (std::thread& t : clients) t.join();
        slow_server.stop();
        if (ok_count.load() != 2) return fail("concurrent HTTP requests did not both succeed");
        if (max_active.load() < 2) return fail("HTTP generation requests did not overlap");
        std::printf("PASS: concurrent HTTP generation overlap max_active=%d\n", max_active.load());
    }

    // 12. API key auth protects endpoints; /health stays open.
    {
        navisalt::HttpServer auth_server("127.0.0.1", 0, "auth-model", gen, "s3cret");
        if (!auth_server.start()) return fail("authenticated server start failed");
        const int auth_port = auth_server.bound_port();
        if (!raw_request(auth_port, get_request("/health"), resp))
            return fail("auth health request failed");
        if (status_of(resp) != 200) return fail("auth /health should be unauthenticated");

        if (!raw_request(auth_port, get_request("/metrics"), resp))
            return fail("auth metrics no-key request failed");
        if (status_of(resp) != 401) return fail("missing key on /metrics should be 401");
        if (!raw_request(auth_port, get_request("/v1/models"), resp))
            return fail("auth models no-key request failed");
        if (status_of(resp) != 401) return fail("missing key on /v1/models should be 401");

        const std::string chat_body =
            R"({"messages":[{"role":"user","content":"auth"}],"max_tokens":8})";
        if (!raw_request(auth_port, post_request("/v1/chat/completions", chat_body), resp))
            return fail("auth chat no-key request failed");
        if (status_of(resp) != 401) return fail("missing key on chat should be 401");

        if (!raw_request(auth_port,
                         post_with_header("/v1/chat/completions", chat_body, "Authorization",
                                          "Bearer wrong"),
                         resp))
            return fail("auth chat wrong-key request failed");
        if (status_of(resp) != 401) return fail("wrong bearer key should be 401");

        if (!raw_request(auth_port,
                         get_with_header("/v1/models", "x-api-key", "wrong"), resp))
            return fail("auth models wrong x-api-key request failed");
        if (status_of(resp) != 401) return fail("wrong x-api-key should be 401");

        if (!raw_request(auth_port,
                         get_with_header("/v1/models", "Authorization", "Bearer s3cret"),
                         resp))
            return fail("auth models bearer request failed");
        if (status_of(resp) != 200) return fail("correct bearer key should be 200");

        if (!raw_request(auth_port,
                         post_with_header("/v1/chat/completions", chat_body, "Authorization",
                                          "Bearer s3cret"),
                         resp))
            return fail("auth chat bearer request failed");
        if (status_of(resp) != 200) return fail("correct bearer key on chat should be 200");

        if (!raw_request(auth_port,
                         post_with_header("/v1/chat/completions", chat_body, "x-api-key",
                                          "s3cret"),
                         resp))
            return fail("auth chat x-api-key request failed");
        if (status_of(resp) != 200) return fail("correct x-api-key on chat should be 200");

        if (!raw_request(auth_port, get_with_header("/metrics", "x-api-key", "s3cret"), resp))
            return fail("auth metrics keyed request failed");
        if (status_of(resp) != 200) return fail("correct x-api-key on /metrics should be 200");
        auth_server.stop();
        std::printf("PASS: API key auth returns 401 for missing/wrong keys and 200 for Bearer/x-api-key\n");
    }

    // 13. Non-loopback bind requires a key; with a key it enforces auth.
    {
        navisalt::HttpServer open_server("0.0.0.0", 0, "open-model", gen);
        if (open_server.start()) {
            open_server.stop();
            return fail("non-loopback bind without API key should be refused");
        }
        navisalt::HttpServer secure_server("0.0.0.0", 0, "public-model", gen, "pubkey");
        if (!secure_server.start()) return fail("non-loopback bind with API key failed");
        const int public_port = secure_server.bound_port();
        if (!raw_request(public_port, get_request("/metrics"), resp))
            return fail("public no-key metrics request failed");
        if (status_of(resp) != 401) return fail("public missing key should be 401");
        if (!raw_request(public_port,
                         get_with_header("/metrics", "Authorization", "Bearer pubkey"), resp))
            return fail("public keyed metrics request failed");
        if (status_of(resp) != 200) return fail("public correct key should be 200");
        secure_server.stop();
        std::printf("PASS: non-loopback bind refused without key and authenticated with key\n");
    }

    // 14. null optional fields and max_completion_tokens fallback (OpenCode compat).
    {
        const std::string compat_body =
            R"({"model":"test","messages":[{"role":"user","content":"hi"}],"max_tokens":null,"max_completion_tokens":64,"temperature":null,"reasoning_effort":null,"stream":false})";
        if (!raw_request(port, post_request("/v1/chat/completions", compat_body), resp) ||
            status_of(resp) != 200) {
            server.stop();
            return fail("null optional fields / max_completion_tokens should return 200");
        }
        std::printf("PASS: null optional fields and max_completion_tokens accepted\n");
    }

    // 15. GenerationChunk.reasoning streams as reasoning_content separate from content.
    {
        auto rgen = [](const navisalt::ChatRequest&,
                       const std::function<bool(const navisalt::GenerationChunk&)>& emit) {
            navisalt::GenerationChunk c1;
            c1.reasoning = "step one";
            c1.prompt_tokens = 2;
            c1.completion_tokens = 2;
            if (!emit(c1)) return false;
            navisalt::GenerationChunk c2;
            c2.text = "final answer";
            c2.done = true;
            c2.prompt_tokens = 2;
            c2.completion_tokens = 4;
            return emit(c2);
        };
        navisalt::HttpServer rserver("127.0.0.1", 0, "reason-model", rgen);
        if (!rserver.start()) return fail("reason server start failed");
        const int rport = rserver.bound_port();
        const std::string sbody =
            R"({"model":"reason-model","messages":[{"role":"user","content":"q"}],"stream":true})";
        if (!raw_request(rport, post_request("/v1/chat/completions", sbody), resp) ||
            status_of(resp) != 200 ||
            !contains(resp, R"("delta":{"reasoning_content":"step one"})") ||
            !contains(resp, R"("delta":{"content":"final answer"})")) {
            rserver.stop();
            return fail("streaming reasoning_content split failed");
        }
        const std::string nbody =
            R"({"model":"reason-model","messages":[{"role":"user","content":"q"}],"stream":false})";
        if (!raw_request(rport, post_request("/v1/chat/completions", nbody), resp) ||
            status_of(resp) != 200 ||
            !contains(resp, R"("reasoning_content":"step one")") ||
            !contains(resp, R"("content":"final answer")")) {
            rserver.stop();
            return fail("non-streaming reasoning_content split failed");
        }
        rserver.stop();
        std::printf("PASS: reasoning_content emitted separately in stream and JSON responses\n");
    }

    // 16. POST /v1/runtime/config updates live settings, invokes callback, validates & authenticates.
    {
        bool cb_called = false;
        navisalt::RuntimeConfig cb_cfg{};
        navisalt::HttpServer cserver("127.0.0.1", 0, "cfg-model", gen, "cfgkey", 4096,
                                     0.5f, 0.95f, 20, 512, false, 0.0f);
        cserver.set_runtime_config_callback([&](const navisalt::RuntimeConfig& rc) {
            cb_called = true;
            cb_cfg = rc;
        });
        if (!cserver.start()) return fail("cfg server start failed");
        const int cport = cserver.bound_port();

        const std::string upd =
            R"({"default_temp":0.90,"top_p":0.85,"top_k":40,"presence_penalty":0.60,"max_tokens":1024,"no_think":true})";
        if (!raw_request(cport, post_request("/v1/runtime/config", upd), resp) ||
            status_of(resp) != 401) {
            cserver.stop();
            return fail("runtime/config without API key should return 401");
        }
        const std::string auth_post =
            "POST /v1/runtime/config HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Authorization: Bearer cfgkey\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(upd.size()) + "\r\nConnection: close\r\n\r\n" + upd;
        if (!raw_request(cport, auth_post, resp) || status_of(resp) != 200 || !cb_called ||
            cb_cfg.top_k != 40 || cb_cfg.max_tokens != 1024 || !cb_cfg.no_think) {
            cserver.stop();
            return fail("runtime/config valid update failed");
        }
        if (!raw_request(cport, get_request("/health"), resp) || status_of(resp) != 200 ||
            !contains(body_of(resp), "\"default_temp\":0.90") ||
            !contains(body_of(resp), "\"top_p\":0.85") ||
            !contains(body_of(resp), "\"top_k\":40") ||
            !contains(body_of(resp), "\"presence_penalty\":0.60") ||
            !contains(body_of(resp), "\"max_tokens\":1024") ||
            !contains(body_of(resp), "\"no_think\":true")) {
            cserver.stop();
            return fail("/health did not reflect runtime/config update");
        }
        const std::string bad = R"({"top_p":1.5})";
        const std::string bad_post =
            "POST /v1/runtime/config HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Authorization: Bearer cfgkey\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(bad.size()) + "\r\nConnection: close\r\n\r\n" + bad;
        if (!raw_request(cport, bad_post, resp) || status_of(resp) != 400) {
            cserver.stop();
            return fail("runtime/config invalid top_p should return 400");
        }
        cserver.stop();
        std::printf("PASS: POST /v1/runtime/config auth, validation, callback, and /health sync\n");
    }

    // 17. ChatML formatting, Qwen tool_call parsing, and OpenAI tool_calls SSE/JSON output.
    {
        navisalt::ChatRequest creq;
        creq.has_tools = true;
        creq.tools_json = R"({"type":"function","function":{"name":"read","parameters":{"type":"object"}}})";
        creq.messages.push_back({"system", "Be concise.", "", "", {}});
        creq.messages.push_back({"user", "Read specs.md", "", "", {}});
        navisalt::ToolCall hist_tc{"call_1", "read", R"({"path":"specs.md"})"};
        creq.messages.push_back({"assistant", "", "", "", {hist_tc}});
        creq.messages.push_back({"tool", "file contents", "call_1", "read", {}});
        creq.messages.push_back({"user", "Summarize it", "", "", {}});

        const std::string chatml = navisalt::format_qwen_chatml(creq, true, "Brief.\n\n");
        if (!contains(chatml, "<|im_start|>system\nBe concise.") ||
            !contains(chatml, "<tools>\n") ||
            !contains(chatml, "<|im_start|>user\nRead specs.md<|im_end|>\n") ||
            !contains(chatml, "<|im_start|>assistant\n<tool_call>\n<function=read>\n<parameter=path>\nspecs.md\n</parameter>\n</function>\n</tool_call><|im_end|>\n") ||
            !contains(chatml, "<|im_start|>user\n<tool_response>\nfile contents\n</tool_response><|im_end|>\n") ||
            !contains(chatml, "<|im_start|>user\nBrief.\n\nSummarize it<|im_end|>\n<|im_start|>assistant\n<think>")) {
            return fail(("format_qwen_chatml output mismatch: " + chatml).c_str());
        }

        navisalt::ToolCall xml_tc;
        if (!navisalt::parse_qwen_tool_call(
                "\n<function=skill>\n<parameter=id>\nlocalize-windows-vn-linux\n</parameter>\n</function>\n",
                &xml_tc) ||
            xml_tc.name != "skill" ||
            xml_tc.arguments != R"({"id":"localize-windows-vn-linux"})") {
            return fail("parse_qwen_tool_call XML failed");
        }
        navisalt::ToolCall num_str_tc;
        if (!navisalt::parse_qwen_tool_call(
                "<function=cfg>\n<parameter=code>\n00123\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n</function>",
                &num_str_tc) ||
            num_str_tc.name != "cfg" ||
            num_str_tc.arguments != R"({"code":"00123","flag":true})") {
            return fail(("parse_qwen_tool_call param typing failed: " + num_str_tc.arguments).c_str());
        }
        navisalt::ToolCall json_tc;
        if (!navisalt::parse_qwen_tool_call(
                R"({"name":"read","arguments":{"path":"specs.md"}})", &json_tc) ||
            json_tc.name != "read" ||
            json_tc.arguments != R"({"path":"specs.md"})") {
            return fail("parse_qwen_tool_call JSON failed");
        }
        navisalt::ToolCall typo_tc;
        if (!navisalt::parse_qwen_tool_call(
                "<parameter=shell>\ncommand>\nls -la\n</parameter>\n<parameter=timeout>\n60000\n</parameter>\n</function>",
                &typo_tc) ||
            typo_tc.name != "shell" ||
            typo_tc.arguments != R"({"command":"ls -la","timeout":"60000"})") {
            return fail(("parse_qwen_tool_call typo recovery failed: " + typo_tc.arguments).c_str());
        }
        navisalt::ToolCall invoke_tc;
        if (!navisalt::parse_qwen_tool_call(
                R"(<invoke name="shell"><parameter name="command">ls -la</parameter></invoke>)",
                &invoke_tc) ||
            invoke_tc.name != "shell" ||
            invoke_tc.arguments != R"({"command":"ls -la"})") {
            return fail(("parse_qwen_tool_call invoke fallback failed: " + invoke_tc.arguments).c_str());
        }

        bool saw_tools = false;
        auto tgen = [&](const navisalt::ChatRequest& r,
                        const std::function<bool(const navisalt::GenerationChunk&)>& emit) {
            saw_tools = r.has_tools && r.messages.size() == 1;
            navisalt::GenerationChunk c1;
            c1.tool_calls.push_back({"call_42", "skill", R"({"id":"localize-windows-vn-linux"})"});
            c1.prompt_tokens = 10;
            c1.completion_tokens = 12;
            c1.stop_reason = "tool_calls";
            if (!emit(c1)) return false;
            navisalt::GenerationChunk c2;
            c2.done = true;
            c2.prompt_tokens = 10;
            c2.completion_tokens = 12;
            c2.stop_reason = "tool_calls";
            return emit(c2);
        };
        navisalt::HttpServer tserver("127.0.0.1", 0, "tool-model", tgen);
        if (!tserver.start()) return fail("tool server start failed");
        const int tport = tserver.bound_port();
        const std::string tstream =
            R"({"model":"tool-model","messages":[{"role":"user","content":"use skill"}],"tools":[{"type":"function","function":{"name":"skill"}}],"stream":true})";
        if (!raw_request(tport, post_request("/v1/chat/completions", tstream), resp) ||
            status_of(resp) != 200 || !saw_tools ||
            !contains(resp, R"("tool_calls":[{"index":0,"id":"call_42","type":"function","function":{"name":"skill","arguments":"{\"id\":\"localize-windows-vn-linux\"}"}}])") ||
            !contains(resp, R"("finish_reason":"tool_calls")") ||
            !contains(resp, R"("usage":{"prompt_tokens":10,"completion_tokens":12,"total_tokens":22})")) {
            tserver.stop();
            return fail(("streaming tool_calls failed: " + resp).c_str());
        }
        const std::string tjson =
            R"({"model":"tool-model","messages":[{"role":"user","content":"use skill"}],"tools":[{"type":"function","function":{"name":"skill"}}],"stream":false})";
        if (!raw_request(tport, post_request("/v1/chat/completions", tjson), resp) ||
            status_of(resp) != 200 ||
            !contains(resp, R"("content":null,"tool_calls":[{"id":"call_42","type":"function","function":{"name":"skill","arguments":"{\"id\":\"localize-windows-vn-linux\"}"}}])") ||
            !contains(resp, R"("finish_reason":"tool_calls")")) {
            tserver.stop();
            return fail(("non-streaming tool_calls failed: " + resp).c_str());
        }
        tserver.stop();
        std::printf("PASS: ChatML formatting, tool_call parsing, and OpenAI tool_calls SSE/JSON\n");
    }

    server.stop();
    std::printf("PASS: server stopped cleanly\n");

    const navisalt::ProcessMemStats mem = navisalt::probe_process_mem();
    std::printf("VmRSS=%llu kB VmSwap=%llu kB\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) return fail("VmSwap must be 0 kB");
    std::printf("PASS: test_http_server (VmRSS=%llu kB, VmSwap=%llu kB)\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    return 0;
}
