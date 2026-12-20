#include "http_server.hpp"

#include "navisalt/hardware_probe.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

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
