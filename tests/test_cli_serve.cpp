#include "navisalt/hardware_probe.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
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

bool read_line(int fd, std::string& line, int timeout_ms) {
    line.clear();
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
        const int remaining = timeout_ms - static_cast<int>(elapsed);
        if (remaining <= 0) return false;
        struct pollfd pfd {};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, remaining);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) return false;
        char ch = 0;
        const ssize_t n = ::read(fd, &ch, 1);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        if (ch == '\n') return true;
        line.push_back(ch);
    }
}

int parse_bound_port(const std::string& line) {
    const std::string prefix = "navisalt serve listening on http://127.0.0.1:";
    if (line.rfind(prefix, 0) != 0) return -1;
    const size_t start = prefix.size();
    size_t end = start;
    while (end < line.size() && line[end] >= '0' && line[end] <= '9') ++end;
    if (end == start) return -1;
    const int port = std::atoi(line.substr(start, end - start).c_str());
    return port > 0 && port <= 65535 ? port : -1;
}

bool wait_for_exit(pid_t pid, int* status, int timeout_ms) {
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        const pid_t r = ::waitpid(pid, status, WNOHANG);
        if (r == pid) return true;
        if (r < 0) return false;
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
        if (elapsed >= timeout_ms) return false;
        struct timespec ts {};
        ts.tv_sec = 0;
        ts.tv_nsec = 10 * 1000 * 1000;
        ::nanosleep(&ts, nullptr);
    }
}

void stop_child(pid_t pid) {
    if (::kill(pid, SIGTERM) == 0) {
        int status = 0;
        if (wait_for_exit(pid, &status, 2000)) return;
    }
    ::kill(pid, SIGKILL);
    int status = 0;
    ::waitpid(pid, &status, 0);
}

int expect_cli_error(const char* label, const std::vector<std::string>& args,
                     const std::string& expected) {
    int pipefd[2];
    if (::pipe(pipefd) != 0) return fail("pipe failed");
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return fail("fork failed");
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        if (::dup2(pipefd[1], STDERR_FILENO) < 0) _exit(127);
        ::close(pipefd[1]);
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDOUT_FILENO);
            ::close(devnull);
        }
        std::vector<char*> argv;
        argv.push_back(const_cast<char*>(NAVISALT_BIN));
        for (const std::string& arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
        argv.push_back(nullptr);
        ::execv(NAVISALT_BIN, argv.data());
        _exit(127);
    }
    ::close(pipefd[1]);
    int status = 0;
    if (!wait_for_exit(pid, &status, 5000)) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
        ::close(pipefd[0]);
        std::fprintf(stderr, "FAIL: %s did not exit\n", label);
        return 1;
    }
    std::string err;
    char buf[256];
    for (;;) {
        const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        err.append(buf, static_cast<size_t>(n));
    }
    ::close(pipefd[0]);
    if (WIFSIGNALED(status)) {
        std::fprintf(stderr, "FAIL: %s died from signal %d\n", label, WTERMSIG(status));
        return 1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 1) {
        std::fprintf(stderr, "FAIL: %s exit status %d (expected 1)\n", label,
                     WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return 1;
    }
    if (!contains(err, "error:") || !contains(err, expected)) {
        std::fprintf(stderr, "FAIL: %s stderr: %s\n", label, err.c_str());
        return 1;
    }
    std::printf("PASS: CLI rejects %s\n", label);
    return 0;
}

} // namespace

int main() {
    int pipefd[2];
    if (::pipe(pipefd) != 0) return fail("pipe failed");
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return fail("fork failed");
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        if (::dup2(pipefd[1], STDOUT_FILENO) < 0) _exit(127);
        ::close(pipefd[1]);
        ::execl(NAVISALT_BIN, NAVISALT_BIN, "serve", "--host", "127.0.0.1", "--port", "0",
                "--max-slots", "1", static_cast<char*>(nullptr));
        _exit(127);
    }
    ::close(pipefd[1]);

    std::string line;
    if (!read_line(pipefd[0], line, 10000)) {
        stop_child(pid);
        ::close(pipefd[0]);
        return fail("timed out waiting for serve listen line");
    }
    ::close(pipefd[0]);

    const int port = parse_bound_port(line);
    if (port <= 0) {
        std::fprintf(stderr, "listen line: %s\n", line.c_str());
        stop_child(pid);
        return fail("could not parse bound port from serve output");
    }
    std::printf("PASS: %s\n", line.c_str());

    std::string resp;
    if (!raw_request(port, get_request("/"), resp) || status_of(resp) != 200 ||
        !contains(resp, "Content-Type: text/html") || !contains(body_of(resp), "navisalt")) {
        stop_child(pid);
        return fail("GET / WebUI check failed");
    }
    std::printf("PASS: GET / serves embedded HTML WebUI\n");

    if (!raw_request(port, get_request("/health"), resp)) {
        stop_child(pid);
        return fail("health request failed");
    }
    if (status_of(resp) != 200) {
        stop_child(pid);
        return fail("health status not 200");
    }
    {
        const std::string body = body_of(resp);
        if (!contains(body, "\"status\":\"ok\"")) {
            stop_child(pid);
            return fail("health missing status ok");
        }
        if (!contains(body, "\"model\":\"navisalt-qwen4-35b-a3b\"")) {
            stop_child(pid);
            return fail("health missing default model id");
        }
        if (!contains(body, "\"vm_swap_kb\":0")) {
            stop_child(pid);
            return fail("health VmSwap is not 0 kB");
        }
        std::printf("PASS: GET /health 200 %s\n", body.c_str());
    }

    {
        const std::string req_body =
            R"({"model":"navisalt-qwen4-35b-a3b","messages":[{"role":"user","content":"hello serve"}],"max_tokens":32,"stream":false})";
        if (!raw_request(port, post_request("/v1/chat/completions", req_body), resp)) {
            stop_child(pid);
            return fail("chat completion request failed");
        }
        if (status_of(resp) != 200) {
            stop_child(pid);
            return fail("chat completion status not 200");
        }
        const std::string body = body_of(resp);
        if (!contains(body, "\"object\":\"chat.completion\"")) {
            stop_child(pid);
            return fail("chat completion missing object");
        }
        if (!contains(body, "\"choices\"")) {
            stop_child(pid);
            return fail("chat completion missing choices");
        }
        if (!contains(body, "\"finish_reason\":\"stop\"")) {
            stop_child(pid);
            return fail("chat completion missing finish_reason");
        }
        if (!contains(body, "\"usage\"")) {
            stop_child(pid);
            return fail("chat completion missing usage");
        }
        if (!contains(body, "Phase 4 HTTP/scheduler loop")) {
            stop_child(pid);
            return fail("chat completion missing Phase 4 notice");
        }
        std::printf("PASS: POST /v1/chat/completions stream=false %s\n", body.c_str());
    }

    {
        const std::string req_body =
            R"({"model":"navisalt-qwen4-35b-a3b","messages":[{"role":"user","content":"hello stream"}],"max_tokens":32,"stream":true})";
        if (!raw_request(port, post_request("/v1/chat/completions", req_body), resp)) {
            stop_child(pid);
            return fail("streaming chat completion request failed");
        }
        if (status_of(resp) != 200) {
            stop_child(pid);
            return fail("streaming chat completion status not 200");
        }
        if (!contains(resp, "Content-Type: text/event-stream")) {
            stop_child(pid);
            return fail("streaming chat completion missing SSE content type");
        }
        if (!contains(resp, "\"delta\":{\"content\":\"navisalt Phase 4 HTTP/scheduler loop")) {
            stop_child(pid);
            return fail("streaming chat completion missing first streamed delta");
        }
        if (!contains(resp, "\"delta\":{\"content\":\"Trained-weight generation")) {
            stop_child(pid);
            return fail("streaming chat completion missing second streamed delta");
        }
        if (!contains(resp, "\"finish_reason\":\"stop\"")) {
            stop_child(pid);
            return fail("streaming chat completion missing finish_reason");
        }
        if (!contains(resp, "data: [DONE]\n\n")) {
            stop_child(pid);
            return fail("streaming chat completion missing [DONE]");
        }
        std::printf("PASS: POST /v1/chat/completions stream=true SSE deltas + [DONE]\n");
    }

    {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            stop_child(pid);
            return fail("abort test socket failed");
        }
        struct linger lg {};
        lg.l_onoff = 1;
        lg.l_linger = 0;
        ::setsockopt(fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
        struct sockaddr_in addr {};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            stop_child(pid);
            return fail("abort test connect failed");
        }
        const std::string req_body =
            R"({"model":"navisalt-qwen4-35b-a3b","messages":[{"role":"user","content":"abort me"}],"max_tokens":32,"stream":true})";
        if (!send_all(fd, post_request("/v1/chat/completions", req_body))) {
            ::close(fd);
            stop_child(pid);
            return fail("abort test send failed");
        }
        char buf[128];
        (void)::recv(fd, buf, sizeof(buf), 0);
        ::close(fd);

        bool recovered = false;
        for (int attempt = 0; attempt < 20 && !recovered; ++attempt) {
            struct timespec ts {};
            ts.tv_sec = 0;
            ts.tv_nsec = 20 * 1000 * 1000;
            ::nanosleep(&ts, nullptr);
            if (raw_request(port, get_request("/health"), resp) && status_of(resp) == 200) {
                recovered = true;
            }
        }
        if (!recovered) {
            stop_child(pid);
            return fail("serve did not recover after aborted stream");
        }
        const std::string req_body2 =
            R"({"model":"navisalt-qwen4-35b-a3b","messages":[{"role":"user","content":"after abort"}],"max_tokens":4,"stream":false})";
        if (!raw_request(port, post_request("/v1/chat/completions", req_body2), resp) ||
            status_of(resp) != 200) {
            stop_child(pid);
            return fail("slot not released after aborted stream");
        }
        std::printf("PASS: aborted stream releases slot for next request\n");
    }

    if (::kill(pid, SIGTERM) != 0) {
        stop_child(pid);
        return fail("failed to send SIGTERM");
    }
    int status = 0;
    if (!wait_for_exit(pid, &status, 5000)) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
        return fail("serve did not exit after SIGTERM");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return fail("serve exit code not 0 after SIGTERM");
    }
    std::printf("PASS: serve exited cleanly with code 0 after SIGTERM\n");

    struct BadCliArg {
        const char* label;
        std::vector<std::string> args;
        const char* expected;
    };
    const std::vector<BadCliArg> bad_cases = {
        {"serve --port abc", {"serve", "--port", "abc"}, "--port"},
        {"serve --port -1", {"serve", "--port", "-1"}, "--port"},
        {"serve --port 65536", {"serve", "--port", "65536"}, "--port"},
        {"serve --port missing value", {"serve", "--port"}, "--port"},
        {"serve --max-slots 0", {"serve", "--max-slots", "0"}, "--max-slots"},
        {"serve --max-slots 2x", {"serve", "--max-slots", "2x"}, "--max-slots"},
        {"serve --max-queue -1", {"serve", "--max-queue", "-1"}, "--max-queue"},
        {"serve --max-queue junk", {"serve", "--max-queue", "junk"}, "--max-queue"},
        {"serve --kv-blocks 0", {"serve", "--kv-blocks", "0"}, "--kv-blocks"},
        {"serve --max-seq 0", {"serve", "--max-seq", "0"}, "--max-seq"},
        {"serve --max-tokens 0", {"serve", "--max-tokens", "0"}, "--max-tokens"},
        {"serve --reserve-mib -1", {"serve", "--reserve-mib", "-1"}, "--reserve-mib"},
        {"serve --threads 0", {"serve", "--threads", "0"}, "--threads"},
        {"serve --threads 257", {"serve", "--threads", "257"}, "--threads"},
        {"serve --temp -0.1", {"serve", "--temp", "-0.1"}, "--temp"},
        {"serve --temp 2.5", {"serve", "--temp", "2.5"}, "--temp"},
        {"serve --top-p 0", {"serve", "--top-p", "0"}, "--top-p"},
        {"serve --top-p 1.5", {"serve", "--top-p", "1.5"}, "--top-p"},
        {"serve --top-k -1", {"serve", "--top-k", "-1"}, "--top-k"},
        {"serve --presence-penalty -0.1", {"serve", "--presence-penalty", "-0.1"}, "--presence-penalty"},
        {"serve --presence-penalty 2.5", {"serve", "--presence-penalty", "2.5"}, "--presence-penalty"},
        {"calibrate --reserve-mib abc", {"calibrate", "--reserve-mib", "abc"}, "--reserve-mib"},
        {"calibrate --reserve-mib -1", {"calibrate", "--reserve-mib", "-1"}, "--reserve-mib"},
    };
    for (const BadCliArg& c : bad_cases) {
        if (expect_cli_error(c.label, c.args, c.expected) != 0) return 1;
    }
    std::printf("PASS: CLI rejects invalid numeric arguments with exit 1\n");

    // Verify serve --preset loads preset and allows CLI override (--port 0 overrides 65001).
    {
        const std::string preset_path =
            "/tmp/navisalt_cli_preset_" + std::to_string(::getpid()) + ".toml";
        const int pfd = ::open(preset_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (pfd < 0) return fail("failed to create temp preset");
        const std::string content =
            "name = \"test-cli\"\n"
            "model = \"\"\n"
            "host = \"127.0.0.1\"\n"
            "port = 65001\n"
            "spec = \"mtp\"\n"
            "temp = 0.80\n"
            "top_p = 0.90\n"
            "top_k = 30\n"
            "max_seq = 4096\n"
            "max_tokens = 1024\n"
            "max_slots = 2\n"
            "kv_blocks = 128\n";
        const ssize_t wr = ::write(pfd, content.data(), content.size());
        ::close(pfd);
        if (wr != static_cast<ssize_t>(content.size())) {
            ::unlink(preset_path.c_str());
            return fail("failed to write temp preset");
        }
        int pp[2];
        if (::pipe(pp) != 0) {
            ::unlink(preset_path.c_str());
            return fail("preset pipe failed");
        }
        const pid_t ppid = ::fork();
        if (ppid < 0) {
            ::close(pp[0]);
            ::close(pp[1]);
            ::unlink(preset_path.c_str());
            return fail("preset fork failed");
        }
        if (ppid == 0) {
            ::close(pp[0]);
            if (::dup2(pp[1], STDOUT_FILENO) < 0) _exit(127);
            ::close(pp[1]);
            ::execl(NAVISALT_BIN, NAVISALT_BIN, "serve", "--preset", preset_path.c_str(),
                    "--port", "0", "--temp", "1.00", static_cast<char*>(nullptr));
            _exit(127);
        }
        ::close(pp[1]);
        std::string pline;
        const bool got_line = read_line(pp[0], pline, 10000);
        ::close(pp[0]);
        if (!got_line) {
            stop_child(ppid);
            ::unlink(preset_path.c_str());
            return fail("timed out waiting for preset serve listen line");
        }
        const int pport = parse_bound_port(pline);
        if (pport <= 0 || pport == 65001) {
            stop_child(ppid);
            ::unlink(preset_path.c_str());
            return fail("CLI --port 0 did not override preset port");
        }
        std::string presp;
        if (!raw_request(pport, get_request("/health"), presp) || status_of(presp) != 200 ||
            !contains(body_of(presp), "\"default_temp\":1.00") ||
            !contains(body_of(presp), "\"top_p\":0.90") ||
            !contains(body_of(presp), "\"top_k\":30") ||
            !contains(body_of(presp), "\"max_seq\":4096") ||
            !contains(body_of(presp), "\"max_tokens\":1024")) {
            stop_child(ppid);
            ::unlink(preset_path.c_str());
            return fail("preset serve /health sampling defaults mismatch");
        }
        ::kill(ppid, SIGTERM);
        int pstatus = 0;
        if (!wait_for_exit(ppid, &pstatus, 5000) || !WIFEXITED(pstatus) ||
            WEXITSTATUS(pstatus) != 0) {
            stop_child(ppid);
            ::unlink(preset_path.c_str());
            return fail("preset serve did not exit 0 on SIGTERM");
        }
        ::unlink(preset_path.c_str());
        std::printf("PASS: serve --preset loads preset and respects CLI override\n");
    }

    // Verify non-loopback serve auto-generates an API key and enforces Bearer auth.
    {
        int out_p[2], err_p[2];
        if (::pipe(out_p) != 0 || ::pipe(err_p) != 0) return fail("non-loopback pipe failed");
        const pid_t npid = ::fork();
        if (npid < 0) return fail("non-loopback fork failed");
        if (npid == 0) {
            ::unsetenv("NAVISALT_API_KEY");
            ::close(out_p[0]);
            ::close(err_p[0]);
            if (::dup2(out_p[1], STDOUT_FILENO) < 0 || ::dup2(err_p[1], STDERR_FILENO) < 0)
                _exit(127);
            ::close(out_p[1]);
            ::close(err_p[1]);
            ::execl(NAVISALT_BIN, NAVISALT_BIN, "serve", "--host", "0.0.0.0", "--port", "0",
                    static_cast<char*>(nullptr));
            _exit(127);
        }
        ::close(out_p[1]);
        ::close(err_p[1]);
        std::string nline, eline, gen_key;
        const bool got_out = read_line(out_p[0], nline, 10000);
        for (int tries = 0; tries < 5 && gen_key.empty(); ++tries) {
            if (!read_line(err_p[0], eline, 5000)) break;
            const std::string marker = "auto-generated API key: ";
            const size_t pos = eline.find(marker);
            if (pos != std::string::npos) {
                gen_key = eline.substr(pos + marker.size());
                while (!gen_key.empty() && (gen_key.back() == '\r' || gen_key.back() == '\n'))
                    gen_key.pop_back();
            }
        }
        const std::string prefix = "navisalt serve listening on http://0.0.0.0:";
        const int nport = (got_out && nline.rfind(prefix, 0) == 0)
                              ? std::atoi(nline.c_str() + prefix.size())
                              : 0;
        if (nport <= 0 || gen_key.rfind("ns_", 0) != 0 || gen_key.size() != 51) {
            stop_child(npid);
            ::close(out_p[0]);
            ::close(err_p[0]);
            return fail("non-loopback serve did not emit valid auto-generated API key");
        }
        std::string unauth, authed;
        const std::string auth_req =
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer " + gen_key +
            "\r\nConnection: close\r\n\r\n";
        if (!raw_request(nport, get_request("/v1/models"), unauth) || status_of(unauth) != 401) {
            stop_child(npid);
            ::close(out_p[0]);
            ::close(err_p[0]);
            return fail("non-loopback serve did not reject unauthenticated /v1/models");
        }
        if (!raw_request(nport, auth_req, authed) || status_of(authed) != 200) {
            stop_child(npid);
            ::close(out_p[0]);
            ::close(err_p[0]);
            return fail("non-loopback serve did not accept auto-generated API key");
        }
        ::kill(npid, SIGTERM);
        int nstatus = 0;
        const bool exited = wait_for_exit(npid, &nstatus, 5000);
        ::close(out_p[0]);
        ::close(err_p[0]);
        if (!exited || !WIFEXITED(nstatus) || WEXITSTATUS(nstatus) != 0) {
            stop_child(npid);
            return fail("non-loopback serve did not exit 0 on SIGTERM");
        }
        std::printf("PASS: non-loopback serve auto-generates API key and enforces auth\n");
    }

    const navisalt::ProcessMemStats mem = navisalt::probe_process_mem();
    std::printf("PASS: test_cli_serve (VmRSS=%llu kB, VmSwap=%llu kB)\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) return fail("VmSwap must be 0 kB");
    return 0;
}
