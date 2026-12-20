#include "navisalt/hardware_probe.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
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
                "--max-slots", "2", static_cast<char*>(nullptr));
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

    const navisalt::ProcessMemStats mem = navisalt::probe_process_mem();
    std::printf("PASS: test_cli_serve (VmRSS=%llu kB, VmSwap=%llu kB)\n",
                static_cast<unsigned long long>(mem.vm_rss_kb),
                static_cast<unsigned long long>(mem.vm_swap_kb));
    if (mem.vm_swap_kb != 0) return fail("VmSwap must be 0 kB");
    return 0;
}
