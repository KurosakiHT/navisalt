#include "navisalt/plugin_registry.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <filesystem>
#include <utility>

namespace navisalt {

namespace {

bool has_so_extension(const std::filesystem::path& p) {
    const std::string ext = p.extension().string();
    return ext == ".so";
}

} // namespace

PluginRegistry::~PluginRegistry() {
    unload_all();
}

PluginRegistry::PluginRegistry(PluginRegistry&& other) noexcept
    : plugins_(std::move(other.plugins_)) {
    other.plugins_.clear();
}

PluginRegistry& PluginRegistry::operator=(PluginRegistry&& other) noexcept {
    if (this != &other) {
        unload_all();
        plugins_ = std::move(other.plugins_);
        other.plugins_.clear();
    }
    return *this;
}

bool PluginRegistry::load_plugin(const std::string& path, std::string* err) {
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        if (err) {
            const char* msg = dlerror();
            *err = std::string("dlopen failed for ") + path + ": " + (msg ? msg : "unknown error");
        }
        return false;
    }

    dlerror(); // clear stale error
    void* sym = dlsym(handle, NAVISALT_PLUGIN_REGISTER_SYMBOL);
    const char* sym_err = dlerror();
    if (!sym || sym_err) {
        if (err) {
            *err = std::string("missing symbol ") + NAVISALT_PLUGIN_REGISTER_SYMBOL +
                   " in " + path + (sym_err ? std::string(": ") + sym_err : "");
        }
        dlclose(handle);
        return false;
    }

    NavisaltPluginRegisterFn reg_fn = nullptr;
    static_assert(sizeof(reg_fn) == sizeof(sym), "function pointer size mismatch");
    __builtin_memcpy(&reg_fn, &sym, sizeof(reg_fn));

    const NavisaltPluginDesc* desc = reg_fn();
    if (!desc) {
        if (err) {
            *err = std::string("plugin returned null descriptor: ") + path;
        }
        dlclose(handle);
        return false;
    }

    if (desc->abi_version != NAVISALT_PLUGIN_ABI_VERSION) {
        if (err) {
            *err = std::string("ABI mismatch in ") + path +
                   ": got " + std::to_string(desc->abi_version) +
                   ", expected " + std::to_string(NAVISALT_PLUGIN_ABI_VERSION);
        }
        dlclose(handle);
        return false;
    }

    if (!desc->name || !desc->vtable) {
        if (err) {
            *err = std::string("plugin descriptor missing name or vtable: ") + path;
        }
        dlclose(handle);
        return false;
    }

    // Avoid duplicate registration of the same kind+name.
    if (find(desc->kind, desc->name) != nullptr) {
        dlclose(handle);
        return true;
    }

    LoadedPlugin lp;
    lp.path = path;
    lp.dl_handle = handle;
    lp.desc = desc;
    plugins_.push_back(std::move(lp));
    return true;
}

size_t PluginRegistry::load_directory(const std::string& dir, std::vector<std::string>* errors) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        if (errors) {
            errors->push_back("plugin directory not found: " + dir);
        }
        return 0;
    }

    std::vector<fs::path> candidates;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec) && has_so_extension(entry.path())) {
            candidates.push_back(entry.path());
        }
    }
    std::sort(candidates.begin(), candidates.end());

    size_t loaded = 0;
    for (const auto& p : candidates) {
        std::string err;
        if (load_plugin(p.string(), &err)) {
            ++loaded;
        } else if (errors) {
            errors->push_back(std::move(err));
        }
    }
    return loaded;
}

void PluginRegistry::unload_all() {
    for (auto it = plugins_.rbegin(); it != plugins_.rend(); ++it) {
        if (it->dl_handle) {
            dlclose(it->dl_handle);
            it->dl_handle = nullptr;
        }
        it->desc = nullptr;
    }
    plugins_.clear();
}

const LoadedPlugin* PluginRegistry::find(NavisaltPluginKind kind, const std::string& name) const {
    for (const auto& p : plugins_) {
        if (p.desc && p.desc->kind == kind && name == p.desc->name) {
            return &p;
        }
    }
    return nullptr;
}

std::vector<const LoadedPlugin*> PluginRegistry::find_by_kind(NavisaltPluginKind kind) const {
    std::vector<const LoadedPlugin*> out;
    for (const auto& p : plugins_) {
        if (p.desc && p.desc->kind == kind) {
            out.push_back(&p);
        }
    }
    return out;
}

} // namespace navisalt
