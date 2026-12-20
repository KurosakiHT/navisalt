#ifndef NAVISALT_PLUGIN_REGISTRY_HPP
#define NAVISALT_PLUGIN_REGISTRY_HPP

#include "navisalt/plugin_abi.h"

#include <string>
#include <vector>

namespace navisalt {

struct LoadedPlugin {
    std::string path;
    void* dl_handle = nullptr;
    const NavisaltPluginDesc* desc = nullptr;

    const NavisaltBackendVTable* as_backend() const {
        if (!desc || desc->kind != NAVISALT_PLUGIN_BACKEND) {
            return nullptr;
        }
        return static_cast<const NavisaltBackendVTable*>(desc->vtable);
    }

    const NavisaltQuantVTable* as_quant() const {
        if (!desc || desc->kind != NAVISALT_PLUGIN_QUANT) {
            return nullptr;
        }
        return static_cast<const NavisaltQuantVTable*>(desc->vtable);
    }

    const NavisaltModelVTable* as_model() const {
        if (!desc || desc->kind != NAVISALT_PLUGIN_MODEL) {
            return nullptr;
        }
        return static_cast<const NavisaltModelVTable*>(desc->vtable);
    }
};

class PluginRegistry {
public:
    PluginRegistry() = default;
    ~PluginRegistry();

    PluginRegistry(const PluginRegistry&) = delete;
    PluginRegistry& operator=(const PluginRegistry&) = delete;
    PluginRegistry(PluginRegistry&& other) noexcept;
    PluginRegistry& operator=(PluginRegistry&& other) noexcept;

    bool load_plugin(const std::string& path, std::string* err = nullptr);
    size_t load_directory(const std::string& dir, std::vector<std::string>* errors = nullptr);
    void unload_all();

    const std::vector<LoadedPlugin>& plugins() const { return plugins_; }
    const LoadedPlugin* find(NavisaltPluginKind kind, const std::string& name) const;
    std::vector<const LoadedPlugin*> find_by_kind(NavisaltPluginKind kind) const;

private:
    std::vector<LoadedPlugin> plugins_;
};

} // namespace navisalt

#endif // NAVISALT_PLUGIN_REGISTRY_HPP
