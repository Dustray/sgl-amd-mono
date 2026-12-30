// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace galaxyprof {
class KernelRegistry;

class Model {
public:
    virtual ~Model() = default;
    virtual void register_kernels(KernelRegistry& registry) const = 0;
};

struct Kernel {
    std::string title;
    std::string category;
    std::vector<std::string> stages;
};

// Construct once per model. Stage IDs are the positions in the on-device row.
class KernelRegistry {
    std::map<std::string, Kernel> kernels;

public:
    explicit KernelRegistry(const Model& model) {
        model.register_kernels(*this);
        if (kernels.empty()) throw std::invalid_argument("No kernels registered");
    }

    template<class Stage>
    void add(std::string name, std::string title, std::string category,
             std::initializer_list<std::pair<Stage, const char*>> entries) {
        const auto count = static_cast<size_t>(Stage::Count);
        if (entries.size() != count)
            throw std::invalid_argument("Invalid kernel registration: " + name);

        std::vector<std::string> stages(count);
        for (auto [stage, label] : entries) {
            const auto index = static_cast<size_t>(stage);
            if (index >= count || !label || !*label || !stages[index].empty())
                throw std::invalid_argument("Invalid or duplicate stage in " + name);
            stages[index] = label;
        }
        add(std::move(name), std::move(title), std::move(category), std::move(stages));
    }

    void add(std::string name, std::string title, std::string category, std::vector<std::string> stages) {
        if (name.empty() || title.empty() || category.empty() || stages.empty())
            throw std::invalid_argument("Invalid kernel registration: " + name);
        for (const auto& label : stages)
            if (label.empty()) throw std::invalid_argument("Empty stage in " + name);
        Kernel kernel{std::move(title), std::move(category), std::move(stages)};
        if (!kernels.emplace(name, std::move(kernel)).second)
            throw std::invalid_argument("Duplicate kernel: " + name);
    }

    const Kernel& at(const std::string& name) const {
        const auto it = kernels.find(name);
        if (it == kernels.end()) throw std::invalid_argument("Unregistered kernel: " + name);
        return it->second;
    }
};
} // namespace galaxyprof
