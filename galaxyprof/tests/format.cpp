// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/format.h"
#include "galaxyprof/model.h"
#include <iostream>
#include <stdexcept>

using namespace galaxyprof;
namespace {
enum class Phase { Load, Store, Count };

struct ExampleModel : Model {
    void register_kernels(KernelRegistry& registry) const override {
        registry.add<Phase>("copy", "Copy", "kernel", {
            {Phase::Store, "store"}, {Phase::Load, "load"}
        });
    }
};

struct DuplicateStage : Model {
    void register_kernels(KernelRegistry& registry) const override {
        registry.add<Phase>("copy", "Copy", "kernel", {
            {Phase::Load, "load"}, {Phase::Load, "store"}
        });
    }
};
} // namespace

int main() {
    KernelRegistry registry(ExampleModel{});
    if (registry.at("copy").stages != std::vector<std::string>{"load", "store"}) return 1;
    try {
        KernelRegistry invalid(DuplicateStage{});
        return 1;
    } catch (const std::invalid_argument&) {
        // A repeated stage ID would leave an unlabelled timestamp pair.
    }
    Record r;
    r.arch = "gfx936";
    r.session = "test";
    r.adapter = "generic";
    r.clock_khz = 25000;
    r.before = {100, 120, 1};
    r.after = {4100, 4120, 101};
    Launch l;
    l.kernel = "test";
    l.step = 1;
    l.stages = {"work"};
    l.marks = {int64_t(1) << 32, 2, 5};
    r.launches.push_back(l);
    Path file = "format-test.gprof";
    save(file, r);
    auto result = load(file);
    if (result.launches.at(0).marks != l.marks || Clock(result)(5) != 270 ||
        cu_label(r.arch, 0x2300) != "SE1.SH0.CU3") return 1;
    std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
    try {
        load(file);
        return 1;
    } catch (const std::runtime_error&) {
        std::filesystem::remove(file);
    }
    return 0;
}
