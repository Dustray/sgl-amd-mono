// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/format.h"
#ifdef GALAXYPROF_EXPORT
#include "galaxyprof/export.h"
#endif
#include <iostream>
#include <stdexcept>

#ifdef GALAXYPROF_HIP
void check_device(int device, const galaxyprof::Path& directory);
#endif

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "check" && std::string(argv[2]) == "--device") {
#ifdef GALAXYPROF_HIP
            check_device(std::stoi(argv[3]), {});
            return 0;
#endif
        }
        if (argc == 4 && std::string(argv[2]) == "--run-dir") {
            galaxyprof::Path path(argv[3]);
            if (std::string(argv[1]) == "example") {
#if defined(GALAXYPROF_HIP) && defined(GALAXYPROF_EXPORT)
                check_device(0, path);
#else
                throw std::runtime_error("Example requires HIP and export");
#endif
            } else if (std::string(argv[1]) != "merge") {
                throw std::invalid_argument("Unknown command");
            }
#ifdef GALAXYPROF_EXPORT
            galaxyprof::Adapter adapter;
            adapter.name = "generic";
            adapter.schedule = [](const auto&, const auto& launch) {
                return galaxyprof::Schedule{launch.kernel, "kernel", launch.stages,
                    [&launch](int stage, int) { return galaxyprof::Task{launch.stages[stage]}; }};
            };
            galaxyprof::export_trace(path, adapter);
            std::cout << path / adapter.filename << '\n';
            return 0;
#endif
        }
        std::cerr << "Usage: galaxyprof check --device N | example --run-dir DIR | merge --run-dir DIR\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "galaxyprof: " << e.what() << '\n';
        return 1;
    }
}
