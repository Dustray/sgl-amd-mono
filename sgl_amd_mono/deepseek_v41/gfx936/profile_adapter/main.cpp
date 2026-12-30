// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/export.h"
#include "model.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace deepseek {
using namespace galaxyprof;
Schedule schedule(const Record&, const Launch&);
void match_hip(Timeline&);

void validate(const Record& r, const std::vector<Request>& requests) {
    if (r.rank >= ranks) throw std::runtime_error("Unexpected DeepSeek rank");
    const auto owner = std::any_of(requests.begin(), requests.end(), [&](auto q) { return q.rank == r.rank; });
    const int rows = owner ? (r.mtp ? verify_rows : decode_rows) : 0;
    const bool peer = !owner && r.launches.front().kernel == k1_peer;
    const auto sequence = layer_kernels(owner, peer);
    size_t i = 0;
    while (i < r.launches.size()) {
        const int step = r.launches[i].step;
        if (i && step <= r.launches[i-1].step) throw std::runtime_error("Out-of-order DeepSeek steps");
        auto expect = [&](const char* kind, int layer, int count) {
            if (i == r.launches.size()) throw std::runtime_error("Incomplete DeepSeek layer stack");
            const auto& l = r.launches[i++];
            if (l.kernel != kind || l.stages != kernels().at(kind).stages || l.blocks() != blocks ||
                l.layer != layer || l.rows != count || l.step != step)
                throw std::runtime_error("Unexpected DeepSeek launch on rank " + std::to_string(r.rank));
        };
        for (int layer = 0; layer < layers; ++layer)
            for (const auto* kind : sequence) expect(kind, layer, rows);
        if (r.mtp && requests.size() == 1 && i < r.launches.size() && r.launches[i].kernel == k3)
            expect(k3, step_tail, owner ? k3_profile::Steps : 0);
    }
}
} // namespace deepseek

int main(int argc, char** argv) {
    using namespace deepseek;
    try {
        if ((argc != 4 && argc != 5) || std::string(argv[1]) != "merge" || std::string(argv[2]) != "--run-dir" ||
            (argc == 5 && std::string(argv[4]) != "--no-hipprof")) {
            std::cerr << "Usage: galaxyprof-deepseek merge --run-dir DIR [--no-hipprof]\n";
            return 2;
        }
        Path path(argv[3]);
        for (int rank = 0; rank < ranks; ++rank) {
            if (!std::filesystem::is_regular_file(path / "runtime" / ("rank-" + std::to_string(rank) + ".gprof")))
                throw std::runtime_error("Missing rank " + std::to_string(rank));
        }
        Adapter adapter{version, "deepseek_v41_serving_per_cu.pftrace", validate, schedule, match_hip, true};
        export_trace(path, adapter, argc == 4);
        std::cout << path / adapter.filename << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "galaxyprof-deepseek: " << error.what() << '\n';
        return 1;
    }
}
