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
    const int width = sequence.size();
    const auto per_step = layers * width;
    if (r.launches.size() % per_step) throw std::runtime_error("Incomplete DeepSeek layer stack");
    for (size_t i = 0; i < r.launches.size(); ++i) {
        const auto& l = r.launches[i];
        const auto* kind = sequence[i % width];
        if (l.kernel != kind || l.stages != kernels().at(kind).stages || l.blocks() != blocks ||
            l.layer != int(i % per_step) / width || l.rows != rows || l.step != r.launches[i - i % per_step].step ||
            (i && i % per_step == 0 && l.step <= r.launches[i-1].step))
            throw std::runtime_error("Unexpected DeepSeek launch on rank " + std::to_string(r.rank));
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
