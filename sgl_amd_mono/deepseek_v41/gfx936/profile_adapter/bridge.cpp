// SPDX-License-Identifier: Apache-2.0
#include "model.h"
#include "galaxyprof/bridge.h"

namespace {
using namespace galaxyprof;
using namespace deepseek;

class DeepSeekCapture final : public bridge::Capture {
    const int rank;
    const bool mtp;
    const std::vector<int> owners;

    std::optional<int> select_rows(const int* counts, int size) const override {
        if (size != ranks) throw std::runtime_error("Invalid DP counts");
        std::vector<int> active;
        for (int i = 0; i < size; ++i) {
            if (counts[i]) active.push_back(i);
        }
        if (active != owners) return std::nullopt;
        if (!counts[rank]) return 0;
        return mtp ? verify_rows : decode_rows;
    }

public:
    DeepSeekCapture(Record info, int steps, int skip, const int* requests, int count)
        : Capture(info, steps, skip), rank(info.rank), mtp(info.mtp), owners(requests, requests + count) {}
};

std::vector<Launch> launch_plan(int rows, bool peer) {
    if ((rows != 0 && rows != decode_rows && rows != verify_rows) || (peer && rows))
        throw std::invalid_argument("Invalid local row count");
    const auto sequence = layer_kernels(rows != 0, peer);
    std::vector<Launch> launches;
    launches.reserve(sequence.size() * layers + 1);
    auto append = [&](const char* kind, int layer, int count) {
        auto& launch = launches.emplace_back();
        launch.layer = layer;
        launch.kernel = kind;
        launch.rows = count;
        launch.grid = {blocks, 1, 1};
        launch.block = {threads, 1, 1};
        launch.stages = kernels().at(kind).stages;
    };
    for (int layer = 0; layer < layers; ++layer)
        for (const auto* kind : sequence) append(kind, layer, rows);
    if (rows != decode_rows) append(k3, step_tail, rows ? k3_profile::Steps : 0);
    return launches;
}
} // namespace

extern "C" int gp_start(void** out, const char* id, int rank, int graph, int mtp, int steps, int skip,
                        const int* owners, int count) {
    return bridge::call([&] {
        if (rank < 0 || rank >= ranks || count < 1 || count > ranks || !owners)
            throw std::invalid_argument("Invalid capture plan");
        Record info;
        info.session = id;
        info.adapter = version;
        info.rank = rank;
        info.graph = graph;
        info.mtp = mtp;
        *out = static_cast<bridge::Capture*>(new DeepSeekCapture(std::move(info), steps, skip, owners, count));
    });
}

extern "C" int gp_frame(void** out, int rows, int peer) {
    return bridge::call([&] { *out = new bridge::Frame(launch_plan(rows, peer), rows != decode_rows); });
}
