// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/export.h"
#include "model.h"
#include <algorithm>
#include <regex>
#include <stdexcept>

namespace deepseek {
using namespace galaxyprof;
namespace {
const std::string profiled = R"((?:\s*<\s*(?:\(bool\)\s*)?(?:true|1)\s*[,>]|ILb1E))";
const std::regex k1_pattern("dsv41_k1(?:_peer)?(?:_graph)?" + profiled);
const std::regex k2_pattern("dsv41_k2(?:_graph)?" + profiled);
const std::regex k3_pattern("dsv41_k3" + profiled);

void select_graph(Timeline& t) {
    auto& ops = t.operations;
    std::vector<size_t> ends;
    for (size_t i = 0; i < ops.size(); ++i) {
        if (!ops[i].copy && ops[i].name.find("dsv41_k2_graph") != std::string::npos &&
            std::regex_search(ops[i].name, k2_pattern)) ends.push_back(i);
    }
    if (ends.empty() || ends.size() % layers || size_t(t.steps.back().number) > ends.size() / layers)
        throw std::runtime_error("Incomplete graph trace");
    std::vector<size_t> boundaries;
    for (size_t i = 0; i < ends.size(); i += layers) {
        for (size_t j = i ? ends[i-1] + 1 : 0; j <= ends[i]; ++j) {
            const auto& name = ops[j].name;
            if (j == ends[i] || name == "_verify_slots" || name == "_verify_meta_kernel" ||
                name.find("dsv41_dspark_ffn") != std::string::npos || std::regex_search(name, k1_pattern)) {
                boundaries.push_back(j);
                break;
            }
        }
    }
    auto stop = ends.back() + 1;
    auto last = ops[ends.back()].end;
    while (stop < ops.size() && ops[stop].name.find("sample_wall_clock_kernel") == std::string::npos) {
        last = std::max(last, ops[stop].end);
        ++stop;
    }
    boundaries.push_back(stop);
    std::vector<Operation> selected;
    for (const auto& step : t.steps) {
        const auto first = boundaries.at(step.number-1);
        const auto next = boundaries.at(step.number);
        t.windows[step.number] = {ops[first].begin, next == stop ? last : ops[next].begin};
        selected.insert(selected.end(), ops.begin()+first, ops.begin()+next);
    }
    ops = std::move(selected);
}
} // namespace

void match_hip(Timeline& t) {
    if (t.graph) select_graph(t);
    std::vector<int> starts, ends, tails;
    int kernel = 0;
    for (auto& op : t.operations) {
        if (op.copy) continue;
        op.anchor = std::regex_search(op.name, k1_pattern);
        if (op.anchor) starts.push_back(kernel);
        if (std::regex_search(op.name, k2_pattern)) ends.push_back(kernel);
        if (std::regex_search(op.name, k3_pattern)) tails.push_back(kernel);
        ++kernel;
    }
    t.k2_count = ends.size();
    t.k3_count = tails.size();
    const bool has_k1 = !starts.empty();
    if (!has_k1) starts = ends;
    if (ends.size() != t.steps.size() * layers || starts.size() != ends.size())
        throw std::runtime_error("Incomplete HIP K1/K2 trace");
    t.between_key = has_k1 ? "first_k1_to_next_first_k1" : "first_k2_to_next_first_k2";
    size_t tail = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        if ((has_k1 && ends[i] <= starts[i]) || (i+1 < starts.size() && ends[i] >= starts[i+1]))
            throw std::runtime_error("Unexpected HIP kernel ordering");
        bool final = (i+1) % layers == 0;
        ++t.layers[(final ? ends[i]+1 : starts[i+1]) - starts[i]];
        if (final) {
            if (t.steps[i / layers].tail_end) {
                if (tail == tails.size() || tails[tail] <= ends[i] ||
                    (i+1 < starts.size() && tails[tail] >= starts[i+1]))
                    throw std::runtime_error("Missing or out-of-order HIP K3 launch");
                ++tail;
            }
            int begin = starts[i+1-layers];
            t.target_kernels.push_back(ends[i]+1-begin);
            if (i+1 < starts.size()) t.between.push_back(starts[i+1]-begin);
        }
    }
    if (tail != tails.size()) throw std::runtime_error("Unexpected HIP K3 launch");
}
} // namespace deepseek
