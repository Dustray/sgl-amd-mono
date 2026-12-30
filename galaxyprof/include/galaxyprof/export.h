// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "format.h"
#include <functional>
#include <map>
#include <utility>

namespace galaxyprof {
using Interval = std::pair<Time, Time>;
struct Operation {
    int device;
    int64_t queue;
    Time begin, end;
    std::string name;
    bool copy, anchor = false;
};
std::vector<Operation> hip_operations(const Path& file);
std::vector<Interval> combine(std::vector<Interval> spans);

struct Task {
    std::string name;
    std::string barrier = "grid";
    bool peer = false, polling = false, mixed = false, show_poll = false;
    bool annotate_prior_wait = false, include_barrier_in_peer_wait = false;
};
struct Schedule {
    std::string title, category;
    std::vector<std::string> names;
    std::function<Task(int, int)> task;
    // A fused launch can span multiple model layers.
    std::function<int(int)> stage_layer;
};
struct Step {
    int number, rows;
    Time begin, end;
    Time tail_end = 0;
};
struct Timeline {
    std::vector<Step> steps;
    std::vector<Interval> anchors;
    std::vector<Operation> operations;
    std::map<int, Interval> windows;
    std::map<std::string, int> counts;
    std::map<int, int> layers;
    std::vector<int> target_kernels, between;
    std::string between_key;
    bool graph = false;
    int k2_count = 0, k3_count = 0;
};
struct Adapter {
    std::string name, filename = "galaxyprof.pftrace";
    std::function<void(const Record&, const std::vector<Request>&)> validate;
    std::function<Schedule(const Record&, const Launch&)> schedule;
    std::function<void(Timeline&)> match_hip;
    bool exclusive = false;
};
void export_trace(const Path& directory, const Adapter& adapter, bool hip = false);
} // namespace galaxyprof
