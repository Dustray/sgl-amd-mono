// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/capture.h"
#include "galaxyprof/device.h"
#include <chrono>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
using namespace galaxyprof;
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
Time now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
__global__ void example(int64_t* trace) {
    begin<true, 2>(trace);
    __syncthreads();
    mark_end<true, 2>(trace, 0);
    __syncthreads();
    mark_start<true, 2>(trace, 1);
    __syncthreads();
    end<true, 2>(trace);
    return;
}
} // namespace

void check_device(int device, const Path& directory) {
    check(hipSetDevice(device));
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, device));
    const unsigned count = props.multiProcessorCount;
    const auto start = now();
    Record info;
    info.session = std::to_string(start);
    info.adapter = "generic";
    Session session(info);
    Launch l;
    l.kernel = "example";
    l.stages = {"first", "second"};
    l.grid = {count, 2, 2};
    l.block = {32, 2, 2};
    Buffer buffer(l.words());
    check(hipMemset(buffer.data.get(), 0, buffer.words * sizeof(int64_t)));
    session.begin_forward("target", "DECODE", 1);
    for (int step = 1; step <= 2; ++step) {
        l.step = step;
        example<<<dim3(count, 2, 2), dim3(32, 2, 2)>>>(buffer.data.get());
        check(hipGetLastError());
        session.snapshot(l, buffer);
    }
    session.end_forward();
    auto runtime = (directory.empty() ? Path(".") : directory) / "runtime";
    auto file = runtime / "rank-0.gprof";
    if (directory.empty()) file = ".galaxyprof-check-" + info.session + ".gprof";
    else if (!std::filesystem::create_directories(runtime)) throw std::runtime_error("Output directory exists");
    session.finish(file);
    auto captured = load(file);
    if (directory.empty()) std::filesystem::remove(file);
    else save_requests(runtime / "requests.gprof", info.session, {{0, start, now()}});
    std::set<std::string> units;
    for (const auto& launch : captured.launches) {
        for (size_t i = 0; i < launch.marks.size(); i += launch.width())
            units.insert(cu_label(captured.arch, uint32_t(launch.marks[i])));
    }
    if (units.size() != count) throw std::runtime_error("Device self-check did not cover every CU");
    std::cout << captured.arch << " " << units.size() << " CUs, " << l.blocks()
              << " blocks per launch, " << captured.launches.size() << " launches\n";
}
