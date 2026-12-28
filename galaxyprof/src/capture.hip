// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/capture.h"
#include <hip/hip_runtime.h>
#include <chrono>
#include <stdexcept>

namespace galaxyprof {
namespace {
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
Time now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
__global__ void sample_wall_clock_kernel(int64_t* data) {
    *data = wall_clock64();
    return;
}
Anchor sample() {
    Buffer probe(1);
    int64_t* host;
    check(hipHostMalloc(&host, sizeof(int64_t)));
    std::unique_ptr<int64_t, decltype(&hipHostFree)> pinned(host, hipHostFree);
    Anchor best{0, INT64_MAX, 0};
    for (int i = 0; i <= 11; ++i) {
        auto start = now();
        sample_wall_clock_kernel<<<1, 1>>>(probe.data.get());
        check(hipGetLastError());
        check(hipMemcpyAsync(host, probe.data.get(), sizeof(int64_t), hipMemcpyDeviceToHost));
        check(hipStreamSynchronize(nullptr));
        auto end = now();
        if (i && end - start < best.after - best.before) best = {start, end, *host};
    }
    return best;
}
} // namespace

Buffer::Buffer(size_t count) : words(count) {
    if (!count || count > SIZE_MAX / sizeof(int64_t)) throw std::invalid_argument("Invalid buffer size");
    check(hipGetDevice(&device));
    int64_t* ptr;
    check(hipMalloc(&ptr, words * sizeof(int64_t)));
    data.reset(ptr, hipFree);
}

struct Session::Snapshot {
    Buffer source;
    size_t first, last;
    std::unique_ptr<int64_t, decltype(&hipHostFree)> host{nullptr, hipHostFree};
    hipEvent_t done = nullptr;
    Snapshot(const Buffer& buffer, size_t begin, size_t end) : source(buffer), first(begin), last(end) {
        int64_t* ptr;
        check(hipHostMalloc(&ptr, source.words * sizeof(int64_t)));
        host.reset(ptr);
        check(hipEventCreateWithFlags(&done, hipEventDisableTiming));
    }
    ~Snapshot() {
        if (done) {
            (void)hipEventSynchronize(done);
            (void)hipEventDestroy(done);
        }
    }
};

Session::Session(Record info, size_t bytes) : record(std::move(info)), budget(bytes) {
    if (!record.host.empty() || !record.launches.empty()) throw std::invalid_argument("Nonempty session");
    check(hipGetDevice(&record.device));
    hipDeviceProp_t props{};
    check(hipGetDeviceProperties(&props, record.device));
    record.arch = props.gcnArchName;
    cu_label(record.arch, 0);
    check(hipDeviceGetAttribute(&record.clock_khz, hipDeviceAttributeWallClockRate, record.device));
    record.before = sample();
}
Session::~Session() = default;
void Session::begin_forward(std::string model, std::string mode, int rows) {
    if (active || rows < 0) throw std::logic_error("Invalid forward start");
    record.host.push_back({std::move(model), std::move(mode), rows, now(), 0});
    active = true;
}
void Session::end_forward() {
    if (!active) throw std::logic_error("Missing forward start");
    record.host.back().end = now();
    active = false;
}
void Session::snapshot(Launch launch, const Buffer& buffer) {
    std::vector<Launch> launches;
    launches.push_back(std::move(launch));
    snapshot(std::move(launches), buffer);
    return;
}
void Session::snapshot(std::vector<Launch> launches, const Buffer& buffer) {
    if (buffer.device != record.device || launches.empty())
        throw std::invalid_argument("Capture buffer mismatch");
    size_t words = 0;
    for (const auto& launch : launches) {
        if (!launch.marks.empty() || launch.stream != launches.front().stream || launch.words() > buffer.words - words)
            throw std::invalid_argument("Invalid capture batch");
        words += launch.words();
    }
    if (words != buffer.words) throw std::invalid_argument("Capture buffer size mismatch");
    size_t bytes = buffer.words * sizeof(int64_t);
    if (bytes > budget - used) throw std::runtime_error("Capture needs " + std::to_string(used + bytes) + " bytes");
    auto begin = record.launches.size();
    auto copy = std::make_unique<Snapshot>(buffer, begin, begin + launches.size());
    auto stream = reinterpret_cast<hipStream_t>(launches.front().stream);
    check(hipMemcpyAsync(copy->host.get(), buffer.data.get(), bytes, hipMemcpyDeviceToHost, stream));
    auto status = hipEventRecord(copy->done, stream);
    if (status != hipSuccess) {
        check(hipStreamSynchronize(stream));
        check(status);
    }
    pending.push_back(std::move(copy));
    for (auto& launch : launches) record.launches.push_back(std::move(launch));
    used += bytes;
}
void Session::finish(const Path& file) {
    if (active || pending.empty()) throw std::logic_error("Invalid session end");
    record.after = sample();
    for (auto& copy : pending) {
        check(hipEventSynchronize(copy->done));
        auto* ptr = copy->host.get();
        for (size_t index = copy->first; index < copy->last; ++index) {
            auto& launch = record.launches[index];
            auto words = launch.words();
            launch.marks.assign(ptr, ptr + words);
            ptr += words;
        }
        copy.reset();
    }
    pending.clear();
    save(file, record);
}
} // namespace galaxyprof
