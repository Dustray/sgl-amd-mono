// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "capture.h"
#include <optional>
#include <stdexcept>

struct DLManagedTensor;

namespace galaxyprof::bridge {

// A frame owns the launch plan and a single allocation for all of its views.
// Graph replays reuse the same frame and snapshot it once per selected step.
class Frame {
    std::vector<Launch> launches;
    Buffer buffer;
    size_t required;
    size_t cursor = 0;
    size_t offset = 0;

public:
    explicit Frame(std::vector<Launch> plan, size_t optional_tail = 0);
    DLManagedTensor* view(const std::string& kernel, int layer, int rows);
    void snapshot(Session& session, int step, int rows, uint64_t stream);
};

class Capture {
    Session session;
    const int limit;
    const int skip;
    int step = 0;
    int saved = 0;
    std::optional<int> active_rows;

protected:
    // An empty result skips this step. A zero-row peer still participates.
    virtual std::optional<int> select_rows(const int* counts, int size) const = 0;

public:
    Capture(Record info, int steps, int skip_steps);
    virtual ~Capture() = default;
    int begin(const int* counts, int size);
    void forward(const char* model, const char* mode, int rows);
    void snapshot(Frame& frame, uint64_t stream);
    void finish(const Path& path);
};

extern thread_local std::string error;

template<class F>
int call(F action) {
    try {
        action();
        return 0;
    } catch (const std::exception& e) {
        error = e.what();
        return -1;
    }
}
} // namespace galaxyprof::bridge

// Model adapters supply gp_start and gp_frame. All other entry points are
// exported by the capture library and use the same opaque handles.
extern "C" {
const char* gp_error();
void gp_close(galaxyprof::bridge::Capture* capture);
int gp_forward(galaxyprof::bridge::Capture* capture, const char* model, const char* mode, int rows);
int gp_begin(galaxyprof::bridge::Capture* capture, const int* counts, int size, int* step);
void gp_release(galaxyprof::bridge::Frame* frame);
int gp_view(galaxyprof::bridge::Frame* frame, const char* kernel, int layer, int rows, void** out);
int gp_snapshot(galaxyprof::bridge::Capture* capture, galaxyprof::bridge::Frame* frame, uint64_t stream);
int gp_finish(galaxyprof::bridge::Capture* capture, const char* path);
int gp_requests(const char* path, const char* id, const int* ranks, const int64_t* bounds, int count);
}
