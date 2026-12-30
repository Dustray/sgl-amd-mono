// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/bridge.h"
#include "dlpack.h"

namespace galaxyprof::bridge {
thread_local std::string error;

namespace {
size_t frame_words(const std::vector<Launch>& launches) {
    size_t total = 0;
    for (const auto& launch : launches) {
        if (!launch.marks.empty() || launch.kernel.empty() || launch.rows < 0)
            throw std::invalid_argument("Invalid launch in capture plan");
        const size_t words = launch.words();
        if (words > SIZE_MAX - total) throw std::overflow_error("Capture frame too large");
        total += words;
    }
    return total;
}

struct View {
    DLManagedTensor tensor{};
    Buffer buffer;
    int64_t shape[2];

    View(const Buffer& source, size_t offset, const Launch& launch)
        : buffer(source), shape{int64_t(launch.blocks()), int64_t(launch.width())} {
        tensor.dl_tensor = {buffer.data.get() + offset, {kDLROCM, buffer.device}, 2,
                            {kDLInt, 64, 1}, shape, nullptr, 0};
        tensor.manager_ctx = this;
        tensor.deleter = [](DLManagedTensor* handle) { delete static_cast<View*>(handle->manager_ctx); };
    }
};
} // namespace

Frame::Frame(std::vector<Launch> plan, size_t optional_tail)
    : launches(std::move(plan)), buffer(frame_words(launches)), required(launches.size() - optional_tail) {
    if (optional_tail >= launches.size()) throw std::invalid_argument("Invalid optional frame tail");
}

DLManagedTensor* Frame::view(const std::string& kernel, int layer, int rows) {
    if (cursor == launches.size()) throw std::logic_error("Too many kernel launches");
    const auto& launch = launches[cursor];
    if (launch.kernel != kernel || launch.layer != layer || launch.rows != rows)
        throw std::runtime_error("Unexpected kernel sequence");
    auto* view = new View(buffer, offset, launch);
    offset += launch.words();
    ++cursor;
    return &view->tensor;
}

void Frame::snapshot(Session& session, int step, int rows, uint64_t stream) {
    if (cursor < required) throw std::runtime_error("Incomplete capture frame");
    std::vector<Launch> batch(launches.begin(), launches.begin() + cursor);
    for (size_t i = 0; i < cursor; ++i) {
        auto& launch = batch[i];
        if (i < required && launch.rows != rows) throw std::runtime_error("Frame rows differ from the selected step");
        launch.step = step;
        launch.stream = stream;
    }
    auto used = buffer;
    used.words = offset;
    session.snapshot(std::move(batch), used);
    // Keep the graph views bound. An eager tail must be rebound on each replay.
    while (cursor > required) offset -= launches[--cursor].words();
}

Capture::Capture(Record info, int steps, int skip_steps)
    : session(std::move(info)), limit(steps), skip(skip_steps) {
    if (steps < 1 || skip_steps < 0) throw std::invalid_argument("Invalid capture plan");
}

int Capture::begin(const int* counts, int size) {
    if (saved >= limit) return 0;
    if (active_rows) throw std::logic_error("Previous step still active");
    ++step;
    if (!counts || step <= skip) return 0;
    active_rows = select_rows(counts, size);
    return active_rows ? step : 0;
}

void Capture::forward(const char* model, const char* mode, int rows) {
    if (model) session.begin_forward(model, mode, rows);
    else session.end_forward();
}

void Capture::snapshot(Frame& frame, uint64_t stream) {
    if (!active_rows) throw std::logic_error("No selected decode step");
    frame.snapshot(session, step, *active_rows, stream);
    active_rows.reset();
    ++saved;
}

void Capture::finish(const Path& path) {
    if (saved != limit) throw std::runtime_error("Incomplete decode steps");
    session.finish(path);
}
} // namespace galaxyprof::bridge

using namespace galaxyprof;
using namespace galaxyprof::bridge;

extern "C" {
const char* gp_error() { return error.c_str(); }
void gp_close(Capture* capture) { delete capture; }

int gp_forward(Capture* capture, const char* model, const char* mode, int rows) {
    return call([&] { capture->forward(model, mode, rows); });
}

int gp_begin(Capture* capture, const int* counts, int size, int* step) {
    return call([&] { *step = capture->begin(counts, size); });
}

void gp_release(Frame* frame) { delete frame; }

int gp_view(Frame* frame, const char* kernel, int layer, int rows, void** out) {
    return call([&] { *out = frame->view(kernel, layer, rows); });
}

int gp_snapshot(Capture* capture, Frame* frame, uint64_t stream) {
    return call([&] { capture->snapshot(*frame, stream); });
}

int gp_finish(Capture* capture, const char* path) {
    return call([&] { capture->finish(path); });
}

int gp_requests(const char* path, const char* id, const int* ranks, const int64_t* bounds, int count) {
    return call([&] {
        std::vector<Request> requests;
        for (int i = 0; i < count; ++i) requests.push_back({ranks[i], bounds[2*i], bounds[2*i+1]});
        save_requests(path, id, requests);
    });
}
}
