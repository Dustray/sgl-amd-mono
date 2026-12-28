// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "format.h"
#include <memory>

namespace galaxyprof {
struct Buffer {
    std::shared_ptr<int64_t> data;
    int device;
    size_t words;
    explicit Buffer(size_t words);
};

class Session {
    struct Snapshot;
    Record record;
    std::vector<std::unique_ptr<Snapshot>> pending;
    bool active = false;
    size_t budget, used = 0;
public:
    explicit Session(Record info, size_t bytes = SIZE_MAX);
    ~Session();
    void begin_forward(std::string model, std::string mode, int rows);
    void end_forward();
    void snapshot(Launch launch, const Buffer& buffer);
    void snapshot(std::vector<Launch> launches, const Buffer& buffer);
    void finish(const Path& file);
};
} // namespace galaxyprof
