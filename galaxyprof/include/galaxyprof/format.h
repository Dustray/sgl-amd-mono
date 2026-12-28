// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace galaxyprof {
using Time = int64_t;
using Path = std::filesystem::path;
struct Anchor {
    Time before, after, tick;
};
struct Forward {
    std::string model, mode;
    int rows;
    Time begin, end;
};
struct Launch {
    std::string kernel;
    int step = 0, layer = 0, rows = 0;
    uint64_t stream = 0;
    std::array<uint32_t, 3> grid{1, 1, 1}, block{1, 1, 1};
    std::vector<std::string> stages;
    std::vector<int64_t> marks;
    size_t blocks() const;
    size_t width() const { return 1 + 2 * stages.size(); }
    size_t words() const;
};
struct Record {
    std::string session, arch, adapter;
    int rank = 0, device = 0, clock_khz = 0;
    bool graph = false, mtp = false;
    Anchor before{}, after{};
    std::vector<Forward> host;
    std::vector<Launch> launches;
};
struct Request {
    int rank;
    Time begin, end;
};
struct Clock {
    Time midpoint, tick, uncertainty;
    double scale;
    explicit Clock(const Record& record);
    Time operator()(Time ticks) const;
};
std::string cu_label(const std::string& arch, uint32_t hardware);
void save(const Path& path, const Record& record);
Record load(const Path& path);
void save_requests(const Path& path, const std::string& session, const std::vector<Request>& requests);
std::vector<Request> load_requests(const Path& path, const std::string& session);
} // namespace galaxyprof
