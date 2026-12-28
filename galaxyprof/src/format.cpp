// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/format.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace galaxyprof {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
size_t product(const std::array<uint32_t, 3>& dims) {
    size_t n = 1;
    for (auto d : dims) {
        require(d && n <= SIZE_MAX / d, "Invalid launch dimensions");
        n *= d;
    }
    return n;
}

// The wire format uses fixed-width little-endian integers and counted strings.
static_assert(sizeof(int) == 4 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
struct Writer {
    Path path, temporary;
    std::ofstream out;
    explicit Writer(const Path& file) : path(file), temporary(file.string() + ".tmp"),
        out(temporary, std::ios::binary | std::ios::trunc) {
        out.exceptions(std::ios::badbit | std::ios::failbit);
    }
    ~Writer() {
        if (!temporary.empty()) {
            std::error_code error;
            std::filesystem::remove(temporary, error);
        }
    }
    void commit() {
        out.close();
        std::filesystem::rename(temporary, path);
        temporary.clear();
    }
    template<class T, std::enable_if_t<std::is_integral_v<T>, int> = 0> void put(T n) {
        out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    }
    void put(const std::string& s) {
        require(s.size() <= 65536, "Oversized metadata");
        put(uint32_t(s.size()));
        out.write(s.data(), s.size());
    }
    void anchor(Anchor a) { put(a.before); put(a.after); put(a.tick); }
};
struct Reader {
    std::ifstream in;
    uint64_t left;
    explicit Reader(const Path& file) : in(file, std::ios::binary), left(std::filesystem::file_size(file)) {
        in.exceptions(std::ios::badbit | std::ios::failbit);
    }
    void read(void* ptr, size_t bytes) {
        require(bytes <= left, "Truncated gprof file");
        in.read(static_cast<char*>(ptr), bytes);
        left -= bytes;
    }
    template<class T = int> T get() {
        T value;
        read(&value, sizeof(value));
        return value;
    }
    std::string string() {
        auto size = get<uint32_t>();
        require(size <= 65536, "Oversized metadata");
        std::string s(size, '\0');
        read(s.data(), size);
        return s;
    }
    Anchor anchor() { return {get<Time>(), get<Time>(), get<Time>()}; }
    void finish() const { require(!left, "Unexpected trailing gprof data"); }
};
void validate(const Launch& l) {
    require(l.step > 0 && l.rows >= 0 && !l.kernel.empty() && l.marks.size() == l.words(),
            "Invalid launch record");
    for (size_t i = 0; i < l.marks.size(); i += l.width()) {
        const auto* first = l.marks.data() + i + 1;
        require(*first > 0 && std::is_sorted(first, first + l.width() - 1), "Invalid device timestamps");
    }
}
} // namespace

size_t Launch::blocks() const { return product(grid); }
size_t Launch::words() const {
    require(!stages.empty() && stages.size() <= 65536 && product(block) <= 1024, "Invalid launch layout");
    const auto count = blocks();
    require(count <= SIZE_MAX / sizeof(int64_t) / width(), "Launch too large");
    return count * width();
}
Clock::Clock(const Record& r) {
    const auto& a = r.before;
    const auto& b = r.after;
    require(a.before > 0 && a.after >= a.before && b.before >= a.after && b.after >= b.before &&
            a.tick > 0 && b.tick > a.tick && r.clock_khz > 0, "Invalid clock anchors");
    tick = a.tick;
    midpoint = a.before + (a.after - a.before) / 2;
    uncertainty = std::max(a.after - a.before, b.after - b.before) / 2;
    scale = ((b.before - a.before) + double(b.after - a.after)) / (2 * (b.tick - a.tick));
    require(std::abs(scale * r.clock_khz / 1e6 - 1) <= 0.01, "Inconsistent wall clock rate");
}
Time Clock::operator()(Time t) const {
    return midpoint + Time(std::nearbyint((t - tick) * scale));
}
std::string cu_label(const std::string& arch, uint32_t id) {
    require(arch.substr(0, arch.find(':')) == "gfx936", "Unsupported architecture for physical CU decoding");
    return "SE" + std::to_string((id >> 13) & 7) + ".SH" + std::to_string((id >> 12) & 1) +
           ".CU" + std::to_string((id >> 8) & 15);
}
void save(const Path& file, const Record& r) {
    require(!r.session.empty() && r.rank >= 0 && !r.launches.empty(), "Empty capture");
    Clock clock(r);
    Writer w(file);
    w.put("galaxyprof:rank:1");
    w.put(r.session); w.put(r.arch); w.put(r.adapter);
    w.put(r.rank); w.put(r.device); w.put(r.clock_khz);
    w.put(uint8_t(r.graph)); w.put(uint8_t(r.mtp));
    w.anchor(r.before); w.anchor(r.after);
    w.put(uint32_t(r.host.size()));
    for (const auto& h : r.host) {
        w.put(h.model); w.put(h.mode); w.put(h.rows); w.put(h.begin); w.put(h.end);
    }
    w.put(uint32_t(r.launches.size()));
    for (const auto& l : r.launches) {
        validate(l);
        w.put(l.kernel); w.put(l.step); w.put(l.layer); w.put(l.rows); w.put(l.stream);
        for (auto n : l.grid) w.put(n);
        for (auto n : l.block) w.put(n);
        w.put(uint32_t(l.stages.size()));
        for (const auto& name : l.stages) w.put(name);
        w.put(uint64_t(l.marks.size()));
        w.out.write(reinterpret_cast<const char*>(l.marks.data()), l.marks.size() * sizeof(int64_t));
    }
    w.commit();
}
Record load(const Path& file) {
    Reader in(file);
    require(in.string() == "galaxyprof:rank:1", "Unsupported rank format");
    Record r;
    r.session = in.string(); r.arch = in.string(); r.adapter = in.string();
    r.rank = in.get(); r.device = in.get(); r.clock_khz = in.get();
    r.graph = in.get<uint8_t>(); r.mtp = in.get<uint8_t>();
    r.before = in.anchor(); r.after = in.anchor();
    Clock clock(r);
    for (auto n = in.get<uint32_t>(); n; --n) {
        Forward h{in.string(), in.string(), in.get(), in.get<Time>(), in.get<Time>()};
        require(h.end >= h.begin && h.rows >= 0, "Invalid CPU interval");
        r.host.push_back(std::move(h));
    }
    for (auto n = in.get<uint32_t>(); n; --n) {
        Launch l;
        l.kernel = in.string(); l.step = in.get(); l.layer = in.get(); l.rows = in.get();
        l.stream = in.get<uint64_t>();
        for (auto& v : l.grid) v = in.get<uint32_t>();
        for (auto& v : l.block) v = in.get<uint32_t>();
        const auto stages = in.get<uint32_t>();
        require(stages && stages <= 65536, "Invalid stage count");
        for (uint32_t i = 0; i < stages; ++i) l.stages.push_back(in.string());
        const auto words = in.get<uint64_t>();
        require(words == l.words() && words <= in.left / sizeof(int64_t), "Invalid timestamp size");
        l.marks.resize(words);
        in.read(l.marks.data(), words * sizeof(int64_t));
        validate(l);
        r.launches.push_back(std::move(l));
    }
    require(!r.session.empty() && r.rank >= 0 && !r.launches.empty(), "Empty capture");
    in.finish();
    return r;
}
void save_requests(const Path& file, const std::string& session, const std::vector<Request>& requests) {
    require(!requests.empty() && !session.empty(), "Empty request window");
    Writer w(file);
    w.put("galaxyprof:requests:1"); w.put(session); w.put(uint32_t(requests.size()));
    for (auto r : requests) {
        require(r.rank >= 0 && r.begin > 0 && r.end > r.begin, "Invalid request window");
        w.put(r.rank); w.put(r.begin); w.put(r.end);
    }
    w.commit();
}
std::vector<Request> load_requests(const Path& file, const std::string& session) {
    Reader in(file);
    require(in.string() == "galaxyprof:requests:1" && in.string() == session, "Wrong request session");
    std::vector<Request> result;
    for (auto n = in.get<uint32_t>(); n; --n) {
        Request r{in.get(), in.get<Time>(), in.get<Time>()};
        require(r.rank >= 0 && r.begin > 0 && r.end > r.begin, "Invalid request window");
        result.push_back(r);
    }
    require(!result.empty(), "Missing requests");
    in.finish();
    return result;
}
} // namespace galaxyprof
