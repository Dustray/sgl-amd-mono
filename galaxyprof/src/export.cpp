// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/export.h"
#include "perfetto_trace.pb.h"
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>

namespace galaxyprof {
std::vector<Interval> combine(std::vector<Interval> spans) {
    std::sort(spans.begin(), spans.end());
    std::vector<Interval> result;
    for (auto [start, end] : spans) {
        if (!result.empty() && start <= result.back().second)
            result.back().second = std::max(end, result.back().second);
        else
            result.emplace_back(start, end);
    }
    return result;
}

namespace {
using namespace perfetto::protos;
using Details = std::vector<std::pair<std::string, Time>>;
using Track = int;
void require(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}
template<class T> double median(std::vector<T> values) {
    require(!values.empty(), "Missing samples");
    std::sort(values.begin(), values.end());
    return (double(values[(values.size()-1)/2]) + values[values.size()/2]) / 2;
}
struct Output {
    Path path, temporary;
    std::ofstream stream;
    explicit Output(const Path& file) : path(file), temporary(file.string() + ".tmp"),
        stream(temporary, std::ios::binary | std::ios::trunc) {
        stream.exceptions(std::ios::badbit | std::ios::failbit);
    }
    ~Output() {
        if (!temporary.empty()) {
            std::error_code ec;
            std::filesystem::remove(temporary, ec);
        }
    }
    void commit() {
        stream.close();
        std::filesystem::rename(temporary, path);
        temporary.clear();
    }
};
struct Csv {
    Path path, temporary;
    gzFile file;
    explicit Csv(const Path& dest) : path(dest), temporary(dest.string() + ".tmp"),
        file(gzopen(temporary.c_str(), "wb1")) {
        require(file, "Cannot open " + temporary.string());
    }
    ~Csv() {
        if (file) gzclose(file);
        if (!temporary.empty()) {
            std::error_code ec;
            std::filesystem::remove(temporary, ec);
        }
    }
    void write(const std::string& row) {
        require(gzwrite(file, row.data(), row.size()) == int(row.size()), "CSV write failed");
    }
    void commit() {
        int status = gzclose(file);
        file = nullptr;
        require(status == Z_OK, "CSV close failed");
        std::filesystem::rename(temporary, path);
        temporary.clear();
    }
};
std::string csv(const std::string& value) {
    if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
    std::string result = "\"";
    for (char c : value) {
        if (c == '"') result += '"';
        result += c;
    }
    return result + '"';
}

struct Writer {
    Time origin;
    Output trace, grid;
    Csv cu;
    Trace packets;
    int tracks = 0;
    std::map<std::string, int> counts;
    std::set<std::pair<int, std::string>> units;
    Writer(const Path& path, const std::string& name, Time start)
        : origin(start), trace(path / name), grid(path / "grid-stages.csv"), cu(path / "cu-stages.csv.gz") {
        grid.stream << "rank,step,layer,kernel,stage,rows,active_cus,compute_us,median_wait_us,max_wait_us,"
                       "mean_work_us,mean_idle_us,mixed_us\n" << std::setprecision(15);
        cu.write("rank,step,layer,kernel,cu,block,stage,task,assigned,start_ns,work_ns,arrival_ns,"
                 "wait_ns,barrier,peer_wait_ns,idle_ns,mixed_ns\n");
    }
    void flush() {
        require(packets.SerializeToOstream(&trace.stream), "Perfetto write failed");
        packets.Clear();
    }
    Track track(int pid, const std::string& title, bool process = false) {
        auto* desc = packets.add_packet()->mutable_track_descriptor();
        desc->set_uuid(++tracks);
        if (process) {
            desc->mutable_process()->set_pid(pid);
            desc->mutable_process()->set_process_name(title);
        } else {
            auto* thread = desc->mutable_thread();
            thread->set_pid(pid);
            thread->set_tid(1000 + tracks);
            thread->set_thread_name(title);
        }
        return tracks;
    }
    TrackEvent* event(Track track, Time ts, TrackEvent::Type kind) {
        require(ts >= origin, "Timestamp precedes trace origin");
        auto* packet = packets.add_packet();
        packet->set_trusted_packet_sequence_id(1);
        packet->set_timestamp(ts - origin);
        auto* event = packet->mutable_track_event();
        event->set_track_uuid(track);
        event->set_type(kind);
        return event;
    }
    void span(Track track, Time start, Time end, const std::string& name, const std::string& category,
              const Details& args = {}) {
        if (end <= start) return;
        auto* e = event(track, start, TrackEvent::TYPE_SLICE_BEGIN);
        e->set_name(name);
        e->add_categories(category);
        for (auto& [key, value] : args) {
            auto* annotation = e->add_debug_annotations();
            annotation->set_name(key);
            annotation->set_int_value(value);
        }
        event(track, end, TrackEvent::TYPE_SLICE_END);
        ++counts[category];
        if (packets.packet_size() >= 4096) flush();
    }
    void commit() {
        flush();
        trace.commit(); grid.commit(); cu.commit();
    }
};

// A track is a stack of slices. Concurrent blocks on the same CU need distinct lanes.
struct Lanes {
    std::vector<std::pair<Track, Time>> tracks;
    Track select(Writer& writer, int pid, const std::string& name, Interval span) {
        for (auto& [track, end] : tracks) {
            if (end <= span.first) {
                end = span.second;
                return track;
            }
        }
        auto label = tracks.empty() ? name : name + " (" + std::to_string(tracks.size()+1) + ")";
        tracks.emplace_back(writer.track(pid, label), span.second);
        return tracks.back().first;
    }
};

struct Rank {
    int id;
    Clock clock;
    Timeline timeline;
    std::vector<Time> host_starts;
    std::map<std::string, Lanes> units, kernels;
    Lanes grids;
    std::set<std::string> expected_units;
    int target;
    Rank(Writer& w, const Record& r) : id(r.rank), clock(r) {
        timeline.graph = r.graph;
        target = w.track(id, r.mtp ? "Target Verify" : "Target Decode");
        std::map<std::string, Track> cpu;
        cpu["target"] = w.track(id, "CPU target");
        if (r.mtp) cpu["draft"] = w.track(id, "CPU draft");
        for (const auto& h : r.host) {
            if (!cpu.count(h.model)) cpu[h.model] = w.track(id, "CPU " + h.model);
            w.span(cpu[h.model], h.begin, h.end, h.model == "draft" ? "Draft" : h.mode,
                   h.model + "_dispatch", {{"rows", h.rows}});
            if (r.mtp ? (h.model == "draft" && h.mode == "TARGET_VERIFY")
                      : (h.model == "target" && h.mode == "DECODE"))
                host_starts.push_back(h.begin);
        }
    }
};

struct Block {
    std::string unit;
    Track track;
    std::vector<Time> ticks;
};
void render_stage(Writer& w, Rank& rank, const Launch& l, const Schedule& schedule,
                  const std::vector<Block>& blocks, int index) {
    const auto& name = schedule.names[index];
    const auto& kernel = schedule.title;
    const int layer = schedule.stage_layer ? schedule.stage_layer(index) : l.layer;
    std::vector<Interval> intervals;
    std::vector<Time> waits;
    std::set<std::string> active;
    Time idle_total = 0, work_total = 0, mixed_total = 0;
    for (size_t b = 0; b < blocks.size(); ++b) {
        const auto& block = blocks[b];
        const auto& times = block.ticks;
        Time begin = times[2 * index], end = times[2 * index + 1];
        Time release = index + 1 < int(schedule.names.size()) ? times[2 * index + 2] : end;
        auto task = schedule.task(index, b);
        Time mixed = task.mixed ? end - begin : 0;
        Time work = !task.name.empty() && !task.polling && !mixed ? end - begin : 0;
        Time polling = task.polling ? end - begin : 0;
        Time wait = release - end + polling;
        Time idle = release - begin - work - mixed;
        waits.push_back(wait);
        idle_total += idle;
        mixed_total += mixed;
        work_total += work;
        Details args{{"step", l.step}, {"layer", layer}, {"block", Time(b)}};
        if (polling && task.show_poll)
            w.span(block.track, begin, end, kernel + " " + (task.name.empty() ? name : task.name), "cu_peer", args);
        if (work) {
            intervals.emplace_back(begin, end);
            active.insert(block.unit);
            if (task.annotate_prior_wait && index)
                args.emplace_back(task.peer ? "idle_before_ns" : "grid_wait_before_ns", begin - times[2*index-1]);
            w.span(block.track, begin, end, kernel + " " + task.name, task.peer ? "cu_peer" : "cu_compute", args);
        }
        if (task.include_barrier_in_peer_wait)
            polling = wait;
        std::ostringstream row;
        row << rank.id << ',' << l.step << ',' << layer << ',' << csv(kernel) << ',' << block.unit
            << ',' << b << ',' << csv(name) << ',' << csv(task.name) << ',' << (work > 0) << ','
            << begin - w.origin << ',' << work << ',' << end - w.origin << ',' << wait << ','
            << (release > end ? task.barrier : "") << ',' << polling << ',' << idle << ',' << mixed << '\n';
        w.cu.write(row.str());
    }
    Time total = 0;
    for (auto span : combine(std::move(intervals))) {
        auto lane = rank.grids.select(w, rank.id, "grid (all CUs): active work", span);
        w.span(lane, span.first, span.second, kernel + " " + name, "grid_stage",
               {{"step", l.step}, {"layer", layer}, {"active_cus", Time(active.size())}, {"rows", l.rows}});
        total += span.second - span.first;
    }
    double denominator = 1000.0 * blocks.size();
    w.grid.stream << rank.id << ',' << l.step << ',' << layer << ',' << csv(kernel) << ',' << csv(name)
        << ',' << l.rows << ',' << active.size() << ',' << total / 1000.0 << ',' << median(waits) / 1000.0
        << ',' << *std::max_element(waits.begin(), waits.end()) / 1000.0 << ',' << work_total / denominator
        << ',' << idle_total / denominator << ',' << mixed_total / 1000.0 << '\n';
}

void render(Writer& w, Rank& rank, const Record& r, const Adapter& adapter) {
    auto& timeline = rank.timeline;
    Time previous_end = 0;
    for (auto& l : r.launches) {
        auto schedule = adapter.schedule(r, l);
        require(schedule.names.size() == l.stages.size(), "Stage count mismatch");
        std::vector<Block> blocks;
        std::set<std::string> units;
        Interval span{INT64_MAX, 0};
        for (size_t b = 0; b < l.blocks(); ++b) {
            const auto* data = l.marks.data() + b * l.width();
            auto unit = cu_label(r.arch, uint32_t(data[0]));
            std::vector<Time> times;
            for (size_t i = 1; i < l.width(); ++i) times.push_back(rank.clock(data[i]));
            span.first = std::min(span.first, times.front());
            span.second = std::max(span.second, times.back());
            units.insert(unit);
            w.units.emplace(r.rank, unit);
            auto lane = rank.units[unit].select(w, 100 + r.rank, unit, {times.front(), times.back()});
            blocks.push_back({unit, lane, std::move(times)});
        }
        if (adapter.exclusive) {
            if (rank.expected_units.empty()) rank.expected_units = units;
            require(units.size() == l.blocks() && units == rank.expected_units, "Unexpected CU placement");
            require(previous_end <= span.first, "Overlapping target launches");
        }
        previous_end = span.second;
        const bool tail = l.layer < 0;
        auto track = rank.kernels[l.kernel].select(w, r.rank, schedule.title + (tail ? " launches" : " launches by layer"), span);
        auto layer = std::to_string(l.layer);
        if (layer.size() == 1) layer = "0" + layer;
        w.span(track, span.first, span.second, tail ? schedule.title : "Layer " + layer + " " + schedule.title, schedule.category,
               {{"step", l.step}, {"layer", l.layer}, {"rows", l.rows}});
        for (size_t i = 0; i < schedule.names.size(); ++i) render_stage(w, rank, l, schedule, blocks, i);
        ++timeline.counts[schedule.category];
        if (tail) {
            require(!timeline.steps.empty() && timeline.steps.back().number == l.step, "Missing target before tail");
            timeline.steps.back().tail_end = span.second;
            continue;
        }
        if (schedule.category == "k1") timeline.anchors.push_back(span);
        if (timeline.steps.empty() || timeline.steps.back().number != l.step)
            timeline.steps.push_back({l.step, l.rows, span.first, span.second});
        auto& step = timeline.steps.back();
        step.begin = std::min(step.begin, span.first);
        step.end = std::max(step.end, span.second);
    }
    for (auto step : timeline.steps) {
        auto type = r.mtp ? "Verify" : "Decode";
        w.span(rank.target, step.begin, step.end, type + std::string(" ") + std::to_string(step.number),
               r.mtp ? "verify" : "decode", {{"step", step.number}});
    }
}
struct Alignment {
    Time offset = 0, residual = 0;
    int extended = 0, matched = 0;
};
Alignment align(const std::map<int, Rank>& ranks) {
    std::vector<std::pair<Interval, Interval>> pairs;
    std::vector<Time> offsets;
    for (auto& [id, rank] : ranks) {
        auto& t = rank.timeline;
        size_t n = 0;
        for (auto& op : t.operations) {
            if (!op.anchor) continue;
            require(n < t.anchors.size(), "Extra HIP launch");
            auto target = t.anchors[n++];
            pairs.push_back({target, {op.begin, op.end}});
            const auto delta = target.first - op.begin + target.second - op.end;
            offsets.push_back(delta / 2 - (delta < 0 && delta % 2));
        }
        require(n == t.anchors.size(), "Missing HIP launch on rank " + std::to_string(id));
    }
    require(!offsets.empty(), "No HIP alignment anchors");
    Alignment result;
    // HIP timestamps are absolute ns. Center before conversion to double.
    const Time base = offsets.front();
    for (auto& value : offsets) value -= base;
    result.offset = base + Time(std::nearbyint(median(offsets)));
    result.matched = offsets.size();
    for (size_t i = 0; i < offsets.size(); ++i) {
        auto error = std::abs(offsets[i] + base - result.offset);
        result.residual = std::max(result.residual, error);
        if (error <= 500000) continue;
        auto [gpu, hip] = pairs[i];
        auto left = gpu.first - hip.first - result.offset;
        auto right = hip.second + result.offset - gpu.second;
        require(std::min(left, right) >= -500000 && std::min(std::abs(left), std::abs(right)) <= 500000,
                "HIP timestamp alignment failed");
        ++result.extended;
    }
    return result;
}

void render_hip(Writer& w, const Rank& rank, Time offset, Time until) {
    auto& t = rank.timeline;
    std::map<int64_t, Lanes> streams;
    std::vector<Interval> busy;
    for (const auto& op : t.operations) {
        Interval span{op.begin + offset, op.end + offset};
        busy.push_back(span);
        if (span.first < w.origin || (t.windows.empty() && span.first >= until)) continue;
        auto lane = streams[op.queue].select(w, rank.id, "HIP stream " + std::to_string(op.queue), span);
        w.span(lane, span.first, span.second, op.name, op.copy ? "hip_copy" : "hip_kernel");
    }
    busy = combine(std::move(busy));
    auto gap = w.track(rank.id, "Between target steps (HIP)");
    for (size_t i = 1; i < t.steps.size(); ++i) {
        auto a = t.steps[i-1], b = t.steps[i];
        if (b.number != a.number + 1 || a.end >= b.begin) continue;
        auto cursor = a.end;
        auto emit = [&](Time end) {
            w.span(gap, cursor, end, "No recorded HIP kernel or copy", "hip_gap", {{"step", a.number}});
        };
        for (auto [start, end] : busy) {
            if (end <= cursor) continue;
            if (start >= b.begin) break;
            emit(start);
            cursor = end;
        }
        emit(b.begin);
    }
}

void render_steps(Writer& w, const Rank& rank, bool mtp, bool hip, Time begin, Time end, Time offset) {
    const auto& t = rank.timeline;
    if (!hip || !t.windows.empty()) {
        auto coverage = w.track(rank.id, "HIP capture");
        if (!hip) {
            w.span(coverage, begin, std::max({end, t.steps.back().end, t.steps.back().tail_end}),
                   "No HIP trace supplied (device stages only)", "hip_not_collected");
        } else {
            auto cursor = begin;
            for (auto& [step, window] : t.windows) {
                w.span(coverage, cursor, window.first + offset, "Outside selected HIP decode steps", "hip_not_selected");
                cursor = window.second + offset;
            }
            w.span(coverage, cursor, end, "Outside selected HIP decode steps", "hip_not_selected");
        }
    }
    auto track = w.track(rank.id, "Decode Step");
    Time previous = 0;
    for (size_t i = 0; i < t.steps.size(); ++i) {
        auto s = t.steps[i];
        Time first = s.begin, last = std::max(s.end, s.tail_end);
        if (auto it = t.windows.find(s.number); it != t.windows.end()) {
            first = it->second.first + offset;
            last = it->second.second + offset;
        } else {
            if (s.number <= int(rank.host_starts.size())) first = std::min(first, rank.host_starts[s.number - 1]);
            if (s.number < int(rank.host_starts.size())) last = std::max(last, rank.host_starts[s.number]);
        }
        if (i + 1 < t.steps.size()) last = std::min(last, t.steps[i+1].begin);
        w.span(track, std::max(previous, first), last, "Decode Step " + std::to_string(s.number), "decode_step",
               {{"step", s.number}, {"mtp", mtp}, {"rows", s.rows}});
        previous = last;
    }
}

template<class T> void array(std::ostream& out, const std::vector<T>& values) {
    out << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}
template<class K> void counts(std::ostream& out, const std::map<K, int>& values) {
    out << '{';
    bool first = true;
    for (auto& [name, n] : values) {
        if (!first) out << ',';
        first = false;
        out << '"' << name << "\":" << n;
    }
    out << '}';
}
void summary(std::ostream& out, Writer& w, const std::map<int, Rank>& ranks, bool mtp, bool hip, Alignment a) {
    const auto& first = ranks.begin()->second.timeline;
    std::vector<int> ids, steps;
    for (auto& [id, rank] : ranks) ids.push_back(id);
    for (auto& step : first.steps) steps.push_back(step.number);
    out << std::setprecision(17) << "{\"format_version\":1,\"trace\":" << std::quoted(w.trace.path.filename().string())
        << ",\"cu_stages\":\"cu-stages.csv.gz\",\"mtp\":" << std::boolalpha << mtp
        << ",\"cu_tracks\":" << w.units.size() << ",\"tracks\":" << w.tracks
        << ",\"k1_launches\":" << w.counts["k1"] << ",\"k2_full_launches\":" << w.counts["k2"]
        << ",\"k3_launches\":" << w.counts["k3"] << ",\"ranks\":";
    array(out, ids);
    out << ",\"decode_steps\":";
    array(out, steps);
    out << ",\"events\":";
    counts(out, w.counts);
    out << ",\"launches_by_rank\":{";
    for (auto& [id, rank] : ranks) {
        if (id != ids.front()) out << ',';
        out << '"' << id << "\":";
        auto launches = rank.timeline.counts;
        if (launches.count("k2")) launches["k1"] += 0;
        counts(out, launches);
    }
    out << "},\"clock_alignment\":[";
    for (auto& [id, rank] : ranks) {
        if (id != ids.front()) out << ',';
        out << "{\"rank\":" << id << ",\"ns_per_tick\":" << rank.clock.scale
            << ",\"max_anchor_half_width_ns\":" << rank.clock.uncertainty << '}';
    }
    out << "],\"hip_capture\":\"" << (hip ? "captured" : "not_collected") << "\",\"hip\":";
    if (!hip) {
        out << "null}\n";
        return;
    }
    out << "{\"raw_trace\":\"serving.db\",\"operations\":" << w.counts["hip_kernel"] + w.counts["hip_copy"]
        << ",\"offset_ns\":" << a.offset << ",\"matched_k1_launches\":" << a.matched
        << ",\"max_alignment_residual_ns\":" << a.residual << ",\"k1_extended_hip_intervals\":" << a.extended
        << ",\"launches_by_rank\":{";
    for (auto& [id, rank] : ranks) {
        if (id != ids.front()) out << ',';
        const auto& t = rank.timeline;
        out << '"' << id << "\":{\"k1\":" << t.anchors.size() << ",\"k2\":" << t.k2_count
            << ",\"k3\":" << t.k3_count << ",\"kernels_per_layer_histogram\":";
        counts(out, t.layers);
        out << ",\"target_layer_kernels\":";
        array(out, t.target_kernels);
        out << ",\"" << t.between_key << "\":";
        array(out, t.between);
        out << '}';
    }
    out << "}}}\n";
}
} // namespace

void export_trace(const Path& directory, const Adapter& adapter, bool hip) {
    auto runtime = directory / "runtime";
    std::map<int, Path> files;
    for (auto& entry : std::filesystem::directory_iterator(runtime)) {
        auto name = entry.path().filename().string();
        if (name.rfind("rank-", 0) != 0 || entry.path().extension() != ".gprof") continue;
        int id = std::stoi(name.substr(5));
        require(id >= 0 && name == "rank-" + std::to_string(id) + ".gprof", "Invalid rank filename");
        files.emplace(id, entry.path());
    }
    require(!files.empty(), "No rank records");
    auto first = load(files.begin()->second);
    auto session = first.session;
    auto mtp = first.mtp;
    auto graph = first.graph;
    auto requests = load_requests(runtime / "requests.gprof", first.session);
    Time begin = INT64_MAX, end = 0;
    for (auto& req : requests) {
        begin = std::min(begin, req.begin);
        end = std::max(end, req.end);
    }
    Writer writer(directory, adapter.filename, begin - 1000000);
    std::map<int, Rank> ranks;
    std::vector<std::pair<int, bool>> expected;
    for (auto& [id, file] : files) {
        auto record = id == files.begin()->first ? std::move(first) : load(file);
        require(record.rank == id && record.adapter == adapter.name && record.session == session &&
                record.mtp == mtp && record.graph == graph, "Wrong rank, model or capture session");
        if (adapter.validate) adapter.validate(record, requests);
        writer.track(id, "rank " + std::to_string(id) + " (device stages)", true);
        writer.track(100 + id, "rank " + std::to_string(id) + " (per-CU occupancy)", true);
        auto [it, inserted] = ranks.try_emplace(id, writer, record);
        auto& rank = it->second;
        render(writer, rank, record, adapter);
        std::vector<std::pair<int, bool>> steps;
        for (auto& s : rank.timeline.steps) steps.emplace_back(s.number, s.tail_end != 0);
        if (expected.empty()) expected = steps;
        require(steps == expected, "Inconsistent capture steps");
    }
    Alignment alignment;
    if (hip) {
        require(bool(adapter.match_hip), "HIP matching requires a model adapter");
        for (auto& op : hip_operations(directory / "serving.db")) {
            auto it = ranks.find(op.device);
            if (it != ranks.end()) it->second.timeline.operations.push_back(std::move(op));
        }
        for (auto& [id, rank] : ranks) adapter.match_hip(rank.timeline);
        alignment = align(ranks);
    }
    for (auto& [id, rank] : ranks) {
        if (hip) render_hip(writer, rank, alignment.offset, end + 1000000);
        render_steps(writer, rank, mtp, hip, begin, end, alignment.offset);
    }
    Output report(directory / "trace-summary.json");
    summary(report.stream, writer, ranks, mtp, hip, alignment);
    writer.commit();
    report.commit();
}
} // namespace galaxyprof
