// SPDX-License-Identifier: Apache-2.0
#include "galaxyprof/export.h"
#include <sqlite3.h>
#include <algorithm>
#include <memory>
#include <regex>
#include <stdexcept>

namespace galaxyprof {
namespace {
using Statement = std::unique_ptr<sqlite3_stmt, decltype(&sqlite3_finalize)>;
Statement query(sqlite3* db, const std::string& sql) {
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK)
        throw std::runtime_error(sqlite3_errmsg(db));
    return {stmt, sqlite3_finalize};
}
bool next(sqlite3_stmt* stmt) {
    int rc = sqlite3_step(stmt);
    if (rc != SQLITE_DONE && rc != SQLITE_ROW)
        throw std::runtime_error(sqlite3_errmsg(sqlite3_db_handle(stmt)));
    return rc == SQLITE_ROW;
}
std::string text(sqlite3_stmt* stmt, int index) {
    const auto* value = sqlite3_column_text(stmt, index);
    if (!value) throw std::runtime_error("Missing HIP operation name");
    return reinterpret_cast<const char*>(value);
}
} // namespace

std::vector<Operation> hip_operations(const Path& file) {
    sqlite3* handle = nullptr;
    int rc = sqlite3_open_v2(file.c_str(), &handle, SQLITE_OPEN_READONLY, nullptr);
    std::unique_ptr<sqlite3, decltype(&sqlite3_close)> db(handle, sqlite3_close);
    if (rc != SQLITE_OK) throw std::runtime_error("Cannot open " + file.string());
    auto tables = query(handle, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name");
    std::vector<Operation> operations;
    const std::regex valid("(HIPOPS|HIPCOPY)_[0-9_]+");
    while (next(tables.get())) {
        auto table = text(tables.get(), 0);
        if (!std::regex_match(table, valid)) continue;
        bool copy = table.compare(0, 7, "HIPCOPY") == 0;
        std::string field = copy ? "op.Kind" : "s.STR_NAME";
        auto sql = "SELECT op.dev_id,op.queue_id,op.BeginNs,op.DurationNs," + field +
                   " FROM " + table + " op";
        if (!copy) sql += " LEFT JOIN STR_TABLE s ON s.PID=op.pid AND s.STR_ID=op.Name AND s.TYPE=6";
        auto stmt = query(handle, sql + " WHERE op.DurationNs>0");
        while (next(stmt.get())) {
            auto* row = stmt.get();
            auto start = sqlite3_column_int64(row, 2);
            auto name = text(row, 4);
            if (copy) name = "HIP copy kind " + name;
            operations.push_back({sqlite3_column_int(row, 0), sqlite3_column_int64(row, 1),
                                  start, start + sqlite3_column_int64(row, 3), std::move(name), copy});
        }
    }
    if (operations.empty()) throw std::runtime_error("No HIP operations in " + file.string());
    std::stable_sort(operations.begin(), operations.end(), [](const auto& a, const auto& b) {
        return a.begin < b.begin;
    });
    return operations;
}
} // namespace galaxyprof
