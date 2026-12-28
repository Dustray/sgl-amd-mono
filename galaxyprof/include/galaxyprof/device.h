// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace galaxyprof {
template<int Stages>
__device__ inline int64_t* row(int64_t* data) {
    const size_t index = blockIdx.x + size_t(gridDim.x) * (blockIdx.y + size_t(gridDim.y) * blockIdx.z);
    return data + index * (1 + 2 * Stages);
}

__device__ inline bool writer() {
    return threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
}

template<bool Profile, int Stages>
__device__ inline void begin(int64_t* data) {
    if constexpr (Profile) {
        if (writer()) {
            auto* marks = row<Stages>(data);
#ifdef __HIP_DEVICE_COMPILE__
            marks[0] = __builtin_amdgcn_s_getreg(63492); // gfx936 HW_REG_HW_ID
#endif
            marks[1] = wall_clock64();
        }
    }
    return;
}

template<bool Profile, int Stages>
__device__ inline void mark_end(int64_t* data, int stage) {
    if constexpr (Profile) {
        if (writer()) row<Stages>(data)[2 + 2 * stage] = wall_clock64();
    }
    return;
}

template<bool Profile, int Stages>
__device__ inline void mark_start(int64_t* data, int stage) {
    if constexpr (Profile) {
        if (writer()) row<Stages>(data)[1 + 2 * stage] = wall_clock64();
    }
    return;
}

template<bool Profile, int Stages>
__device__ inline void mark_release(int64_t* data, int stage, bool waited) {
    if constexpr (Profile) {
        if (writer()) {
            auto* marks = row<Stages>(data);
            marks[3 + 2 * stage] = waited ? wall_clock64() : marks[2 + 2 * stage];
        }
    }
    return;
}

template<bool Profile, int Stages>
__device__ inline void mark_boundary(int64_t* data, int stage) {
    if constexpr (Profile) {
        if (writer()) {
            auto* marks = row<Stages>(data);
            marks[2 + 2 * stage] = marks[3 + 2 * stage] = wall_clock64();
        }
    }
    return;
}

// A skipped range has zero duration. Carry its entry time to the next stage.
template<bool Profile, int Stages>
__device__ inline void skip_stages(int64_t* data, int first, int last) {
    if constexpr (Profile) {
        if (writer()) {
            auto* marks = row<Stages>(data);
            const auto start = marks[1 + 2 * first];
            for (int i = 2 + 2 * first; i <= 3 + 2 * last; ++i) marks[i] = start;
        }
    }
    return;
}

template<bool Profile, int Stages>
__device__ inline void set_flags(int64_t* data, uint32_t flags) {
    if constexpr (Profile) {
        if (writer()) row<Stages>(data)[0] |= int64_t(uint64_t(flags) << 32);
    }
    return;
}

template<bool Profile, int Stages>
__device__ inline void end(int64_t* data) {
    if constexpr (Profile) {
        __syncthreads();
        mark_end<Profile, Stages>(data, Stages - 1);
    }
    return;
}
} // namespace galaxyprof
