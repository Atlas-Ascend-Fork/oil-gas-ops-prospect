// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once
#include <algorithm>
#include <limits>
#include "../op_kernel/trace_agc_rms_tiling.h"
namespace TraceAgcRmsHost {

constexpr int64_t kTypeSize = 4;         // float32
constexpr int64_t kTileAlign = 8;        // elements per 32B vector block
constexpr int64_t kMaxTileLen = 8192;    // keeps DataCopyPad byte count within uint16_t
constexpr int64_t kHaloTileLen = 1024;   // output samples per halo tile
constexpr int64_t kStreamMaxTile = 2048; // oversized-window output/chunk tile cap
constexpr int64_t kAlignmentPad = 8;     // one spare block for alignment of clipped inputs
constexpr int64_t kMaxWindow = 65535;
constexpr float kMinEpsilon = 1.0e-6f;
constexpr float kMaxEpsilon = 1.0e4f;

inline bool MakePlan(int64_t batch, int64_t length, int64_t window, float epsilon, int64_t cores, uint64_t ub,
                     TraceAgcRmsTilingData& t)
{
    if (batch < 1 || length < 1 || cores < 1 || batch > INT64_MAX / length)
        return false;
    if (window < 1 || window > kMaxWindow || !(window & 1) || !(epsilon >= kMinEpsilon && epsilon <= kMaxEpsilon))
        return false;
    t.batch = batch;
    t.length = length;
    t.window = window;
    t.radius = (window - 1) / 2;
    t.epsilon = epsilon;
    const auto capacity = static_cast<int64_t>(ub / kTypeSize);
    const auto halo = kHaloTileLen + 2 * t.radius;
    const auto aligned = (halo + kAlignmentPad + kTileAlign - 1) / kTileAlign * kTileAlign;
    constexpr int64_t kMaxPadFloat = 16383;
    // Five planes span the padded inputs, four span only the outputs.
    // Use wider output tiles for short windows and chunk oversized windows.
    constexpr int64_t shortWindowLimit = 15;
    if (window > shortWindowLimit && 5 * aligned + 4 * kHaloTileLen <= capacity && halo <= kMaxPadFloat) {
        t.useStreaming = 0;
        t.tileLen = kHaloTileLen;
        t.extCap = aligned;
    } else {
        t.useStreaming = 1;
        const auto usable = capacity - 5 * kAlignmentPad;
        if (usable < 14 * kTileAlign)
            return false;
        t.tileLen = std::min(kStreamMaxTile, usable / 14 / kTileAlign * kTileAlign);
        if (!t.tileLen)
            return false;
        t.windowChunk = t.tileLen;
    }
    t.tasksPerRow = 1 + (length - 1) / t.tileLen;
    if (batch > INT64_MAX / t.tasksPerRow)
        return false;
    t.blockDim = std::min(cores, t.tasksPerRow * batch);
    return t.blockDim > 0;
}
} // namespace TraceAgcRmsHost
