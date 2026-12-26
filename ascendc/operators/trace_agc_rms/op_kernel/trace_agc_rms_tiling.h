// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

#ifndef _TRACE_AGC_RMS_TILING_DATA_H_
#define _TRACE_AGC_RMS_TILING_DATA_H_

#include <cstdint>

// Host-produced, immutable per-invocation metadata consumed by the AI Core kernel.
// All dimensions are elements, not bytes.
struct TraceAgcRmsTilingData {
    int64_t batch = 0;        // B (rows)
    int64_t length = 0;       // T (samples per row)
    int64_t window = 0;       // W (odd, >= 1, may exceed T)
    int64_t radius = 0;       // (W - 1) / 2
    float epsilon = 1.0e-6f;  // epsilon applied after sqrt
    int64_t blockDim = 0;     // active logical blocks
    int64_t tileLen = 0;      // C, output elements per task (multiple of 8)
    int64_t extCap = 0;       // aligned halo capacity including one spare block
    int64_t windowChunk = 0;  // window chunk length for the streaming family
    int64_t tasksPerRow = 0;  // ceil(T / tileLen)
    int64_t useStreaming = 0; // 1 => use wide tiles with chunked accumulation
};

#endif // _TRACE_AGC_RMS_TILING_DATA_H_
