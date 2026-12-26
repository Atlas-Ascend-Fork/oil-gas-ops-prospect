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
// Compile-time bounds, ownership and pipeline checks used by vector kernels.
// Keep host tiling arithmetic usable with the C++11 compiler in opbuild.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace og {
namespace ascend_c {
namespace resource_ledger {

constexpr std::size_t kMaxSize = static_cast<std::size_t>(-1);

constexpr std::size_t kNoRegion = static_cast<std::size_t>(-1);

constexpr bool AddWouldOverflow(std::size_t lhs, std::size_t rhs) { return rhs > kMaxSize - lhs; }

constexpr bool MultiplyWouldOverflow(std::size_t lhs, std::size_t rhs) { return lhs != 0U && rhs > kMaxSize / lhs; }

constexpr std::size_t CheckedAdd(std::size_t lhs, std::size_t rhs)
{
    return AddWouldOverflow(lhs, rhs) ? kMaxSize : lhs + rhs;
}

constexpr std::size_t CheckedMultiply(std::size_t lhs, std::size_t rhs)
{
    return MultiplyWouldOverflow(lhs, rhs) ? kMaxSize : lhs * rhs;
}

constexpr std::size_t CheckedAlignUp(std::size_t value, std::size_t alignment)
{
    return alignment == 0U || AddWouldOverflow(value, alignment - 1U) ?
               kMaxSize :
               ((value + alignment - 1U) / alignment) * alignment;
}

constexpr bool RangeFits(std::size_t offset, std::size_t bytes, std::size_t capacity)
{
    return offset <= capacity && !AddWouldOverflow(offset, bytes) && bytes <= capacity - offset;
}

struct WorkspaceEnvelopeContract {
    std::size_t system_bytes;
    std::size_t user_bytes;
    std::size_t host_total_bytes;
};

constexpr bool ValidateWorkspaceEnvelope(const WorkspaceEnvelopeContract& contract)
{
    return contract.user_bytes != 0U && CheckedAdd(contract.system_bytes, contract.user_bytes) != kMaxSize &&
           contract.host_total_bytes == CheckedAdd(contract.system_bytes, contract.user_bytes);
}

constexpr std::size_t SelectByteBalancedBlockCount(std::size_t rows, std::size_t total_bytes, std::size_t tile_bytes,
                                                   std::size_t core_count)
{
    return rows == 0U || total_bytes == 0U || tile_bytes == 0U || core_count == 0U ?
               0U :
               (CheckedAdd(total_bytes / tile_bytes, total_bytes % tile_bytes == 0U ? 0U : 1U) <
                        (rows < core_count ? rows : core_count) ?
                    CheckedAdd(total_bytes / tile_bytes, total_bytes % tile_bytes == 0U ? 0U : 1U) :
                    (rows < core_count ? rows : core_count));
}

constexpr bool ValidateByteBalancedBlockCount(std::size_t rows, std::size_t total_bytes, std::size_t tile_bytes,
                                              std::size_t core_count, std::size_t selected)
{
    return selected != 0U && selected == SelectByteBalancedBlockCount(rows, total_bytes, tile_bytes, core_count);
}

constexpr bool ValidateDescriptorPrefetch(std::size_t descriptor_bytes, std::size_t read_offset, std::size_t read_bytes)
{
    return read_bytes != 0U && RangeFits(read_offset, read_bytes, descriptor_bytes);
}

enum class NumericStorage : std::uint8_t {
    Float16,
    BFloat16,
    Float32,
};

struct NumericBridge {
    NumericStorage source;
    NumericStorage compute;
    NumericStorage destination;
    bool finite_source_domain;
    bool fp32_accumulation;
    bool destination_round_to_nearest_even;
};

constexpr bool ValidateFp32NormalizationBridge(const NumericBridge& bridge)
{
    return (bridge.source == NumericStorage::Float16 || bridge.source == NumericStorage::BFloat16 ||
            bridge.source == NumericStorage::Float32) &&
           bridge.destination == bridge.source && bridge.compute == NumericStorage::Float32 &&
           bridge.finite_source_domain && bridge.fp32_accumulation &&
           (bridge.destination == NumericStorage::Float32 || bridge.destination_round_to_nearest_even);
}

#if __cplusplus >= 201703L

struct AlignedTailCopyContract {
    std::size_t valid_elements;
    std::size_t physical_elements;
    std::size_t alignment_elements;
    bool zero_padding_value;
};

constexpr bool ValidateAlignedTailCopyContract(const AlignedTailCopyContract& contract)
{
    if (contract.valid_elements == 0U || contract.physical_elements < contract.valid_elements ||
        contract.alignment_elements == 0U || contract.physical_elements % contract.alignment_elements != 0U) {
        return false;
    }
    const std::size_t padding_elements = contract.physical_elements - contract.valid_elements;
    return padding_elements < contract.alignment_elements &&
           padding_elements <= static_cast<std::size_t>(std::numeric_limits<std::uint8_t>::max()) &&
           contract.zero_padding_value;
}

struct Region {
    std::uint64_t storage;
    std::size_t offset;
    std::size_t bytes;
    std::size_t alignment;
    std::uint32_t first;
    std::uint32_t last;
    std::size_t capacity = kMaxSize;
    std::uint32_t alias_group = 0;
};

constexpr bool RegionIsValid(const Region& region)
{
    return region.bytes != 0 && region.alignment != 0 && region.offset % region.alignment == 0 &&
           region.first < region.last && RangeFits(region.offset, region.bytes, region.capacity);
}

constexpr bool IntervalsOverlap(std::size_t a_begin, std::size_t a_bytes, std::size_t b_begin, std::size_t b_bytes)
{
    if (a_bytes == 0 || b_bytes == 0)
        return false;
    return a_begin < b_begin ? b_begin - a_begin < a_bytes : a_begin - b_begin < b_bytes;
}

constexpr bool ExactAlias(const Region& a, const Region& b)
{
    return a.alias_group != 0 && a.alias_group == b.alias_group && a.storage == b.storage && a.offset == b.offset &&
           a.bytes == b.bytes && a.capacity == b.capacity;
}

constexpr bool RegionsConflict(const Region& a, const Region& b)
{
    if (a.storage != b.storage || ExactAlias(a, b))
        return false;
    return a.first < b.last && b.first < a.last && IntervalsOverlap(a.offset, a.bytes, b.offset, b.bytes);
}

template <std::size_t N>
constexpr bool Validate(const Region (&regions)[N])
{
    for (std::size_t i = 0; i < N; ++i) {
        if (!RegionIsValid(regions[i]))
            return false;
        for (std::size_t j = i + 1; j < N; ++j) {
            if (regions[i].storage == regions[j].storage && regions[i].capacity != regions[j].capacity)
                return false;
            const bool same_alias = regions[i].alias_group != 0 && regions[i].alias_group == regions[j].alias_group;
            if (same_alias && !ExactAlias(regions[i], regions[j]))
                return false;
            if (RegionsConflict(regions[i], regions[j]))
                return false;
        }
    }
    return true;
}

struct Access {
    std::uint64_t storage;
    std::size_t offset;
    std::size_t logical_bytes;
    std::size_t effective_bytes;
    std::size_t capacity;
    std::size_t alignment;
    std::size_t region = kNoRegion;
};

constexpr bool ValidateAccess(const Access& access)
{
    return access.effective_bytes != 0 && access.alignment != 0 && access.offset % access.alignment == 0 &&
           access.effective_bytes >= access.logical_bytes &&
           RangeFits(access.offset, access.effective_bytes, access.capacity);
}

constexpr bool ValidateAccess(const Region& region, const Access& access)
{
    if (!RegionIsValid(region) || !ValidateAccess(access) || access.storage != region.storage ||
        access.capacity != region.capacity || access.offset < region.offset)
        return false;
    const std::size_t relative = access.offset - region.offset;
    return RangeFits(relative, access.effective_bytes, region.bytes);
}

template <std::size_t RegionCount, std::size_t AccessCount>
constexpr bool ValidateAccesses(const Region (&regions)[RegionCount], const Access (&accesses)[AccessCount])
{
    if (!Validate(regions))
        return false;
    for (std::size_t i = 0; i < AccessCount; ++i) {
        if (accesses[i].region >= RegionCount || !ValidateAccess(regions[accesses[i].region], accesses[i]))
            return false;
    }
    return true;
}

struct HardEventOwnerLifetime {
    std::uint32_t event_id;
    std::size_t lifetime_begin;
    std::size_t lifetime_end;
};

template <std::size_t OwnerCount>
constexpr bool ValidateHardEventDomainOwners(const HardEventOwnerLifetime (&owners)[OwnerCount],
                                             std::uint32_t event_id_begin, std::uint32_t event_id_end)
{
    if (event_id_begin >= event_id_end) {
        return false;
    }
    for (std::size_t i = 0U; i < OwnerCount; ++i) {
        if (owners[i].event_id < event_id_begin || owners[i].event_id >= event_id_end ||
            owners[i].lifetime_begin >= owners[i].lifetime_end) {
            return false;
        }
        for (std::size_t j = i + 1U; j < OwnerCount; ++j) {
            const bool lifetimes_overlap = owners[i].lifetime_begin < owners[j].lifetime_end &&
                                           owners[j].lifetime_begin < owners[i].lifetime_end;
            if (lifetimes_overlap && owners[i].event_id == owners[j].event_id) {
                return false;
            }
        }
    }
    return true;
}

enum class GmWritePath : std::uint8_t {
    ScalarStore,
    Mte3,
};

struct GmPublicationContract {
    GmWritePath path;
    bool producer_complete;
    bool output_cache_cleaned;
    bool kernel_exit_after_publication;
};

constexpr bool ValidateGmPublicationContract(const GmPublicationContract& contract)
{
    return contract.producer_complete && contract.kernel_exit_after_publication &&
           (contract.path == GmWritePath::Mte3 || contract.output_cache_cleaned);
}

struct VectorGmPublicationContract {
    std::size_t total_elements;
    std::size_t destination_element_offset;
    std::size_t prefix_scalar_elements;
    std::size_t vector_elements;
    std::size_t suffix_scalar_elements;
    std::size_t alignment_elements;
};

constexpr bool ValidateVectorGmPublicationContract(const VectorGmPublicationContract& contract)
{
    const std::size_t prefix = contract.prefix_scalar_elements;
    const std::size_t vector_elements = contract.vector_elements;
    const std::size_t suffix = contract.suffix_scalar_elements;
    const std::size_t alignment = contract.alignment_elements;
    if (contract.total_elements == 0U || alignment == 0U || prefix >= alignment || suffix >= alignment ||
        prefix + vector_elements + suffix != contract.total_elements) {
        return false;
    }
    return vector_elements == 0U || (vector_elements >= alignment && vector_elements % alignment == 0U &&
                                     (contract.destination_element_offset + prefix) % alignment == 0U);
}

struct GmCacheLineExclusiveContract {
    std::size_t cache_line_bytes;
    std::size_t element_bytes;
    std::size_t block_start_elements;
    std::size_t vector_span_elements;
    std::size_t scalar_span_elements;
    std::size_t vector_min_bytes;
    bool block_start_line_aligned;
    bool vector_start_line_aligned;
    bool scalar_segment_owns_block_tail;
};

constexpr bool ValidateGmCacheLineExclusiveContract(const GmCacheLineExclusiveContract& contract)
{
    if (contract.cache_line_bytes == 0U || contract.element_bytes == 0U ||
        contract.cache_line_bytes % contract.element_bytes != 0U) {
        return false;
    }
    const std::size_t line_elements = contract.cache_line_bytes / contract.element_bytes;
    return contract.block_start_elements != 0U && contract.block_start_elements % line_elements == 0U &&
           contract.vector_span_elements != 0U && contract.vector_span_elements % line_elements == 0U &&
           contract.vector_span_elements * contract.element_bytes >= contract.vector_min_bytes &&
           contract.scalar_span_elements != 0U && contract.scalar_span_elements <= line_elements &&
           contract.block_start_line_aligned && contract.vector_start_line_aligned &&
           contract.scalar_segment_owns_block_tail;
}

enum class UbAccessRole : std::uint8_t {
    VectorReader,
    Mte2Writer,
    Mte3Reader,
    ScalarReader,
    ScalarWriter,
    VectorWriter,
};

enum class UbReuseEvent : std::uint8_t {
    V_MTE2,
    MTE2_V,
    V_MTE3,
    MTE3_V,
    MTE2_MTE3,
    MTE3_MTE2,
    S_MTE3,
    MTE3_S,
    S_MTE2,
    S_V,
    V_S,
    // Same-pipe PIPE_V completion, not a cross-pipe HardEvent.
    V_V,
};

struct UbOverwriteContract {
    UbAccessRole prior;
    UbAccessRole next;
    UbReuseEvent publish;
    UbReuseEvent wait;
    bool same_physical_owner;
};

constexpr bool ValidateVectorReadBeforeScalarOverwrite(const UbOverwriteContract& contract)
{
    return contract.same_physical_owner && contract.prior == UbAccessRole::VectorReader &&
           contract.next == UbAccessRole::ScalarWriter && contract.publish == UbReuseEvent::V_S &&
           contract.wait == UbReuseEvent::V_S;
}

constexpr bool ValidateVectorReadBeforeVectorOverwrite(const UbOverwriteContract& contract)
{
    return contract.same_physical_owner && contract.prior == UbAccessRole::VectorReader &&
           contract.next == UbAccessRole::VectorWriter && contract.publish == UbReuseEvent::V_V &&
           contract.wait == UbReuseEvent::V_V;
}

constexpr bool ValidateUbOverwriteContract(const UbOverwriteContract& contract)
{
    return contract.same_physical_owner &&
           ((contract.prior == UbAccessRole::VectorReader && contract.next == UbAccessRole::Mte2Writer &&
             contract.publish == UbReuseEvent::V_MTE2 && contract.wait == UbReuseEvent::V_MTE2) ||
            (contract.prior == UbAccessRole::Mte3Reader && contract.next == UbAccessRole::VectorWriter &&
             contract.publish == UbReuseEvent::MTE3_V && contract.wait == UbReuseEvent::MTE3_V) ||
            (contract.prior == UbAccessRole::ScalarReader && contract.next == UbAccessRole::Mte2Writer &&
             contract.publish == UbReuseEvent::S_MTE2 && contract.wait == UbReuseEvent::S_MTE2) ||
            (contract.prior == UbAccessRole::ScalarReader && contract.next == UbAccessRole::VectorWriter &&
             contract.publish == UbReuseEvent::S_V && contract.wait == UbReuseEvent::S_V) ||
            (contract.prior == UbAccessRole::ScalarWriter && contract.next == UbAccessRole::VectorReader &&
             contract.publish == UbReuseEvent::S_V && contract.wait == UbReuseEvent::S_V) ||
            ValidateVectorReadBeforeScalarOverwrite(contract) || ValidateVectorReadBeforeVectorOverwrite(contract) ||
            (contract.prior == UbAccessRole::VectorWriter && contract.next == UbAccessRole::ScalarReader &&
             contract.publish == UbReuseEvent::V_S && contract.wait == UbReuseEvent::V_S));
}

struct UbPipeCycleContract {
    UbAccessRole writer;
    UbAccessRole reader;
    UbAccessRole next_writer;
    UbReuseEvent publish;
    UbReuseEvent release;
    bool same_physical_owner;
};

constexpr bool ValidateUbPipeCycleContract(const UbPipeCycleContract& contract)
{
    return contract.same_physical_owner &&
           ((contract.writer == UbAccessRole::Mte2Writer && contract.reader == UbAccessRole::VectorReader &&
             contract.next_writer == UbAccessRole::Mte2Writer && contract.publish == UbReuseEvent::MTE2_V &&
             contract.release == UbReuseEvent::V_MTE2) ||
            (contract.writer == UbAccessRole::VectorWriter && contract.reader == UbAccessRole::Mte3Reader &&
             contract.next_writer == UbAccessRole::VectorWriter && contract.publish == UbReuseEvent::V_MTE3 &&
             contract.release == UbReuseEvent::MTE3_V) ||
            (contract.writer == UbAccessRole::VectorWriter && contract.reader == UbAccessRole::Mte3Reader &&
             contract.next_writer == UbAccessRole::Mte2Writer && contract.publish == UbReuseEvent::V_MTE3 &&
             contract.release == UbReuseEvent::MTE3_MTE2) ||
            (contract.writer == UbAccessRole::Mte2Writer && contract.reader == UbAccessRole::Mte3Reader &&
             contract.next_writer == UbAccessRole::Mte2Writer && contract.publish == UbReuseEvent::MTE2_MTE3 &&
             contract.release == UbReuseEvent::MTE3_MTE2) ||
            (contract.writer == UbAccessRole::ScalarWriter && contract.reader == UbAccessRole::VectorReader &&
             contract.next_writer == UbAccessRole::ScalarWriter && contract.publish == UbReuseEvent::S_V &&
             contract.release == UbReuseEvent::V_S) ||
            (contract.writer == UbAccessRole::VectorWriter && contract.reader == UbAccessRole::ScalarReader &&
             contract.next_writer == UbAccessRole::VectorWriter && contract.publish == UbReuseEvent::V_S &&
             contract.release == UbReuseEvent::S_V) ||
            (contract.writer == UbAccessRole::ScalarWriter && contract.reader == UbAccessRole::Mte3Reader &&
             contract.next_writer == UbAccessRole::ScalarWriter && contract.publish == UbReuseEvent::S_MTE3 &&
             contract.release == UbReuseEvent::MTE3_S));
}

constexpr UbPipeCycleContract kMte2WriteVectorReadThenMte2Reuse = {UbAccessRole::Mte2Writer, UbAccessRole::VectorReader,
                                                                   UbAccessRole::Mte2Writer, UbReuseEvent::MTE2_V,
                                                                   UbReuseEvent::V_MTE2,     true};

constexpr UbPipeCycleContract kVectorWriteMte3ReadThenVectorReuse = {
    UbAccessRole::VectorWriter, UbAccessRole::Mte3Reader, UbAccessRole::VectorWriter,
    UbReuseEvent::V_MTE3,       UbReuseEvent::MTE3_V,     true};

constexpr UbPipeCycleContract kVectorWriteMte3ReadThenMte2Reuse = {UbAccessRole::VectorWriter, UbAccessRole::Mte3Reader,
                                                                   UbAccessRole::Mte2Writer,   UbReuseEvent::V_MTE3,
                                                                   UbReuseEvent::MTE3_MTE2,    true};

constexpr UbPipeCycleContract kMte2WriteMte3ReadThenMte2Reuse = {UbAccessRole::Mte2Writer, UbAccessRole::Mte3Reader,
                                                                 UbAccessRole::Mte2Writer, UbReuseEvent::MTE2_MTE3,
                                                                 UbReuseEvent::MTE3_MTE2,  true};

constexpr UbPipeCycleContract kVectorWriteScalarReadThenVectorReuse = {
    UbAccessRole::VectorWriter, UbAccessRole::ScalarReader, UbAccessRole::VectorWriter,
    UbReuseEvent::V_S,          UbReuseEvent::S_V,          true};

constexpr UbPipeCycleContract kScalarWriteMte3ReadThenScalarReuse = {
    UbAccessRole::ScalarWriter, UbAccessRole::Mte3Reader, UbAccessRole::ScalarWriter,
    UbReuseEvent::S_MTE3,       UbReuseEvent::MTE3_S,     true};

enum class UbCopyRole : std::uint8_t {
    VectorWriter,
    Mte3Reader,
};

enum class UbCopyEvent : std::uint8_t {
    V_MTE3,
    MTE3_V,
};

struct UbPublishContract {
    UbCopyRole producer;
    UbCopyRole consumer;
    UbCopyEvent publish;
    UbCopyEvent wait;
    bool same_physical_owner;
};

constexpr bool ValidateUbPublishContract(const UbPublishContract& contract)
{
    return contract.same_physical_owner && contract.producer == UbCopyRole::VectorWriter &&
           contract.consumer == UbCopyRole::Mte3Reader && contract.publish == UbCopyEvent::V_MTE3 &&
           contract.wait == UbCopyEvent::V_MTE3;
}

constexpr UbPublishContract kVectorWriteBeforeMte3Read = {UbCopyRole::VectorWriter, UbCopyRole::Mte3Reader,
                                                          UbCopyEvent::V_MTE3, UbCopyEvent::V_MTE3, true};

#endif
} // namespace resource_ledger
} // namespace ascend_c
} // namespace og
