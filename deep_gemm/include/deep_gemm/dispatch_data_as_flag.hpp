#pragma once

#include <deep_gemm/ascend/copy.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe {

// Copy one contiguous part of the raw [X, SF] stream into/out of the 480B
// payload lanes. The first and last fragments may be shorter than one lane.
template <uint32_t kOffset, uint32_t kBytes, bool kEncode, uint32_t kBatch = 1>
__aicore__ inline void copy_dispatch_payload(ub_ptr<uint8_t> local, __gm__ uint8_t* global,
                                                   uint32_t local_batch_stride = 0, uint64_t global_batch_stride = 0) {
    constexpr uint32_t kPayload = layout::kDispatchPayloadBytes;
    constexpr uint32_t kHeadRoom = kOffset % kPayload ? kPayload - kOffset % kPayload : 0;
    constexpr uint32_t kHead = kBytes < kHeadRoom ? kBytes : kHeadRoom;
    constexpr uint32_t kFull = (kBytes - kHead) / kPayload;
    constexpr uint32_t kTail = (kBytes - kHead) % kPayload;
    const auto copy = [&](uint32_t offset, uint32_t rows, uint32_t bytes) __aicore__ {
        const uint32_t encoded = layout::dispatch_payload_offset(kOffset + offset);
        const uint8_t padding = (32 - bytes % 32) % 32;
        if constexpr (kEncode) {
            copy_gm_to_ub(ub_ptr<uint8_t>(1, bytes, local.addr + encoded), global + offset,
                          rows, bytes, bytes, layout::kDispatchUnitBytes,
                          asc_load_l2_cache_mode::NOTALLOC_KEEP, padding, true);
        } else {
            copy_gm_to_ub<kBatch>(ub_ptr<uint8_t>(1, bytes, local.addr + offset), global + encoded,
                          rows, bytes, layout::kDispatchUnitBytes, aligned(bytes, uint32_t{32}),
                          asc_load_l2_cache_mode::NOTALLOC_DROP, padding, true, local_batch_stride, global_batch_stride);
        }
    };
    if constexpr (kHead != 0)
        copy(0, 1, kHead);
    if constexpr (kFull != 0)
        copy(kHead, kFull, kPayload);
    if constexpr (kTail != 0)
        copy(kHead + kFull * kPayload, 1, kTail);
}

template <uint32_t kHidden>
__aicore__ inline void load_dispatch_token(ub_ptr<uint8_t> encoded,
                                           __gm__ float8_e4m3_t* x, __gm__ int16_t* sf) {
    copy_dispatch_payload<0, kHidden, true>(encoded, reinterpret_cast<__gm__ uint8_t*>(x));
    copy_dispatch_payload<kHidden, kHidden / MX_SF_DIVISOR * sizeof(int16_t), true>(
        encoded, reinterpret_cast<__gm__ uint8_t*>(sf));
}

// Caller has waited for all payload loads before scalar writes to the same UB.
template <uint32_t kHidden>
__aicore__ inline void fill_dispatch_flags(ub_ptr<uint8_t> encoded, uint64_t epoch) {
    constexpr uint32_t kUnits = layout::dispatch_token_units(kHidden);
    constexpr uint32_t kRawBytes = kHidden + kHidden / MX_SF_DIVISOR * sizeof(int16_t);
    if constexpr (kRawBytes % layout::kDispatchPayloadBytes != 0) {
        constexpr uint32_t kEnd = (kUnits - 1) * layout::kDispatchUnitBytes + layout::kDispatchPayloadBytes;
        for (uint32_t offset = layout::dispatch_payload_offset(kRawBytes); offset < kEnd; offset += sizeof(uint32_t))
            *reinterpret_cast<__ubuf__ uint32_t*>(encoded.ptr() + offset) = 0;
    }
    for (uint32_t unit = 0; unit < kUnits; ++unit) {
        const auto flag = reinterpret_cast<__ubuf__ uint64_t*>(encoded.ptr() + unit * layout::kDispatchUnitBytes + layout::kDispatchPayloadBytes);
        for (uint32_t word = 0; word < layout::kDispatchFlagBytes / sizeof(uint64_t); ++word)
            flag[word] = epoch;
    }
    asc_sync_data_barrier(DSB_UB);
}

template <uint32_t kHidden>
__aicore__ inline void decode_dispatch_token(ub_ptr<float8_e4m3_t> x, ub_ptr<int16_t> sf, __gm__ uint8_t* encoded) {
    copy_dispatch_payload<0, kHidden, false>(ub_ptr<uint8_t>(1, kHidden, x.addr), encoded);
    copy_dispatch_payload<kHidden, kHidden / MX_SF_DIVISOR * sizeof(int16_t), false>(
        ub_ptr<uint8_t>(1, sf.size_per_stage(), sf.addr), encoded);
}

// Two contiguous inbox tokens into adjacent existing pull slots.
template <uint32_t kHidden>
__aicore__ inline void decode_dispatch_token_pair(ub_ptr<float8_e4m3_t> x, ub_ptr<int16_t> sf,
                                                __gm__ uint8_t* encoded, uint64_t token_stride) {
    copy_dispatch_payload<0, kHidden, false, 2>(ub_ptr<uint8_t>(1, kHidden, x.addr), encoded,
                                               x.size_per_stage(), token_stride);
    copy_dispatch_payload<kHidden, kHidden / MX_SF_DIVISOR * sizeof(int16_t), false, 2>(
        ub_ptr<uint8_t>(1, sf.size_per_stage(), sf.addr), encoded, sf.size_per_stage(), token_stride);
}

} // namespace deep_gemm::mega_moe
