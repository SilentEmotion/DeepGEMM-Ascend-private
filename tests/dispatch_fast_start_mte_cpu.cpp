#include <deep_gemm/layout/mega_moe.hpp>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using deep_gemm::kNumAICores;
using deep_gemm::MX_SF_DIVISOR;
namespace layout = deep_gemm::mega_moe::layout;

static void test_layout_invariants() {
    for (const uint32_t hidden : {1024u, 5120u, 7168u}) {
        const uint64_t rb = layout::dispatch_row_bytes(hidden);
        assert(rb == hidden + (hidden / MX_SF_DIVISOR) * 2ull);
        assert(rb % 32 == 0);

        const layout::Config cfg{64, 384, 1, 512, 6, hidden, 2304};
        const layout::Workspace ws(cfg, 0, true);
        assert(ws.dispatch_packet_bytes >= 32 + layout::kDispatchChunkRows * rb);
        assert(ws.dispatch_packet_bytes % 32 == 0);
    }

    // pack_dispatch_ready monotonicity within and across epochs.
    uint64_t prev = 0;
    for (uint64_t epoch = 1; epoch <= 4; ++epoch) {
        for (uint32_t rows = 1; rows <= layout::kDispatchChunkRows; ++rows) {
            const uint64_t cur = layout::pack_dispatch_ready(epoch, rows);
            assert(cur > prev);
            prev = cur;
        }
    }
    assert(layout::pack_dispatch_ready(1, layout::kDispatchChunkRows) < layout::pack_dispatch_ready(2, 1));

    // dispatch_metadata_cores guarantees <= 32 experts per core for all valid configs.
    for (const uint32_t ranks : {8u, 16u, 32u, 64u}) {
        for (const uint32_t experts : {64u, 256u, 384u, 512u, 1024u}) {
            if (experts % ranks != 0) continue;
            const uint32_t cores = layout::dispatch_metadata_cores(ranks, experts);
            assert(cores > 0 && cores <= kNumAICores);
            uint32_t covered = 0;
            for (uint32_t c = 0; c < cores; ++c) {
                const uint32_t b = c * experts / cores;
                const uint32_t e = (c + 1) * experts / cores;
                assert(e - b <= layout::kNumDispatchCountsPerSector);
                covered += e - b;
            }
            assert(covered == experts);
        }
    }
}

// Exact CPU model of comm::build_metadata's two-pass ordered scan.
static void verify_ordered_scan(uint32_t num_ranks, uint32_t num_experts,
                                const std::vector<uint32_t>& topk_idx,
                                std::vector<std::vector<uint32_t>>& out_slots,
                                std::vector<uint32_t>& out_counts) {
    constexpr uint32_t kNumScanWarps = 15;
    constexpr uint32_t kWarpSize = 32;
    const uint32_t total_routes = static_cast<uint32_t>(topk_idx.size());
    const uint32_t cores = layout::dispatch_metadata_cores(num_ranks, num_experts);
    out_slots.assign(num_experts, {});
    out_counts.assign(num_experts, 0);

    // Reference sequential appearance-order slots.
    std::vector<std::vector<uint32_t>> ref_slots(num_experts);
    for (uint32_t i = 0; i < total_routes; ++i) {
        if (topk_idx[i] != ~uint32_t{0}) {
            assert(topk_idx[i] < num_experts);
            ref_slots[topk_idx[i]].push_back(i);
        }
    }

    const uint32_t slice_len = (total_routes + kNumScanWarps - 1) / kNumScanWarps;
    for (uint32_t core = 0; core < cores; ++core) {
        const uint32_t expert_begin = core * num_experts / cores;
        const uint32_t expert_end = (core + 1) * num_experts / cores;
        const uint32_t num_core_experts = expert_end - expert_begin;

        std::vector<uint32_t> warp_counts(kNumScanWarps * 32, 0);
        uint32_t earlier = 0;

        // Pass 1
        for (uint32_t w = 0; w < kNumScanWarps; ++w) {
            const uint32_t slice_begin = std::min(w * slice_len, total_routes);
            const uint32_t slice_end = std::min(slice_begin + slice_len, total_routes);
            for (uint32_t base = slice_begin; base < slice_end; base += kWarpSize) {
                for (uint32_t lane = 0; lane < kWarpSize; ++lane) {
                    const uint32_t idx = base + lane;
                    if (idx >= slice_end) continue;
                    const uint32_t exp = topk_idx[idx];
                    if (exp < expert_begin) ++earlier;
                    if (exp >= expert_begin && exp < expert_end)
                        ++warp_counts[w * 32 + (exp - expert_begin)];
                }
            }
        }

        // Verify packed-combine earlier count matches reference.
        uint32_t ref_earlier = 0;
        for (uint32_t e = 0; e < expert_begin; ++e)
            ref_earlier += static_cast<uint32_t>(ref_slots[e].size());
        assert(earlier == ref_earlier);

        // Block prefix sum
        for (uint32_t e = 0; e < num_core_experts; ++e) {
            uint32_t sum = 0;
            for (uint32_t w = 0; w < kNumScanWarps; ++w) {
                const uint32_t c = warp_counts[w * 32 + e];
                warp_counts[w * 32 + e] = sum;
                sum += c;
            }
            out_counts[expert_begin + e] = sum;
            out_slots[expert_begin + e].assign(sum, ~uint32_t{0});
        }

        // Pass 2
        for (uint32_t w = 0; w < kNumScanWarps; ++w) {
            const uint32_t slice_begin = std::min(w * slice_len, total_routes);
            const uint32_t slice_end = std::min(slice_begin + slice_len, total_routes);
            for (uint32_t base = slice_begin; base < slice_end; base += kWarpSize) {
                for (uint32_t lane = 0; lane < kWarpSize; ++lane) {
                    const uint32_t idx = base + lane;
                    if (idx >= slice_end) continue;
                    const uint32_t exp = topk_idx[idx];
                    if (exp >= expert_begin && exp < expert_end) {
                        const uint32_t slot = warp_counts[w * 32 + (exp - expert_begin)]++;
                        out_slots[exp][slot] = idx;
                    }
                }
            }
        }
    }

    for (uint32_t e = 0; e < num_experts; ++e) {
        assert(out_counts[e] == ref_slots[e].size());
        assert(out_slots[e] == ref_slots[e]);
    }
}

static void verify_fast_mte_and_strategy_b(uint32_t num_ranks, uint32_t num_experts, uint32_t rank_idx,
                                           uint64_t current_epoch, const std::vector<uint32_t>& topk_idx,
                                           uint32_t unretired_peer = ~uint32_t{0}) {
    std::vector<std::vector<uint32_t>> slots;
    std::vector<uint32_t> counts;
    verify_ordered_scan(num_ranks, num_experts, topk_idx, slots, counts);

    const uint32_t experts_per_rank = num_experts / num_ranks;
    const uint32_t cores = layout::dispatch_metadata_cores(num_ranks, num_experts);

    // Per remote expert: delivered token_topk_idx values, write counts, and ready per chunk.
    std::vector<std::vector<uint32_t>> delivered(num_experts);
    std::vector<std::vector<uint32_t>> write_count(num_experts);
    std::vector<std::vector<uint64_t>> ready_per_chunk(num_experts);
    for (uint32_t e = 0; e < num_experts; ++e) {
        delivered[e].assign(counts[e], ~uint32_t{0});
        write_count[e].assign(counts[e], 0);
        const uint32_t chunks = (counts[e] + layout::kDispatchChunkRows - 1) / layout::kDispatchChunkRows;
        ready_per_chunk[e].assign(std::max(1u, chunks), 0);
    }

    std::vector<uint32_t> fast_tokens_per_peer(num_ranks, 0);

    for (uint32_t core = 0; core < kNumAICores; ++core) {
        const bool owns = core < cores;
        if (!owns) continue;
        const uint32_t owned_expert_begin = core * num_experts / cores;
        const uint32_t owned_expert_end = (core + 1) * num_experts / cores;
        const uint32_t num_owned_experts = owned_expert_end - owned_expert_begin;
        const uint32_t owned_rank_begin = owned_expert_begin / experts_per_rank;
        const uint32_t owned_rank_end = (owned_expert_end + experts_per_rank - 1) / experts_per_rank;
        const uint32_t num_owned_ranks = owned_rank_end - owned_rank_begin;

        std::vector<uint32_t> total_rows(num_owned_experts, 0);
        std::vector<uint32_t> sent_rows(num_owned_experts, 0);
        for (uint32_t i = 0; i < num_owned_experts; ++i)
            total_rows[i] = counts[owned_expert_begin + i];

        // 1) Fast-start MTE pre-loop
        for (uint32_t r_step = 0; r_step < num_owned_ranks; ++r_step) {
            const uint32_t peer = owned_rank_begin + (r_step + rank_idx) % num_owned_ranks;
            if (peer == rank_idx) continue;
            const uint32_t peer_exp_begin = std::max(owned_expert_begin, peer * experts_per_rank);
            const uint32_t peer_exp_end = std::min(owned_expert_end, (peer + 1) * experts_per_rank);
            bool has_tok = false;
            for (uint32_t exp = peer_exp_begin; exp < peer_exp_end; ++exp)
                has_tok |= total_rows[exp - owned_expert_begin] != 0;
            if (!has_tok) continue;
            if (peer == unretired_peer) continue;

            uint32_t rem = layout::kDispatchFastMteTokens;
            for (uint32_t exp = peer_exp_begin; exp < peer_exp_end && rem > 0; ++exp) {
                const uint32_t local_idx = exp - owned_expert_begin;
                const uint32_t total = total_rows[local_idx];
                if (total == 0) continue;
                const uint32_t take = std::min(rem, total);
                for (uint32_t row = 0; row < take; ++row) {
                    delivered[exp][row] = slots[exp][row];
                    ++write_count[exp][row];
                }
                const uint64_t rv = layout::pack_dispatch_ready(current_epoch, take);
                assert(rv > ready_per_chunk[exp][0]);
                ready_per_chunk[exp][0] = rv;
                sent_rows[local_idx] = take;
                rem -= take;
                fast_tokens_per_peer[peer] += take;

                // Receiver immediate partial-chunk visibility check.
                for (uint32_t row = 0; row < std::min(total, layout::kDispatchChunkRows); ++row) {
                    const bool can_read = ready_per_chunk[exp][0] >= layout::pack_dispatch_ready(current_epoch, row + 1);
                    assert(can_read == (row < take));
                }
            }
        }

        // 2) Strategy B regular phase
        for (uint32_t le = 0; le < experts_per_rank; ++le) {
            uint32_t max_chunks = 0;
            for (uint32_t r = 0; r < num_owned_ranks; ++r) {
                const uint32_t peer = owned_rank_begin + r;
                if (peer == rank_idx) continue;
                const uint32_t exp = peer * experts_per_rank + le;
                if (exp < owned_expert_begin || exp >= owned_expert_end) continue;
                const uint32_t total = total_rows[exp - owned_expert_begin];
                max_chunks = std::max(max_chunks, (total + layout::kDispatchChunkRows - 1) / layout::kDispatchChunkRows);
            }
            for (uint32_t chunk = 0; chunk < max_chunks; ++chunk) {
                for (uint32_t r_step = 0; r_step < num_owned_ranks; ++r_step) {
                    const uint32_t peer = owned_rank_begin + (r_step + rank_idx) % num_owned_ranks;
                    const uint32_t exp = peer * experts_per_rank + le;
                    if (peer == rank_idx || exp < owned_expert_begin || exp >= owned_expert_end)
                        continue;
                    const uint32_t local_idx = exp - owned_expert_begin;
                    const uint32_t total = total_rows[local_idx];
                    const uint32_t sent = sent_rows[local_idx];
                    const uint32_t chunk_begin = chunk * layout::kDispatchChunkRows;
                    const uint32_t chunk_end = std::min(chunk_begin + layout::kDispatchChunkRows, total);
                    const uint32_t row_begin = std::max(chunk_begin, sent);
                    if (row_begin >= chunk_end) continue;

                    for (uint32_t row = row_begin; row < chunk_end; ++row) {
                        delivered[exp][row] = slots[exp][row];
                        ++write_count[exp][row];
                    }
                    const uint64_t rv = layout::pack_dispatch_ready(current_epoch, chunk_end - chunk_begin);
                    assert(rv > ready_per_chunk[exp][chunk]);
                    ready_per_chunk[exp][chunk] = rv;
                    sent_rows[local_idx] = chunk_end;
                }
            }
        }
    }

    // Verify fast-start per-peer budget and 100% exact delivery across all remote experts.
    for (uint32_t peer = 0; peer < num_ranks; ++peer) {
        uint32_t peer_total = 0;
        for (uint32_t le = 0; le < experts_per_rank; ++le) {
            const uint32_t exp = peer * experts_per_rank + le;
            peer_total += counts[exp];
            if (peer == rank_idx) {
                for (uint32_t c : write_count[exp]) assert(c == 0);
                continue;
            }
            assert(delivered[exp] == slots[exp]);
            for (uint32_t c : write_count[exp]) assert(c == 1);
            // Verify strict ascending token appearance order for every expert.
            for (size_t i = 1; i < delivered[exp].size(); ++i)
                assert(delivered[exp][i - 1] < delivered[exp][i]);
            // Verify every row is ready on receiver.
            for (uint32_t row = 0; row < counts[exp]; ++row) {
                const uint32_t chunk = row / layout::kDispatchChunkRows;
                const uint32_t chunk_row = row % layout::kDispatchChunkRows;
                assert(ready_per_chunk[exp][chunk] >= layout::pack_dispatch_ready(current_epoch, chunk_row + 1));
            }
        }
        if (peer == rank_idx || peer == unretired_peer) {
            assert(fast_tokens_per_peer[peer] == 0);
        } else if (cores <= num_ranks) {
            // Whole ranks owned per core -> exact min(6, peer_total) delivered in fast-start MTE.
            assert(fast_tokens_per_peer[peer] == std::min(layout::kDispatchFastMteTokens, peer_total));
        }
    }
}

int main() {
    test_layout_invariants();

    // 1. EP64/E384 BS=128 balanced (2 tokens/expert -> local_expert 0+1+2 = 6 tokens per peer).
    {
        std::vector<uint32_t> topk(128 * 6);
        for (uint32_t i = 0; i < topk.size(); ++i) topk[i] = i % 384;
        verify_fast_mte_and_strategy_b(64, 384, 7, 1, topk);
        verify_fast_mte_and_strategy_b(64, 384, 0, 2, topk, /*unretired_peer=*/13);
    }

    // 2. EP64/E384 BS=256 balanced (4 tokens/expert -> local_expert 0(4) + 1(2) via MTE, rest via URMA).
    {
        std::vector<uint32_t> topk(256 * 6);
        for (uint32_t i = 0; i < topk.size(); ++i) topk[i] = i % 384;
        verify_fast_mte_and_strategy_b(64, 384, 19, 3, topk);
    }

    // 3. EP64/E384 BS=1024 balanced (16 tokens/expert -> local_expert 0(6) via MTE, 10 remainder via URMA).
    {
        std::vector<uint32_t> topk(1024 * 6);
        for (uint32_t i = 0; i < topk.size(); ++i) topk[i] = (i * 17) % 384;
        verify_fast_mte_and_strategy_b(64, 384, 63, 4, topk);
    }

    // 4. Edge cases: BS=0, BS=1, total<6 per peer, empty local_expert 0, heavy skew (>32 rows), masked routes.
    {
        verify_fast_mte_and_strategy_b(64, 384, 0, 1, {});
        verify_fast_mte_and_strategy_b(64, 384, 0, 2, {0, 6, 12, ~uint32_t{0}, 7, 19});

        std::vector<uint32_t> skewed;
        // Peer 1: empty expert 0, 4 rows in expert 1, 5 rows in expert 2.
        for (int i = 0; i < 4; ++i) skewed.push_back(1 * 6 + 1);
        for (int i = 0; i < 5; ++i) skewed.push_back(1 * 6 + 2);
        // Peer 2: total 3 rows (< 6).
        skewed.push_back(2 * 6 + 0);
        skewed.push_back(2 * 6 + 4);
        skewed.push_back(2 * 6 + 5);
        // Peer 3: 37 rows in expert 0 (spans 3 chunks: MTE 0..5, URMA 6..15, 16..31, 32..36).
        for (int i = 0; i < 37; ++i) skewed.push_back(3 * 6 + 0);
        // Masked routes interspersed.
        skewed.push_back(~uint32_t{0});
        skewed.push_back(~uint32_t{0});
        verify_fast_mte_and_strategy_b(64, 384, 0, 5, skewed);
    }

    // 5. Random stress across EP8/16/32/64 + split-rank edge case (EP8/E512).
    std::mt19937 rng(42);
    for (const auto& [ranks, experts] : std::vector<std::pair<uint32_t, uint32_t>>{
             {8, 256}, {8, 512}, {16, 256}, {32, 256}, {64, 384}}) {
        std::vector<uint32_t> topk(137 * 6);
        for (uint32_t& v : topk) {
            const uint32_t r = rng() % (experts + 16);
            v = r < experts ? r : ~uint32_t{0};
        }
        verify_fast_mte_and_strategy_b(ranks, experts, ranks / 2, 7, topk, (ranks / 2 + 1) % ranks);
    }

    std::cout << "dispatch_fast_start_mte_cpu: all checks passed\n";
    return 0;
}
