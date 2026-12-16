#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/comm/combine_qp_layout.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <numeric>
#include <vector>

namespace l = deep_gemm::mega_moe::layout;
namespace u = deep_gemm::urma;

static void check(uint32_t ranks, uint32_t tokens, uint32_t seed) {
    constexpr uint32_t experts = 384, topk = 6;
    const uint32_t local = experts / ranks;
    std::vector<std::vector<uint32_t>> counts(ranks, std::vector<uint32_t>(experts));
    for (uint32_t source = 0; source < ranks; ++source)
        for (uint32_t token = 0; token < tokens; ++token)
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t expert = seed == 0 ? (token * topk + k) % experts :
                    seed == 1 ? k : (token * 17 + k * 53 + source * 7) % experts;
                ++counts[source][expert];
            }
    const l::Workspace workspace{{ranks, experts, 1, tokens, topk, 5120, 2304}, 0, true};
    for (uint32_t destination = 0; destination < ranks; ++destination) {
        if (ranks == 64) {
            std::vector<uint32_t> partial(16 * local);
            for (uint32_t warp = 0; warp < 16; ++warp) {
                std::vector<uint32_t> lanes(32);
                for (uint32_t lane = 0; lane < 32; ++lane)
                    if (lane % 8 < local)
                        lanes[lane] = counts[(warp * 32 + lane) / 8][destination * local + lane % 8];
                std::vector<uint32_t> packet_ends(32);
                for (uint32_t lane = 0; lane < 32; ++lane)
                    packet_ends[lane] = l::dispatch_chunk_count(lanes[lane]);
                for (uint32_t distance : {1u, 2u, 4u}) {
                    const auto before = packet_ends;
                    for (uint32_t lane = 0; lane < 32; ++lane)
                        if (lane % 8 >= distance)
                            packet_ends[lane] += before[lane - distance];
                }
                for (uint32_t lane = 0; lane < 32; ++lane) {
                    const uint32_t expert = lane % 8;
                    if (expert >= local) continue;
                    const uint32_t source = (warp * 32 + lane) / 8;
                    uint32_t sender_prefix = 0;
                    for (uint32_t previous = 0; previous < expert; ++previous)
                        sender_prefix += l::dispatch_chunk_count(counts[source][destination * local + previous]);
                    assert(packet_ends[lane] - l::dispatch_chunk_count(lanes[lane]) == sender_prefix);
                }
                for (uint32_t distance : {16u, 8u}) {
                    const auto before = lanes;
                    for (uint32_t lane = 0; lane < 32; ++lane)
                        lanes[lane] += before[lane ^ distance];
                }
                for (uint32_t e = 0; e < local; ++e)
                    partial[warp * local + e] = lanes[e];
            }
            std::array<uint32_t, 32> block_lanes{};
            uint32_t original_packed = 0;
            for (uint32_t e = 0; e < local; ++e) {
                uint32_t total = 0, oracle = 0;
                for (uint32_t warp = 0; warp < 16; ++warp)
                    total += partial[warp * local + e];
                for (uint32_t source = 0; source < ranks; ++source)
                    oracle += counts[source][destination * local + e];
                assert(total == oracle);
                block_lanes[e] = workspace.config.get_routed_m_blocks<true>(total);
                original_packed += l::kCountArrivalBit + workspace.config.get_routed_m_blocks<true>(oracle);
            }
            const uint32_t blocks = std::accumulate(block_lanes.begin(), block_lanes.end(), 0u);
            const uint32_t packed = local * l::kCountArrivalBit + blocks;
            assert(packed == original_packed);
            assert((packed & ~l::kCountValueMask) == local * l::kCountArrivalBit);
            assert((packed & l::kCountValueMask) == blocks);
        }
        for (uint32_t e = 0; e < local; ++e) {
            const uint32_t global = destination * local + e;
            std::vector<uint32_t> prefix(ranks + 1);
            for (uint32_t source = 0; source < ranks; ++source)
                prefix[source + 1] = prefix[source] + counts[source][global];
            const uint32_t blocks = workspace.config.get_routed_m_blocks<true>(prefix.back());
            std::vector<uint32_t> seen(prefix.back());
            std::array<uint32_t, 32> cached_source{}, cached_begin{}, count_loads{};
            std::array<uint32_t, 32> cached_count;
            cached_count.fill(counts[0][global]);
            count_loads.fill(1);
            for (uint32_t block = 0; block < blocks; ++block) {
                const auto range = l::get_expert_block_rows(prefix.back(), blocks, block);
                std::vector<uint32_t> lengths(range.end - range.begin);
                for (uint32_t core = 0; core < 32; ++core) {
                    uint32_t source = 0;
                    for (uint32_t row = range.begin + core; row < range.end; row += 32) {
                        while (row >= prefix[source + 1]) ++source;
                        const uint32_t slot = row - prefix[source];
                        assert(slot < counts[source][global]);
                        ++seen[row];
                        uint32_t packet_prefix = 0;
                        for (uint32_t earlier = 0; earlier < e; ++earlier) {
                            const uint32_t n = counts[source][destination * local + earlier];
                            packet_prefix += l::dispatch_chunk_count(n);
                        }
                        // The sender retains its original route record; the receiver
                        // extracts the return row instead of reconstructing a return_base.
                        const uint32_t expected_return = std::accumulate(counts[source].begin(), counts[source].begin() + global, 0u) + slot;
                        const uint32_t route = l::pack_return_route(slot % tokens, expected_return);
                        assert(((route >> l::kReturnTokenBits) & l::kReturnRowMask) == expected_return);
                        assert(l::return_token(route) == slot % tokens);
                        const uint64_t packet = source * workspace.dispatch_packets_per_source + packet_prefix + slot / 16;
                        assert(packet < (source + 1) * workspace.dispatch_packets_per_source);
                        // Count cursor lookup matches the independent prefix oracle,
                        // including zero sources and every block/core restart.
                        uint32_t cursor = 0, begin = 0;
                        while (row - begin >= counts[cursor][global])
                            begin += counts[cursor++][global];
                        assert(cursor == source && row - begin == slot);
                        // Retain a source interval across M-blocks. Repeated flag
                        // retries resolve the same row without another count load.
                        for (uint32_t retry = 0; retry < 3; ++retry) {
                            const uint32_t before = count_loads[core];
                            while (row - cached_begin[core] >= cached_count[core]) {
                                cached_begin[core] += cached_count[core];
                                assert(++cached_source[core] < ranks);
                                cached_count[core] = counts[cached_source[core]][global];
                                ++count_loads[core];
                            }
                            assert(cached_source[core] == source && row - cached_begin[core] == slot);
                            assert(cached_begin[core] + cached_count[core] == prefix[source + 1]);
                            if (retry) assert(count_loads[core] == before);
                        }
                        const uint64_t token = packet * workspace.dispatch_packet_bytes +
                            uint64_t{slot % l::kDispatchChunkRows} * workspace.dispatch_token_stride;
                        assert(token + workspace.dispatch_token_stride <= workspace.dispatch_packet_count * workspace.dispatch_packet_bytes);
                        lengths[row - range.begin] = l::dispatch_return_rows(row, prefix[source], prefix[source + 1], range.begin, range.end - range.begin);
                    }
                }
                std::vector<uint32_t> returned(lengths.size());
                for (uint32_t core = 0; core < 32; ++core) {
                    uint32_t steps = 0;
                    for (uint32_t row = u::first_push_row<4>(0, core); row < lengths.size();) {
                        assert(++steps <= 256);
                        const uint32_t n = lengths[row];
                        for (uint32_t j = 0; j < n; ++j) {
                            assert(row + j < returned.size());
                            ++returned[row + j];
                        }
                        row = u::next_push_row<4>(row, n ? n : 1);
                    }
                }
                assert(std::all_of(returned.begin(), returned.end(), [](uint32_t n) { return n == 1; }));
            }
            assert(std::all_of(seen.begin(), seen.end(), [](uint32_t n) { return n == 1; }));
            assert(std::all_of(count_loads.begin(), count_loads.end(),
                               [ranks](uint32_t n) { return n <= ranks; }));
        }
    }
}

int main() {
    for (uint32_t ranks : {8u, 16u, 32u, 64u})
        for (uint32_t tokens : {1u, 15u, 16u, 17u, 128u, 255u, 256u, 512u})
            for (uint32_t seed = 0; seed < 3; ++seed)
                check(ranks, tokens, seed);
}
