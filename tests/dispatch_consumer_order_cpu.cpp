#include <deep_gemm/layout/mega_moe.hpp>
#include <algorithm>
#include <cassert>
#include <vector>

namespace l = deep_gemm::mega_moe::layout;

int main() {
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        for (uint32_t n = 1; n <= 129; ++n) {
            const uint32_t total = ranks * n;
            std::vector<bool> seen(total);
            std::vector<uint32_t> slots(ranks);
            for (uint32_t row = 0; row < total; ++row) {
                const uint32_t source = l::dispatch_stripe_source(row, total, ranks);
                assert(source < total && !seen[source]);
                seen[source] = true;
                assert(l::dispatch_stripe_row(source, total, ranks) == row);
                assert(source % n == slots[source / n]++);
                if (n >= l::BLOCK_M / ranks && row < l::BLOCK_M)
                    assert(source % n < l::BLOCK_M / ranks);
            }
        }
        assert(l::dispatch_send_lanes(ranks, false) == 1);
        for (bool consumer_order : {false, true}) {
            const uint32_t lanes = l::dispatch_send_lanes(ranks, consumer_order);
            for (uint32_t n : {0u, 1u, 16u, 17u, 63u, 64u, 1024u}) {
                std::vector<uint32_t> counts{0, n, 1, 33, 17, 0};
                uint32_t prefix = 0;
                for (uint32_t count : counts) {
                    const uint32_t chunks = l::dispatch_chunk_count(count);
                    const uint32_t warm = l::dispatch_warm_chunks(prefix, chunks);
                    std::vector<uint32_t> owners(chunks);
                    for (uint32_t c = 0; c < warm; ++c)
                        ++owners[c];
                    for (uint32_t lane = 0; lane < lanes; ++lane)
                        for (uint32_t c = warm + lane; c < chunks; c += lanes)
                            ++owners[c];
                    assert(std::all_of(owners.begin(), owners.end(), [](auto x) { return x == 1; }));
                    prefix += chunks;
                }
            }
        }
    }
}
