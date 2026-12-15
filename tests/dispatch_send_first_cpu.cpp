#include <deep_gemm/layout/mega_moe.hpp>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
namespace l = deep_gemm::mega_moe::layout;

int main() {
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        for (const auto& counts : std::vector<std::vector<uint32_t>>{
                 {4, 4, 4, 4, 4, 4}, {0, 0, 1, 0, 33, 17}, {33, 1, 0, 0, 0, 65},
                 {0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0}, {17, 0, 0, 0, 0, 0}}) {
            for (uint32_t rank = 0; rank < ranks; ++rank) {
                uint32_t mte = 0, urma = 0;
                for (uint32_t peer = 0; peer < ranks; ++peer) {
                    const bool same_host = ranks == 8 or peer / 8 == rank / 8;
                    uint32_t prefix = 0, warm_count = 0;
                    for (uint32_t e = 0; e < counts.size(); ++e) {
                        const uint32_t chunks = l::dispatch_chunk_count(counts[e]);
                        const uint32_t warm = l::dispatch_warm_chunks(prefix, chunks);
                        warm_count += warm;
                        std::vector<uint32_t> owners(chunks);
                        // The first two packets have independent peer-major owners.
                        for (uint32_t chunk = 0; chunk < warm; ++chunk) {
                            const uint32_t owner = (2 * peer + prefix + chunk) % deep_gemm::kNumAICores;
                            assert(owner < deep_gemm::kNumAICores);
                            assert(l::dispatch_mte_send(same_host, prefix, chunk));
                            ++owners[chunk]; ++mte;
                        }
                        // Remaining packets belong to the bulk expert-major owner.
                        const uint32_t index = e * ranks + peer;
                        assert(l::dispatch_urma_expert(index, ranks, counts.size()) == peer * counts.size() + e);
                        for (uint32_t chunk = warm; chunk < chunks; ++chunk) {
                            ++owners[chunk];
                            const bool use_mte = l::dispatch_mte_send(same_host, prefix, chunk);
                            assert(use_mte == same_host);
                            use_mte ? ++mte : ++urma;
                        }
                        assert(std::all_of(owners.begin(), owners.end(), [](auto n) { return n == 1; }));
                        prefix += chunks;
                    }
                    assert(warm_count == std::min(2u, prefix));
                }
                if (counts == std::vector<uint32_t>{4, 4, 4, 4, 4, 4}) {
                    assert(mte == 2 * (ranks - 8) + 6 * 8);
                    assert(urma == 4 * (ranks - 8));
                    assert(mte + urma == 6 * ranks);
                }
            }
        }
    }
}
