#include <deep_gemm/layout/mega_moe.hpp>

#include <cassert>

namespace layout = deep_gemm::mega_moe::layout;

static void check_layout(const layout::Workspace& workspace) {
    const auto& config = workspace.config;
    const uint64_t row_bytes = config.hidden + config.num_input_sf_pairs * sizeof(int16_t);
    assert(workspace.dispatch_commit_offset % 32 == 0);
    assert(workspace.dispatch_commit_offset + 32 == workspace.dispatch_packet_bytes);
    // Full and partial chunks use the same tail, including views of a larger root.
    for (uint32_t rows = 1; rows <= layout::kDispatchChunkRows; ++rows) {
        assert(rows * row_bytes <= workspace.dispatch_commit_offset);
        for (uint32_t row = 0; row < rows; ++row) {
            const uint64_t x_end = (row + 1) * uint64_t{config.hidden};
            const uint64_t sf_end = rows * uint64_t{config.hidden} +
                (row + 1) * uint64_t{config.num_input_sf_pairs} * sizeof(int16_t);
            assert(x_end <= rows * uint64_t{config.hidden});
            assert(sf_end <= workspace.dispatch_commit_offset);
        }
    }
    // Packet slots cannot alias the next packet's payload or tail.
    assert(workspace.dispatch_send.offset + workspace.dispatch_packet_count * workspace.dispatch_packet_bytes <=
           workspace.dispatch_inbox.offset);
    assert(workspace.dispatch_inbox.offset + workspace.dispatch_packet_count * workspace.dispatch_packet_bytes <=
           workspace.num_aligned_bytes);
}

int main() {
    // Two warm experts per remote peer; never turn later chunks into MTE.
    for (uint32_t ranks : {8u, 16u, 32u, 64u}) {
        const uint32_t local_experts = 384 / ranks;
        uint32_t mte = 0, urma = 0;
        for (uint32_t expert = 8 * local_experts; expert < 384; ++expert) {
            if (layout::dispatch_mte_prefix(expert % local_experts, 0)) ++mte;
            else ++urma;
            assert(not layout::dispatch_mte_prefix(expert % local_experts, 1));
        }
        assert(mte == (ranks - 8) * 2);
        assert(mte + urma == (ranks - 8) * local_experts);
    }
    const layout::Workspace root{{16, 384, 1, 1024, 6, 5120, 2304}, 0, true};
    const layout::Workspace view{{16, 384, 1, 128, 6, 5120, 2304}, root.num_max_progress_blocks,
                                  true, root.dispatch_storage};
    const layout::Workspace small{{8, 384, 1, 17, 6, 512, 512}, 0, true};
    const layout::Workspace disabled{{16, 384, 1, 1024, 6, 5120, 2304}};
    for (const auto* workspace : {&root, &view, &small})
        check_layout(*workspace);
    assert(root.dispatch_inbox.offset == view.dispatch_inbox.offset);
    assert(root.dispatch_packet_bytes == view.dispatch_packet_bytes);
    assert(root.dispatch_commit_offset == view.dispatch_commit_offset);
    assert(disabled.dispatch_packet_count == 0);
    // The disabled path reserves no Dispatch storage.
    assert(disabled.dispatch_next_offset == disabled.next_offset);

}
