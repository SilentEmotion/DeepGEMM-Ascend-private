#include <deep_gemm/common.hpp>
#include <deep_gemm/dispatch_pair.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <cassert>
#include <vector>
namespace m = deep_gemm::mega_moe;
namespace l = deep_gemm::mega_moe::layout;
int main() {
    // No overlap or missing rows, including idle owners and partial tails.
    for (uint32_t rows = 0; rows <= 256; ++rows) {
        std::vector<uint32_t> seen(rows);
        for (uint32_t core = 0; core < 32; ++core) {
            auto range = m::dispatch_recv_range(rows, core, 32);
            assert(range.begin <= range.end && range.end <= rows && range.end-range.begin <= 8);
            for (auto row = range.begin; row < range.end; ++row) ++seen[row];
        }
        for (auto n : seen) assert(n == 1);
    }
    // Arbitrary per-peer row counts; batch only within the same inbox packet.
    for (uint32_t seed = 0; seed < 40; ++seed) {
        std::vector<uint32_t> prefix(64);uint32_t total=0;
        for (uint32_t peer=0;peer<64;++peer) {total+=(peer*13+seed*7)%9;prefix[peer]=total;}
        if (total > 256) continue;
        std::vector<uint32_t> seen(total);
        for (uint32_t core=0;core<32;++core) {
            auto range=m::dispatch_recv_range(total,core,32);uint32_t stage=0;
            m::DispatchDestination dst;dst.init(0,total,0,total,1);
            for (uint32_t row=range.begin;row<range.end;) {
                uint32_t peer=0;while(row>=prefix[peer])++peer;
                auto begin=peer?prefix[peer-1]:0;auto slot=row-begin;
                assert(dst.row(row,total,1)==row);
                assert(dst.slot(row,begin,prefix[peer],total,1)==slot);
                bool pair=m::dispatch_inbox_pair_room(range.end-row,prefix[peer]-row,slot,16,stage,3);
                uint32_t count=pair?2:1;
                assert(stage+count<=3 && row+count<=range.end && slot%16+count<=16);
                for(uint32_t i=0;i<count;++i)++seen[row+i];
                row+=count;stage=(stage+count)%3;
            }
        }
        for(auto n:seen)assert(n==1);
    }
    for(uint32_t slot=0;slot<33;++slot)for(uint32_t stage=0;stage<3;++stage) {
        bool ready=m::dispatch_inbox_pair_room(2,2,slot,16,stage,3);
        assert(ready==(slot%16!=15 && stage!=2));
        assert(!m::dispatch_inbox_pair_room(1,2,slot,16,stage,3));
        assert(!m::dispatch_inbox_pair_room(2,1,slot,16,stage,3));
    }
    // Any incomplete flag in either row, including stale same-bank epoch, blocks both.
    constexpr uint64_t epoch=(uint64_t{1}<<40)+9;
    std::vector<uint64_t> flags(l::dispatch_token_units(5120)*4*2,epoch);
    for(uint32_t word=0;word<flags.size();++word) {
        flags[word]=epoch-2;assert(!l::dispatch_flags_ready(flags.data(),22,epoch));
        flags[word]=epoch;assert(l::dispatch_flags_ready(flags.data(),22,epoch));
    }
}
