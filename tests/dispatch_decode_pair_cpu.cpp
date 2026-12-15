#include <deep_gemm/dispatch_data_as_flag.hpp>
#include <algorithm>
#include <cassert>
#include <vector>
namespace d=deep_gemm;
namespace m=d::mega_moe;
namespace l=m::layout;
template<uint32_t Hidden>void check() {
    constexpr uint32_t SF=Hidden/d::MX_SF_DIVISOR*sizeof(int16_t);
    constexpr uint32_t SFStride=d::aligned(SF,32u);
    constexpr uint32_t Wire=l::dispatch_token_bytes(Hidden);
    constexpr uint32_t guard=64;
    std::vector<uint8_t> wire(2*Wire,0xef),x(guard+2*Hidden+guard,0xcd),sf(guard+2*SFStride+guard,0xcd);
    for(uint32_t row=0;row<2;++row)for(uint32_t i=0;i<Hidden+SF;++i)
        wire[row*Wire+l::dispatch_payload_offset(i)]=(row*97+i*13+i/79)&255;
    d::copy_calls=0;
    m::decode_dispatch_token_pair<Hidden>(d::ub_ptr<d::float8_e4m3_t>(1,Hidden,reinterpret_cast<uintptr_t>(x.data()+guard)),
        d::ub_ptr<int16_t>(1,SFStride/2,reinterpret_cast<uintptr_t>(sf.data()+guard)),wire.data(),Wire);
    assert(d::copy_calls<=4);
    for(uint32_t row=0;row<2;++row) {
        for(uint32_t i=0;i<Hidden;++i)assert(x[guard+row*Hidden+i]==wire[row*Wire+l::dispatch_payload_offset(i)]);
        for(uint32_t i=0;i<SF;++i)assert(sf[guard+row*SFStride+i]==wire[row*Wire+l::dispatch_payload_offset(Hidden+i)]);
    }
    for(uint32_t i=0;i<guard;++i) {
        assert(x[i]==0xcd && x[guard+2*Hidden+i]==0xcd);
        assert(sf[i]==0xcd && sf[guard+2*SFStride+i]==0xcd);
    }
}
int main(){check<512>();check<1024>();check<1536>();check<5120>();check<7168>();check<8192>();}
