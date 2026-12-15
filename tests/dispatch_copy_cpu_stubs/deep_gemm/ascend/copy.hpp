#pragma once
#include <deep_gemm/common.hpp>
#include <cassert>
#include <cstring>
#define __ubuf__
constexpr int DSB_UB = 0;
inline void asc_sync_data_barrier(int) {}
namespace deep_gemm {
struct float8_e4m3_t { uint8_t value; };
template <typename T> struct ub_ptr {
    uint32_t shape_n;uintptr_t addr;
    ub_ptr(uint32_t, uint32_t n, uintptr_t a) : shape_n(n),addr(a) {}
    T* ptr() const {return reinterpret_cast<T*>(addr);}
    uint32_t size_per_stage() const {return shape_n*sizeof(T);}
};
inline uint32_t copy_calls = 0;
template <uint32_t Batch=1,typename T>
void copy_gm_to_ub(ub_ptr<T> dst,T* src,uint32_t rows,uint32_t bytes,uint64_t src_stride,uint32_t dst_stride,
                  asc_load_l2_cache_mode,uint8_t padding=0,bool = false,uint64_t dst_batch=0,uint64_t src_batch=0) {
    ++copy_calls;
    for(uint32_t batch=0;batch<Batch;++batch)for(uint32_t row=0;row<rows;++row) {
        auto* to=reinterpret_cast<uint8_t*>(dst.ptr())+batch*dst_batch+row*dst_stride;
        auto* from=reinterpret_cast<uint8_t*>(src)+batch*src_batch+row*src_stride;
        std::memcpy(to,from,bytes);
        std::memset(to+bytes,0,padding);
    }
}
}
