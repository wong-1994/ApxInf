#include "kernel_operator.h"

using namespace AscendC;
#include "rope_strided.h"

extern "C" __global__ __aicore__ void fused_qkv_rope_vector(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v, uint32_t rows) {
    RunStridedRope(x, cos, sin, q, k, v, rows);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_rope_vector(
    void* stream, void* x, void* cos, void* sin, void* q, void* k, void* v,
    uint32_t rows, uint32_t blocks) {
    fused_qkv_rope_vector<<<blocks, nullptr, stream>>>(x, cos, sin, q, k, v, rows);
    return 0;
}
#endif
