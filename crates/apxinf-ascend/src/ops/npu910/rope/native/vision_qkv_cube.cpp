#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 768;
constexpr int kWidth = 1152;
constexpr int kRowsPerCore = 128;
using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, float>;
__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRowsPerCore;
    config.singleCoreN = kWidth;
    config.singleCoreK = kWidth;
    config.basicM = 128;
    config.basicN = 128;
    config.basicK = 128;
    return GetMatmulApiTiling<A, B, C, Bias>(config);
}
constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_vision_qkv_cube(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR query, GM_ADDR key, GM_ADDR value) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Each block writes one full-width, 128-row slab of a BSND projection.
    const int projection = GetBlockIdx() % 3;
    const int row = GetBlockIdx() / 3 * kRowsPerCore;
    const int weightCol = projection * kWidth;
    GM_ADDR output = projection == 0 ? query : (projection == 1 ? key : value);
    GlobalTensor<bfloat16_t> a, b, c;
    GlobalTensor<float> d;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + row * kWidth);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + weightCol * kWidth);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * kWidth);
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias) + weightCol);
    TPipe pipe;
    MatmulImpl<A, B, C, Bias, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, kWidth, kWidth);
    matmul.SetSingleShape(kRowsPerCore, kWidth, kWidth);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.SetBias(d);
    matmul.IterateAll(c);
    matmul.End();
}
