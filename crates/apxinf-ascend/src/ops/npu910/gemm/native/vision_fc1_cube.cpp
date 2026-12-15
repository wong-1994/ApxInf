#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 768;
constexpr int kWidth = 1152;
constexpr int kCols = 4352;
constexpr int kRowsPerCore = 128;
constexpr int kColsPerCore = 1536;
constexpr int kColumnParts = (kCols + kColsPerCore - 1) / kColsPerCore;
using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using Bias = MatmulType<TPosition::GM, CubeFormat::ND, float>;
__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRowsPerCore;
    config.singleCoreN = kColsPerCore;
    config.singleCoreK = kWidth;
    config.basicM = 128;
    config.basicN = 128;
    config.basicK = 128;
    return GetMatmulApiTiling<A, B, C, Bias>(config);
}
constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_vision_fc1_cube(
    GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    // Six row slabs by three column groups. The final group writes 1280 columns.
    const int row = GetBlockIdx() / kColumnParts * kRowsPerCore;
    const int col = GetBlockIdx() % kColumnParts * kColsPerCore;
    const int remaining = kCols - col;
    const int cols = remaining < kColsPerCore ? remaining : kColsPerCore;

    GlobalTensor<bfloat16_t> a, b, c;
    GlobalTensor<float> d;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input) + row * kWidth);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + col * kWidth);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + row * kCols + col);
    d.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias) + col);
    TPipe pipe;
    MatmulImpl<A, B, C, Bias, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, kCols, kWidth);
    matmul.SetSingleShape(kRowsPerCore, cols, kWidth);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.SetBias(d);
    matmul.IterateAll(c);
    matmul.End();
}
