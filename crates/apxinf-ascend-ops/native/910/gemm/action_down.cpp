#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 50;
constexpr int kWidth = 1024;
constexpr int kInner = 4096;
constexpr int kNPerCore = 128;
constexpr int kKPerCore = kInner / 2;
constexpr int kNParts = kWidth / kNPerCore;

using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, float>;

__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRows;
    config.singleCoreN = kNPerCore;
    config.singleCoreK = kKPerCore;
    config.basicM = 64;
    config.basicN = kNPerCore;
    config.basicK = 128;
    return GetMatmulApiTiling<A, B, C, C>(config);
}
constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_action_down_split_k(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR partials) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const int block = GetBlockIdx();
    const int n = block % kNParts * kNPerCore;
    const int kPart = block / kNParts;
    const int k = kPart * kKPerCore;

    GlobalTensor<bfloat16_t> a, b;
    GlobalTensor<float> c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(activation) + k);
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + n * kInner + k * 16);
    c.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partials) + kPart * kRows * kWidth + n);
    TPipe pipe;
    MatmulImpl<A, B, C, C, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, kWidth, kInner);
    matmul.SetSingleShape(kRows, kNPerCore, kKPerCore);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.IterateAll(c);
    matmul.End();
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pi05_action_down_split_k(
    void* stream, void* activation, void* weight, void* partials) {
    pi05_action_down_split_k<<<2 * kNParts, nullptr, stream>>>(activation, weight, partials);
}
#endif
