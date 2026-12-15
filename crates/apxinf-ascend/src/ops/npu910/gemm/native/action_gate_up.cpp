#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kRows = 50;
constexpr int kWidth = 8192;
constexpr int kInner = 1024;
constexpr int kNPerCore = 512;
constexpr int kTileM = 64;
constexpr int kTileN = 128;
constexpr int kTileK = 128;
constexpr int kWeightPanelK = 512;
constexpr int kNParts = kWidth / kNPerCore;

using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, bfloat16_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;

__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRows;
    config.singleCoreN = kNPerCore;
    config.singleCoreK = kInner;
    config.basicM = kTileM;
    config.basicN = kTileN;
    config.basicK = kTileK;
    config.enableSetBias = false;

    using Single = Std::tuple<Std::integral_constant<int, kRows>,
        Std::integral_constant<int, kNPerCore>, Std::integral_constant<int, kInner>>;
    using TileM = Std::integral_constant<int, kTileM>;
    using TileN = Std::integral_constant<int, kTileN>;
    using L1 = Std::tuple<TileM, TileN, Std::integral_constant<int, kInner>,
        Std::integral_constant<int, kWeightPanelK>>;
    using Base = Std::tuple<TileM, TileN, Std::integral_constant<int, kTileK>>;
    auto tiling = GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(config);
    // Reuse one full-K activation panel across columns and double-buffer weights.
    tiling.depthA1 = tiling.stepKa;
    return tiling;
}
constexpr auto kTiling = MakeTiling();
}

template <bool TileMajor>
__aicore__ inline void Project(GM_ADDR activation, GM_ADDR weight, GM_ADDR output) {
    const int n = GetBlockIdx() * kNPerCore;

    GlobalTensor<bfloat16_t> a, b, c;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(activation));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(weight) + n * kInner);
    // Packed tiles retain the logical projection columns and only change row pitch.
    c.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output) + (TileMajor ? n * kRows : n));
    TPipe pipe;
    MatmulImpl<A, B, C, C, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kRows, TileMajor ? kNPerCore : kWidth, kInner);
    matmul.SetSingleShape(kRows, kNPerCore, kInner);
    matmul.SetTensorA(a);
    matmul.SetTensorB(b);
    matmul.IterateAll(c);
    matmul.End();
}

extern "C" __global__ __aicore__ void action_gate_up_bf16(
    GM_ADDR activation, GM_ADDR weight, GM_ADDR output, bool tileMajor) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (tileMajor) {
        Project<true>(activation, weight, output);
    } else {
        Project<false>(activation, weight, output);
    }
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_action_gate_up_bf16(
    void* stream, void* activation, void* weight, void* output, bool tileMajor) {
    action_gate_up_bf16<<<kNParts, nullptr, stream>>>(activation, weight, output, tileMajor);
}
#endif
