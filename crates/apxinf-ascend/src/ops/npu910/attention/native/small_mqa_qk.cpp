#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"

using namespace AscendC;
namespace {
constexpr int kQueryRows = 400;
constexpr int kCacheRows = 1024;
constexpr int kHeadDim = 256;
constexpr int kRowsPerCore = 80;
constexpr int kKeysPerCore = 256;
constexpr int kKeyParts = kCacheRows / kKeysPerCore;

using A = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;
using B = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t>;

__aicore__ constexpr auto MakeTiling() {
    auto config = GetMDLConfig();
    config.enUnitFlag = true;
    config.singleCoreM = kRowsPerCore;
    config.singleCoreN = kKeysPerCore;
    config.singleCoreK = kHeadDim;
    config.basicM = kRowsPerCore;
    config.basicN = 128;
    config.basicK = 128;
    using TileM = Std::integral_constant<int, kRowsPerCore>;
    using TileN = Std::integral_constant<int, 128>;
    using TileK = Std::integral_constant<int, 128>;
    using FullK = Std::integral_constant<int, kHeadDim>;
    using Single = Std::tuple<TileM, Std::integral_constant<int, kKeysPerCore>, FullK>;
    using L1 = Std::tuple<TileM, TileN, FullK, FullK>;
    using Base = Std::tuple<TileM, TileN, TileK>;
    auto tiling = GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(config);
    // Five even row groups keep the full query panel resident across two key tiles.
    tiling.depthA1 = tiling.stepKa;
    return tiling;
}
constexpr auto kTiling = MakeTiling();
}

extern "C" __global__ __aicore__ void pi05_padded_small_mqa_qk(
    GM_ADDR query, GM_ADDR key, GM_ADDR logits) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const int row = GetBlockIdx() / kKeyParts * kRowsPerCore;
    const int col = GetBlockIdx() % kKeyParts * kKeysPerCore;
    const int remaining = kQueryRows - row;
    const int rows = remaining < kRowsPerCore ? remaining : kRowsPerCore;

    GlobalTensor<bfloat16_t> q, k, scores;
    q.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(query) + row * kHeadDim);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key) + col * kHeadDim);
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits) + row * kCacheRows + col);

    TPipe pipe;
    MatmulImpl<A, B, C, C, kTiling> matmul;
    matmul.SetSubBlockIdx(0);
    matmul.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    matmul.SetOrgShape(kQueryRows, kCacheRows, kHeadDim);
    matmul.SetSingleShape(rows, kKeysPerCore, kHeadDim);
    matmul.SetTensorA(q);
    matmul.SetTensorB(k, true);
    matmul.IterateAll(scores);
    matmul.End();
}
