#include "kernel_operator.h"

using namespace AscendC;
#include "geglu_pipelined.h"

namespace {
constexpr uint32_t kRows = 50;
constexpr uint32_t kWidth = 4096;
constexpr uint32_t kTile = 512;
constexpr uint32_t kRowSlices = 3;
constexpr uint32_t kDmaTile = kTile * sizeof(bfloat16_t) / 32;

// Each Vector block owns a contiguous row slice of one tile.
__aicore__ inline void RunTiledGeglu(GM_ADDR input, GM_ADDR output) {
    const uint32_t tile = GetBlockIdx() / kRowSlices;
    const uint32_t slice = GetBlockIdx() % kRowSlices;
    const uint32_t start = slice * kRows / kRowSlices;
    const uint32_t rows = (slice + 1) * kRows / kRowSlices - start;
    const uint32_t count = rows * kTile;
    const uint32_t upOffset = (tile * kRows + start) * kTile;
    constexpr uint32_t kGateDelta = kWidth * kRows;

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> upQueue, gateQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> upBuffer, gateBuffer, scratchBuffer;
    pipe.InitBuffer(upQueue, 1, count * sizeof(bfloat16_t));
    pipe.InitBuffer(gateQueue, 1, count * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, count * sizeof(bfloat16_t));
    pipe.InitBuffer(upBuffer, count * sizeof(float));
    pipe.InitBuffer(gateBuffer, count * sizeof(float));
    pipe.InitBuffer(scratchBuffer, count * sizeof(float));

    GlobalTensor<bfloat16_t> projected, activated;
    projected.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    activated.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));

    auto upIn = upQueue.AllocTensor<bfloat16_t>();
    auto gateIn = gateQueue.AllocTensor<bfloat16_t>();
    DataCopy(upIn, projected[upOffset], count);
    DataCopy(gateIn, projected[upOffset + kGateDelta], count);
    upQueue.EnQue(upIn);
    gateQueue.EnQue(gateIn);
    auto up = upBuffer.Get<float>();
    auto gate = gateBuffer.Get<float>();
    auto scratch = scratchBuffer.Get<float>();
    upIn = upQueue.DeQue<bfloat16_t>();
    gateIn = gateQueue.DeQue<bfloat16_t>();
    Cast(up, upIn, RoundMode::CAST_NONE, count);
    Cast(gate, gateIn, RoundMode::CAST_NONE, count);
    upQueue.FreeTensor(upIn);
    gateQueue.FreeTensor(gateIn);

    ApplyGeglu(up, gate, scratch, count);

    auto result = outputQueue.AllocTensor<bfloat16_t>();
    Cast(result, up, RoundMode::CAST_RINT, count);
    outputQueue.EnQue(result);
    result = outputQueue.DeQue<bfloat16_t>();
    constexpr uint16_t kOutGap = (kWidth / kTile - 1) * kDmaTile;
    DataCopy(activated[start * kWidth + tile * kTile], result,
             {static_cast<uint16_t>(rows), kDmaTile, 0, kOutGap});
    outputQueue.FreeTensor(result);
}
}

extern "C" __global__ __aicore__ void geglu_narrow_vector(
    GM_ADDR x, GM_ADDR out, uint32_t rows, uint32_t cols) {
    RunPipelinedGeglu(x, out, rows, cols);
}

extern "C" __global__ __aicore__ void action_geglu_tiled(GM_ADDR x, GM_ADDR out) {
    RunTiledGeglu(x, out);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_action_geglu_tiled(void* stream, void* x, void* out) {
    action_geglu_tiled<<<kWidth / kTile * kRowSlices, nullptr, stream>>>(x, out);
}

extern "C" int launch_geglu_vector(
    void* stream, void* x, void* out, uint32_t rows, uint32_t cols, uint32_t blocks) {
    geglu_narrow_vector<<<blocks, nullptr, stream>>>(x, out, rows, cols);
    return 0;
}
#endif
