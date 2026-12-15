#include "kernel_operator.h"

using namespace AscendC;
#include "adarms_gate_row.h"

constexpr uint32_t kAdaDownRows = 50;

__aicore__ inline void LoadSplitGateRow(TQue<QuePosition::VECIN, 2>& queue,
                                       GlobalTensor<float> partials,
                                       GlobalTensor<bfloat16_t> residual, uint32_t off) {
    auto row = queue.AllocTensor<float>();
    const DataCopyParams params{2, kAdaGateCols * sizeof(float) / 32,
                                (kAdaDownRows - 1) * kAdaGateCols * sizeof(float) / 32, 0};
    DataCopy(row, partials[off], params);
    DataCopy(row[2 * kAdaGateCols].ReinterpretCast<bfloat16_t>(), residual[off], kAdaGateCols);
    queue.EnQue(row);
}

extern "C" __global__ __aicore__ void fused_action_down_merge_adarms_gate(
    GM_ADDR partials, GM_ADDR residual, GM_ADDR gate_style, GM_ADDR style,
    GM_ADDR hidden, GM_ADDR out, float eps) {
    uint32_t row = GetBlockIdx();
    if (row >= kAdaDownRows) return;
    // Each input slot holds two FP32 partials and one BF16 residual row.
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    pipe.InitBuffer(inQueue, 2, 5 * kAdaGateCols * sizeof(bfloat16_t));
    pipe.InitBuffer(outQueue, 2, 2 * kAdaGateCols * sizeof(bfloat16_t));
    GlobalTensor<float> gp;
    GlobalTensor<bfloat16_t> gr, gg, gs, gh, go;
    gp.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partials));
    gr.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    gg.SetGlobalBuffer((__gm__ bfloat16_t*)gate_style);
    gs.SetGlobalBuffer((__gm__ bfloat16_t*)style);
    gh.SetGlobalBuffer((__gm__ bfloat16_t*)hidden);
    go.SetGlobalBuffer((__gm__ bfloat16_t*)out);

    LoadSplitGateRow(inQueue, gp, gr, row * kAdaGateCols);
    AdaRmsGateRow compute;
    compute.Init(pipe, gg, gs);
    const uint32_t stride = GetBlockNum();
    for (; row < kAdaDownRows; row += stride) {
        if (row + stride < kAdaDownRows) {
            LoadSplitGateRow(inQueue, gp, gr, (row + stride) * kAdaGateCols);
        }
        auto input = inQueue.DeQue<float>();
        auto output = outQueue.AllocTensor<bfloat16_t>();
        compute.RunSplit(input, input[2 * kAdaGateCols].ReinterpretCast<bfloat16_t>(),
                    output, output[kAdaGateCols], eps);
        inQueue.FreeTensor(input);
        outQueue.EnQue(output);
        output = outQueue.DeQue<bfloat16_t>();
        DataCopy(gh[row * kAdaGateCols], output, kAdaGateCols);
        DataCopy(go[row * kAdaGateCols], output[kAdaGateCols], kAdaGateCols);
        outQueue.FreeTensor(output);
    }
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pi05_action_down_merge_norm(
    void* stream, void* partials, void* residual, void* gate, void* style,
    void* hidden, void* normalized, float eps) {
    fused_action_down_merge_adarms_gate<<<20, nullptr, stream>>>(
        partials, residual, gate, style, hidden, normalized, eps);
}
#endif
