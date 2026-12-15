#include "kernel_operator.h"

using namespace AscendC;
#include "small_mqa_scaled_softmax.h"

namespace {
// The 910B4 can assign ten complete query rows to each Vector core.
constexpr uint32_t kSharedTileBlocks = 40;
}

extern "C" __global__ __aicore__ void padded_small_mqa_scaled_softmax_vector(
    GM_ADDR logits, GM_ADDR probs) {
    if (GetBlockNum() != kSharedTileBlocks) {
        SmallMqaScaledSoftmax<true, 12>(logits, probs);
        return;
    }

    constexpr uint32_t pitch = SMALL_MQA_PADDED_KEYS;
    constexpr uint32_t tileRows = (SMALL_MQA_ROWS + kSharedTileBlocks - 1) / kSharedTileBlocks;
    constexpr uint32_t tileElements = tileRows * pitch;
    const uint32_t block = GetBlockIdx();
    const uint32_t first = block * SMALL_MQA_ROWS / kSharedTileBlocks;
    const uint32_t end = (block + 1) * SMALL_MQA_ROWS / kSharedTileBlocks;
    const uint32_t count = end - first;

    GlobalTensor<bfloat16_t> input, output;
    constexpr uint32_t elements = SMALL_MQA_ROWS * pitch;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits), elements);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probs), elements);

    TPipe pipe;
    TBuf<TPosition::VECCALC> transfer, values, probabilities, work;
    pipe.InitBuffer(transfer, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(values, tileElements * sizeof(float));
    pipe.InitBuffer(probabilities, tileElements * sizeof(float));
    pipe.InitBuffer(work, SMALL_MQA_WORK_BYTES);

    // Each block handles one tile. The input cast finishes before the final
    // cast writes probabilities back into the same BF16 transfer buffer.
    auto local = transfer.Get<bfloat16_t>();
    DataCopy(local, input[first * pitch], count * pitch);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    ComputeSmallMqaScaledSoftmax<true, pitch>(
        local, local, values.Get<float>(), probabilities.Get<float>(), work.Get<uint8_t>(), count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output[first * pitch], local, count * pitch);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_padded_small_mqa_scaled_softmax_vector(
    void* stream, void* logits, void* probs, uint32_t blocks) {
    padded_small_mqa_scaled_softmax_vector<<<blocks, nullptr, stream>>>(logits, probs);
    return 0;
}
#endif
