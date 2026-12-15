#include "kernel_operator.h"

using namespace AscendC;
#include "small_mqa_scaled_softmax.h"

extern "C" __global__ __aicore__ void padded_small_mqa_scaled_softmax_vector(
    GM_ADDR logits, GM_ADDR probs) {
    // Most blocks process exactly 12 rows, leaving a one-row tail on the others.
    SmallMqaScaledSoftmax<true, 12>(logits, probs);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" int launch_padded_small_mqa_scaled_softmax_vector(
    void* stream, void* logits, void* probs, uint32_t blocks) {
    padded_small_mqa_scaled_softmax_vector<<<blocks, nullptr, stream>>>(logits, probs);
    return 0;
}
#endif
