#include "kernel_operator.h"

using namespace AscendC;
#include "geglu_dynamic_quant.h"

extern "C" __global__ __aicore__ void pi05_quantize_rounded_geglu(
    GM_ADDR x, GM_ADDR codes, GM_ADDR scales, uint32_t rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GegluDynamicQuant<true, 64, true>(x, codes, scales, rows);
}
