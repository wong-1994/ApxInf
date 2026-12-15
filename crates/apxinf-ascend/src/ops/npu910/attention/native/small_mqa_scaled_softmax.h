#pragma once

#include "adv_api/activation/softmax.h"

constexpr uint32_t SMALL_MQA_ROWS = 400;
constexpr uint32_t SMALL_MQA_COLS = 1001;
constexpr uint32_t SMALL_MQA_PADDED_KEYS = 1024;

template<bool Padded, uint32_t TileRows = 13>
__aicore__ inline void SmallMqaScaledSoftmax(GM_ADDR logits, GM_ADDR probs) {
    constexpr uint32_t rows = SMALL_MQA_ROWS;
    constexpr uint32_t cols = SMALL_MQA_COLS;
    constexpr uint32_t pitch = Padded ? SMALL_MQA_PADDED_KEYS : 1008;
    constexpr uint32_t tileElements = TileRows * pitch;
    // The ND FP32 reduction needs one 8-float block and 64 scratch floats per row.
    constexpr uint32_t workBytes = 4 * 1024;
    constexpr uint32_t fp32Block = 32 / sizeof(float);
    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    if (block >= blocks) return;
    const uint32_t first = block * rows / blocks;
    const uint32_t blockEnd = (block + 1) * rows / blocks;
    const uint32_t end = blockEnd < rows ? blockEnd : rows;

    GlobalTensor<bfloat16_t> input, output;
    constexpr uint32_t elements = rows * (Padded ? pitch : cols);
    input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits), elements);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(probs), elements);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;
    TBuf<TPosition::VECCALC> valuesBuffer, probBuffer, workBuffer;
    pipe.InitBuffer(inputQueue, 1, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 1, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(valuesBuffer, tileElements * sizeof(float));
    pipe.InitBuffer(probBuffer, tileElements * sizeof(float));
    pipe.InitBuffer(workBuffer, workBytes);
    auto values = valuesBuffer.Get<float>();
    auto probabilities = probBuffer.Get<float>();
    auto work = workBuffer.Get<uint8_t>();

    for (uint32_t row = first; row < end; row += TileRows) {
        const uint32_t count = end - row < TileRows ? end - row : TileRows;
        const DataCopyExtParams copy{static_cast<uint16_t>(count), cols * sizeof(bfloat16_t), 0, 0, 0};
        auto local = inputQueue.AllocTensor<bfloat16_t>();
        if constexpr (Padded) {
            DataCopy(local, input[row * pitch], count * pitch);
        } else {
            DataCopyPad(local, input[row * cols], copy,
                        DataCopyPadExtParams<bfloat16_t>{true, 0, pitch - cols, 0});
        }
        inputQueue.EnQue(local);
        local = inputQueue.DeQue<bfloat16_t>();
        Cast(values, local, RoundMode::CAST_NONE, count * pitch);
        inputQueue.FreeTensor(local);
        PipeBarrier<PIPE_V>();
        Muls(values, values, 0.0625f, count * pitch);
        PipeBarrier<PIPE_V>();

        // One ND tile. oriSrcK limits max and sum to the live columns.
        const SoftMaxShapeInfo shape{count, pitch, count, cols};
        SoftMaxTiling tiling{};
        tiling.srcM = tiling.outMaxM = tiling.splitM = tiling.reduceM = count;
        tiling.srcK = tiling.splitK = pitch;
        tiling.srcSize = tiling.splitSize = count * pitch;
        tiling.outMaxK = tiling.reduceK = fp32Block;
        tiling.outMaxSize = tiling.reduceSize = count * fp32Block;
        tiling.rangeM = 1;
        SoftMax<float>(probabilities, values, work, tiling, shape);
        PipeBarrier<PIPE_V>();
        auto result = outputQueue.AllocTensor<bfloat16_t>();
        Cast(result, probabilities, RoundMode::CAST_RINT, count * pitch);
        if constexpr (Padded) {
            // Clear only the 23 inactive lanes of each physical row before PV.
            PipeBarrier<PIPE_V>();
            uint64_t tailMask[2] = {0, ~uint64_t(0) << (64 - (pitch - cols))};
            Duplicate(result[pitch - 128], static_cast<bfloat16_t>(0.0f), tailMask, count, 1, pitch / 16);
        }
        outputQueue.EnQue(result);
        result = outputQueue.DeQue<bfloat16_t>();
        if constexpr (Padded) {
            DataCopy(output[row * pitch], result, count * pitch);
        } else {
            DataCopyPad(output[row * cols], result, copy);
        }
        outputQueue.FreeTensor(result);
    }
}
