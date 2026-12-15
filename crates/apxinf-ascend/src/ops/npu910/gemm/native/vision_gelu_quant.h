#pragma once

namespace {
constexpr uint32_t Rows = 768;
constexpr uint32_t InputCols = 4304;
constexpr uint32_t PaddedCols = 4352;
constexpr uint32_t RowsPerBlock = 20;
constexpr uint32_t TileRows = 4;
constexpr uint32_t Blocks = (Rows + RowsPerBlock - 1) / RowsPerBlock;
constexpr uint32_t PaddedBlocks = 40;
static_assert(RowsPerBlock % TileRows == 0 && Rows % TileRows == 0);

template<uint32_t Cols>
__aicore__ inline void EnqueueInput(
    TQue<QuePosition::VECIN, 1>& queue,
    const GlobalTensor<bfloat16_t>& input, uint32_t row) {
    auto local = queue.AllocTensor<bfloat16_t>();
    DataCopy(local, input[row * Cols], TileRows * Cols);
    queue.EnQue(local);
}

template<uint32_t Cols>
__aicore__ inline void RunGeluDynamicQuant(GM_ADDR input, GM_ADDR codes, GM_ADDR scales) {
    constexpr uint32_t tileElements = TileRows * Cols;
    const uint32_t block = GetBlockIdx();
    uint32_t first, end;
    if constexpr (Cols == InputCols) {
        first = block * RowsPerBlock;
        end = first + RowsPerBlock < Rows ? first + RowsPerBlock : Rows;
    } else {
        constexpr uint32_t tiles = Rows / TileRows;
        first = block * tiles / PaddedBlocks * TileRows;
        end = (block + 1) * tiles / PaddedBlocks * TileRows;
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> codeQueue;
    TQue<QuePosition::VECOUT, 1> scaleQueue;
    TBuf<TPosition::VECCALC> fBuffer, gBuffer, partialBuffer, reduceBuffer;
    TBuf<TPosition::VECCALC> scaleTileBuffer, offsetBuffer, gatherBuffer;
    pipe.InitBuffer(inputQueue, 1, tileElements * sizeof(bfloat16_t));
    pipe.InitBuffer(codeQueue, 1, tileElements * sizeof(int8_t));
    pipe.InitBuffer(scaleQueue, 1, 3 * 32);
    // Shift the padded path's vector scratch to reduce UB bank conflicts.
    constexpr uint32_t scratchPadding = Cols == PaddedCols ? 256 : 0;
    pipe.InitBuffer(fBuffer, tileElements * sizeof(float) + scratchPadding);
    pipe.InitBuffer(gBuffer, tileElements * sizeof(float));
    pipe.InitBuffer(partialBuffer, ((Cols + 63) / 64) * 32);
    pipe.InitBuffer(reduceBuffer, (8 + 3) * 32);
    pipe.InitBuffer(scaleTileBuffer, RowsPerBlock / TileRows * 32);
    pipe.InitBuffer(offsetBuffer, 3 * 32);
    pipe.InitBuffer(gatherBuffer, 32);

    GlobalTensor<bfloat16_t> gx;
    GlobalTensor<int8_t> gc;
    GlobalTensor<float> gs;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codes));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
    auto f = fBuffer.Get<float>();
    auto g = gBuffer.Get<float>();
    auto partials = partialBuffer.Get<float>();
    auto broadcast = reduceBuffer.Get<float>();
    // Brcb writes eight 32-byte blocks, including the lanes outside this tile.
    auto maxima = broadcast[64];
    auto limit = maxima[8];
    auto factors = limit[8];
    auto scaleTiles = scaleTileBuffer.Get<float>();
    auto offsets = offsetBuffer.Get<uint32_t>();
    auto rowOffsets = gatherBuffer.Get<uint32_t>();
    for (uint32_t i = 0; i < TileRows; ++i) rowOffsets.SetValue(i, i * 32);
    for (uint32_t i = 0; i < end - first; ++i) {
        offsets.SetValue(i, (i / TileRows * 8 + i % TileRows) * sizeof(float));
    }
    auto ready = pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(ready);
    WaitFlag<HardEvent::S_V>(ready);
    Duplicate(limit, 127.0f, 8);

    EnqueueInput<Cols>(inputQueue, gx, first);
    for (uint32_t row = first; row < end; row += TileRows) {
        auto x = inputQueue.DeQue<bfloat16_t>();
        Cast(f, x, RoundMode::CAST_NONE, tileElements);
        inputQueue.FreeTensor(x);
        if (row + TileRows < end) EnqueueInput<Cols>(inputQueue, gx, row + TileRows);

        // CANN GELU tanh formula with the BF16 round before DynamicQuant.
        Mul(g, f, f, tileElements);
        Mul(g, g, f, tileElements);
        Muls(g, g, 0.044715f, tileElements);
        Add(g, g, f, tileElements);
        Muls(g, g, -1.5957691f, tileElements);
        Exp(g, g, tileElements);
        Adds(g, g, 1.0f, tileElements);
        Div(f, f, g, tileElements);
        auto bf16 = g.ReinterpretCast<bfloat16_t>();
        Cast(bf16, f, RoundMode::CAST_RINT, tileElements);
        Cast(f, bf16, RoundMode::CAST_NONE, tileElements);

        Abs(g, f, tileElements);
        for (uint32_t i = 0; i < TileRows; ++i) {
            if constexpr (Cols == PaddedCols) {
                constexpr uint32_t lanes = 64;
                constexpr uint32_t repeats = Cols / lanes;
                constexpr uint32_t tail = repeats - lanes;
                static_assert(Cols % lanes == 0 && repeats > lanes && repeats < 2 * lanes);
                WholeReduceMax(partials, g[i * Cols], lanes, repeats, 1, 1, 8,
                               ReduceOrder::ORDER_ONLY_VALUE);
                // Fold the final four group maxima into the first 64 lanes.
                Max(partials, partials, partials[lanes], tail);
                WholeReduceMax(broadcast[i * 8], partials, lanes, 1, 1, 1, 8,
                               ReduceOrder::ORDER_ONLY_VALUE);
            } else {
                ReduceMax(broadcast[i * 8], g[i * Cols], partials, Cols, false);
            }
        }
        Gather(maxima, broadcast, rowOffsets, 0, TileRows);
        Muls(scaleTiles[(row - first) / TileRows * 8], maxima, 1.0f / 127.0f, TileRows);
        Div(factors, limit, maxima, TileRows);
        Brcb(broadcast, factors, 1, {1, 8});
        for (uint32_t i = 0; i < TileRows; ++i) {
            auto values = f[i * Cols];
            Mul(values, values, broadcast[i * 8], 64, Cols / 64, {1, 1, 0, 8, 8, 0});
            if constexpr (Cols % 64 != 0) {
                constexpr uint32_t tail = Cols / 64 * 64;
                Mul(values[tail], values[tail], broadcast[i * 8],
                    Cols % 64, 1, {1, 1, 0, 8, 8, 0});
            }
        }

        auto out = codeQueue.AllocTensor<int8_t>();
        auto integers = g.ReinterpretCast<int16_t>();
        auto halves = f.ReinterpretCast<half>();
        Cast(integers, f, RoundMode::CAST_RINT, tileElements);
        Cast(halves, integers, RoundMode::CAST_ROUND, tileElements);
        if constexpr (Cols != InputCols) {
            // Keep the padding zero even when a zero row produced a nonfinite multiplier.
            auto values = halves.ReinterpretCast<int16_t>();
            for (uint32_t i = 0; i < TileRows; ++i) {
                Duplicate(values[i * Cols + InputCols], int16_t{0}, Cols - InputCols);
            }
        }
        Cast(out, halves, RoundMode::CAST_TRUNC, tileElements);
        codeQueue.EnQue(out);
        auto quantized = codeQueue.DeQue<int8_t>();
        DataCopy(gc[row * Cols], quantized, tileElements);
        codeQueue.FreeTensor(quantized);
    }

    auto localScales = scaleQueue.AllocTensor<float>();
    Gather(localScales, scaleTiles, offsets, 0, end - first);
    scaleQueue.EnQue(localScales);
    auto out = scaleQueue.DeQue<float>();
    DataCopyPad(gs[first], out, DataCopyExtParams{1, (end - first) * uint32_t{sizeof(float)}, 0, 0, 0});
    scaleQueue.FreeTensor(out);
}
}
