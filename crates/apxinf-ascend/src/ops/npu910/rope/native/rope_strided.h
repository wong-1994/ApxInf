#pragma once

__aicore__ inline void LoadRopeStridedRow(
    TQue<QuePosition::VECIN, 2>& input, const GlobalTensor<bfloat16_t>& x,
    const GlobalTensor<bfloat16_t>& cos, const GlobalTensor<bfloat16_t>& sin,
    uint32_t row, uint32_t width, uint32_t dim) {
    auto local = input.AllocTensor<bfloat16_t>();
    DataCopy(local, x[row * width], width);
    DataCopy(local[width], cos[row * dim], dim);
    DataCopy(local[width + dim], sin[row * dim], dim);
    input.EnQue(local);
}
// One queued input holds the QKV row and both RoPE tables. A zero table
// repeat stride broadcasts each 64-lane FP32 segment across the Q/K heads.
__aicore__ inline void RunStridedRope(
    GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR q, GM_ADDR k, GM_ADDR v, uint32_t rows) {
    constexpr uint32_t dim = 256, half = dim / 2;
    constexpr uint32_t qHeads = 8, qkHeads = qHeads + 1;
    constexpr uint32_t qDim = qHeads * dim, qkDim = qkHeads * dim, width = qkDim + dim;
    constexpr uint32_t lanes = 64, headStride = dim * sizeof(float) / 32;
    const BinaryRepeatParams broadcast{1, 1, 1, headStride, headStride, 0};
    const BinaryRepeatParams perHead{1, 1, 1, headStride, headStride, headStride};
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> input;
    TQue<QuePosition::VECOUT, 2> output;
    TBuf<TPosition::VECCALC> xBuf, tablesBuf, cosProductBuf, sinProductBuf;
    pipe.InitBuffer(input, 2, (width + 2 * dim) * sizeof(bfloat16_t));
    pipe.InitBuffer(output, 2, width * sizeof(bfloat16_t));
    pipe.InitBuffer(xBuf, width * sizeof(float));
    pipe.InitBuffer(tablesBuf, 2 * dim * sizeof(float));
    pipe.InitBuffer(cosProductBuf, qkDim * sizeof(float));
    pipe.InitBuffer(sinProductBuf, qkDim * sizeof(float));
    auto xf = xBuf.Get<float>();
    auto tables = tablesBuf.Get<float>();
    auto xc = cosProductBuf.Get<float>();
    auto xs = sinProductBuf.Get<float>();
    GlobalTensor<bfloat16_t> gx, gc, gs, gq, gk, gv;
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(sin));
    gq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q));
    gk.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k));
    gv.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v));
    uint32_t row = GetBlockIdx();
    if (row >= rows) return;
    LoadRopeStridedRow(input, gx, gc, gs, row, width, dim);
    for (; row < rows; row += GetBlockNum()) {
        const uint32_t next = row + GetBlockNum();
        if (next < rows) {
            LoadRopeStridedRow(input, gx, gc, gs, next, width, dim);
        }
        auto in = input.DeQue<bfloat16_t>();
        Cast(xf, in, RoundMode::CAST_NONE, width);
        Cast(tables, in[width], RoundMode::CAST_NONE, 2 * dim);
        input.FreeTensor(in);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < dim; i += lanes) {
            Mul(xc[i], xf[i], tables[i], lanes, qkHeads, broadcast);
            Mul(xs[i], xf[i], tables[dim + i], lanes, qkHeads, broadcast);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < half; i += lanes) {
            Sub(xc[i], xc[i], xs[half + i], lanes, qkHeads, perHead);
            Add(xc[half + i], xc[half + i], xs[i], lanes, qkHeads, perHead);
        }
        PipeBarrier<PIPE_V>();
        auto out = output.AllocTensor<bfloat16_t>();
        Cast(out, xc, RoundMode::CAST_RINT, qkDim);
        Cast(out[qkDim], xf[qkDim], RoundMode::CAST_RINT, dim);
        output.EnQue(out);
        auto ready = output.DeQue<bfloat16_t>();
        DataCopy(gq[row * qDim], ready, qDim);
        DataCopy(gk[row * dim], ready[qDim], dim);
        DataCopy(gv[row * dim], ready[qkDim], dim);
        output.FreeTensor(ready);
    }
}
