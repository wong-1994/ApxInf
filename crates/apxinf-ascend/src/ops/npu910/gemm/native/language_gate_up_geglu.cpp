#include "kernel_operator.h"
#include "adv_api/matmul/matmul_intf.h"
#include "adv_api/matmul/constant_tiling.h"
using namespace AscendC;
namespace {
constexpr int M = 951, K = 2048, H = 16384;
constexpr int TM = 256, TN = 128, Half = TN / 2, Blocks = 20;
constexpr int RowTiles = (M + TM - 1) / TM;
constexpr int TileCount = RowTiles * H / Half;
constexpr int SlotSize = TM * TN;
// Each Cube block owns two INT32 slots. Its two Vector sub-blocks each
// consume half a tile before the Cube block reuses that slot.
constexpr int ReadyFlag = 4;
constexpr int ReuseFlag = 6;
struct Tile {
    int row, col, rows;
    __aicore__ explicit Tile(int id)
        : row(id % RowTiles * TM), col(id / RowTiles * TN),
          rows(M - row < TM ? M - row : TM) {}
};
using A = MatmulType<TPosition::GM, CubeFormat::ND, int8_t>;
using B = MatmulType<TPosition::GM, CubeFormat::NZ, int8_t>;
using C = MatmulType<TPosition::GM, CubeFormat::ND, int32_t>;

__aicore__ constexpr auto MakeTiling() {
    auto cfg = GetMDLConfig();
    cfg.enUnitFlag = true;
    cfg.singleCoreM = TM;
    cfg.singleCoreN = TN;
    cfg.singleCoreK = K;
    cfg.basicM = TM;
    cfg.basicN = TN;
    cfg.basicK = 128;
    using TileM = Std::integral_constant<int, TM>;
    using TileN = Std::integral_constant<int, TN>;
    using Base = Std::tuple<TileM, TileN, Std::integral_constant<int, 128>>;
    using Single = Std::tuple<TileM, TileN, Std::integral_constant<int, K>>;
    // Two 512-deep panels on each input use 384 KiB of L1.
    using Panel = Std::integral_constant<int, 512>;
    using L1 = Std::tuple<TileM, TileN, Panel, Panel>;
    return GetMatmulApiTiling<A, B, C, C, Single, L1, Base>(cfg);
}
constexpr auto Tiling = MakeTiling();

__aicore__ inline void Produce(GM_ADDR input, GM_ADDR weight,
                               const GlobalTensor<int32_t>& slots, int block) {
    GlobalTensor<int8_t> a, b;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(input));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(weight));
    TPipe pipe;
    MatmulImpl<A, B, C, C, Tiling> mm;
    mm.SetSubBlockIdx(0);
    mm.Init(static_cast<const TCubeTiling*>(nullptr), &pipe);
    mm.SetOrgShape(M, TN, K);
    int count = 0;
    for (int id = block; id < TileCount; id += Blocks, ++count) {
        const Tile tile(id);
        const int slot = count % 2;
        if (count >= 2) CrossCoreWaitFlag(ReuseFlag + slot);
        mm.SetSingleShape(tile.rows, TN, K);
        mm.SetTensorA(a[tile.row * K]);
        mm.SetTensorB(b[tile.col * K]);
        mm.Iterate();
        mm.GetTensorC(slots[slot * SlotSize], 0, true);
        NotifyEvent<PIPE_FIX>(ReadyFlag + slot);
    }
    CrossCoreWaitFlag(ReuseFlag);
    CrossCoreWaitFlag(ReuseFlag + 1);
    mm.End();
}

__aicore__ inline void Consume(GM_ADDR rowScale, GM_ADDR channel, GM_ADDR output,
                                const GlobalTensor<int32_t>& slots, int block, int lane) {
    constexpr int Stripe = 32;
    constexpr int E = Stripe * Half;
    GlobalTensor<float> rows, channels;
    GlobalTensor<bfloat16_t> dst;
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rowScale));
    channels.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(channel));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output));
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> accQ;
    TQue<QuePosition::VECIN, 1> scaleQ;
    TQue<QuePosition::VECOUT, 2> outQ;
    TBuf<TPosition::VECCALC> values, gates, scratch, rounded, broadcast;
    pipe.InitBuffer(accQ, 2, 2 * E * sizeof(int32_t));
    pipe.InitBuffer(scaleQ, 1, (TN + TM / 2) * sizeof(float));
    pipe.InitBuffer(outQ, 2, Stripe * Half * sizeof(bfloat16_t));
    pipe.InitBuffer(values, E * sizeof(float));
    pipe.InitBuffer(gates, E * sizeof(float));
    pipe.InitBuffer(scratch, E * sizeof(float));
    pipe.InitBuffer(rounded, E * sizeof(bfloat16_t));
    pipe.InitBuffer(broadcast, E * sizeof(float) / 8);
    auto up = values.Get<float>();
    auto gate = gates.Get<float>();
    auto work = scratch.Get<float>();
    auto bf = rounded.Get<bfloat16_t>();
    auto scales = broadcast.Get<float>();
    int count = 0;
    for (int id = block; id < TileCount; id += Blocks, ++count) {
        const Tile tile(id);
        const int rowStart = lane * (TM / 2);
        const int rowCount = lane == 0 ? TM / 2 : tile.rows - TM / 2;
        auto s = scaleQ.AllocTensor<float>();
        DataCopy(s, channels[tile.col], TN);
        DataCopyPad(s[TN], rows[tile.row + rowStart],
                    DataCopyExtParams{1, uint32_t(rowCount * sizeof(float)), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        scaleQ.EnQue(s);
        s = scaleQ.DeQue<float>();
        auto src = slots[(count % 2) * SlotSize + rowStart * TN];
        CrossCoreWaitFlag(ReadyFlag + count % 2);
        for (int row = 0; row < rowCount; row += Stripe) {
            const int len = rowCount - row < Stripe ? rowCount - row : Stripe;
            const int elements = len * Half;
            auto acc = accQ.AllocTensor<int32_t>();
            const DataCopyParams gather{uint16_t(len), Half / 8, Half / 8, 0};
            DataCopy(acc, src[row * TN], gather);
            DataCopy(acc[E], src[row * TN + Half], gather);
            if (row + len == rowCount) NotifyEvent<PIPE_MTE2>(ReuseFlag + count % 2);
            accQ.EnQue(acc);
            acc = accQ.DeQue<int32_t>();
            Cast(up, acc, RoundMode::CAST_NONE, elements);
            Cast(gate, acc[E], RoundMode::CAST_NONE, elements);
            accQ.FreeTensor(acc);
            Mul(up, up, s, Half, len, {1, 1, 1, 8, 8, 0});
            Mul(gate, gate, s[Half], Half, len, {1, 1, 1, 8, 8, 0});
            Brcb(scales, s[TN + row], (len + 7) / 8, {1, 8});
            Mul(up, up, scales, Half, len, {1, 1, 0, 8, 8, 1});
            Mul(gate, gate, scales, Half, len, {1, 1, 0, 8, 8, 1});
            auto out = outQ.AllocTensor<bfloat16_t>();
            // Preserve the CANN projection rounding before applying GeGLU.
            Cast(bf, up, RoundMode::CAST_RINT, elements);
            Cast(up, bf, RoundMode::CAST_NONE, elements);
            Cast(bf, gate, RoundMode::CAST_RINT, elements);
            Cast(gate, bf, RoundMode::CAST_NONE, elements);
            constexpr float exponentScale = -1.5957691216057308f;
            Mul(work, gate, gate, elements);
            Muls(work, work, exponentScale * 0.044715f, elements);
            Adds(work, work, exponentScale, elements);
            Mul(work, work, gate, elements);
            Exp(work, work, elements);
            Adds(work, work, 1.0f, elements);
            Div(gate, gate, work, elements);
            Mul(up, up, gate, elements);
            Cast(out, up, RoundMode::CAST_RINT, elements);
            outQ.EnQue(out);
            out = outQ.DeQue<bfloat16_t>();
            const int col = tile.col / 2;
            auto target = dst[(tile.row + rowStart + row) * H + col];
            const DataCopyParams store{uint16_t(len), Half / 16, 0, (H - Half) / 16};
            DataCopy(target, out, store);
            outQ.FreeTensor(out);
        }
        scaleQ.FreeTensor(s);
    }
}
}

extern "C" __global__ __aicore__ void pi05_language_gate_up_geglu(
    GM_ADDR input, GM_ADDR weight, GM_ADDR rows, GM_ADDR channels, GM_ADDR workspace,
    GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int block = GetBlockIdx() / GetTaskRation();
    GlobalTensor<int32_t> slots;
    slots.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace) + block * 2 * SlotSize);
    if ASCEND_IS_AIC {
        Produce(input, weight, slots, block);
    }
    if ASCEND_IS_AIV {
        Consume(rows, channels, output, slots, block, GetSubBlockIdx());
    }
}
