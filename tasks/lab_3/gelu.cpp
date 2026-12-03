#include "gelu.h"

#include <cmath>

namespace {

constexpr int kTileSize = 256;

__aicore__ inline float gelu_scalar(float x) {
    return 0.5f * x * std::erfc(-x / std::sqrt(2.0f));
}

template <AscendC::HardEvent event>
__aicore__ inline void wait_for(AscendC::TPipe &pipe) {
    const auto id = pipe.FetchEventID(event);
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

} // namespace

extern "C" __global__ __aicore__ void gelu_naive(GM_ADDR x, GM_ADDR y, GM_ADDR tiling) {
    const int count = *reinterpret_cast<__gm__ int *>(tiling);
    AscendC::GlobalTensor<float> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x), count);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y), count);

    for (int i = 0; i < count; ++i) {
        output.SetValue(i, gelu_scalar(input.GetValue(i)));
    }
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                     AscendC::DcciDst::CACHELINE_OUT>(output);
}

extern "C" __global__ __aicore__ void gelu_ub(GM_ADDR x, GM_ADDR y, GM_ADDR tiling) {
    const int count = *reinterpret_cast<__gm__ int *>(tiling);
    AscendC::GlobalTensor<float> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x), count);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y), count);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, kTileSize * sizeof(float));
    auto tile = buffer.Get<float>();

    for (int start = 0; start < count; start += kTileSize) {
        const int remaining = count - start;
        const int length = remaining < kTileSize ? remaining : kTileSize;
        const AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(length * sizeof(float)), 0, 0, 0};

        AscendC::DataCopyPad(tile, input[start], copy, AscendC::DataCopyPadExtParams<float>{});
        wait_for<AscendC::HardEvent::MTE2_S>(pipe);

        for (int i = 0; i < length; ++i) {
            tile.SetValue(i, gelu_scalar(tile.GetValue(i)));
        }

        wait_for<AscendC::HardEvent::S_MTE3>(pipe);
        AscendC::DataCopyPad(output[start], tile, copy);
        wait_for<AscendC::HardEvent::MTE3_MTE2>(pipe);
    }
}
