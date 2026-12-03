#include "vector_add.h"

extern "C" __global__ __aicore__ void vector_add(GM_ADDR a, GM_ADDR b, GM_ADDR c) {
    AscendC::GlobalTensor<float> input_a, input_b, output;
    input_a.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(a), kElements);
    input_b.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b), kElements);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(c), kElements);

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> queue_a, queue_b;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> queue_c;
    constexpr int bytes = kElements * sizeof(float);
    pipe.InitBuffer(queue_a, 1, bytes);
    pipe.InitBuffer(queue_b, 1, bytes);
    pipe.InitBuffer(queue_c, 1, bytes);

    auto local_a = queue_a.AllocTensor<float>();
    auto local_b = queue_b.AllocTensor<float>();
    AscendC::DataCopy(local_a, input_a, kElements);
    AscendC::DataCopy(local_b, input_b, kElements);
    queue_a.EnQue(local_a);
    queue_b.EnQue(local_b);

    local_a = queue_a.DeQue<float>();
    local_b = queue_b.DeQue<float>();
    auto local_c = queue_c.AllocTensor<float>();
    AscendC::Add(local_c, local_a, local_b, kElements);
    queue_c.EnQue(local_c);
    queue_a.FreeTensor(local_a);
    queue_b.FreeTensor(local_b);

    local_c = queue_c.DeQue<float>();
    AscendC::DataCopy(output, local_c, kElements);
    queue_c.FreeTensor(local_c);
}
