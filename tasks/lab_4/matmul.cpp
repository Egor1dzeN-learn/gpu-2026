#include "matmul.h"

extern "C" __global__ __aicore__ void matmul_naive(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR tiling) {
    const auto *shape = reinterpret_cast<__gm__ int *>(tiling);
    const int m = shape[0];
    const int k = shape[1];
    const int n = shape[2];

    AscendC::GlobalTensor<float> input_a, input_b, output;
    input_a.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(a), m * k);
    input_b.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b), k * n);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(c), m * n);

    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int depth = 0; depth < k; ++depth) {
                sum += input_a.GetValue(row * k + depth) * input_b.GetValue(depth * n + col);
            }
            output.SetValue(row * n + col, sum);
        }
    }
}
