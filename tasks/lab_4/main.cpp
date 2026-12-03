#include "matmul.h"
#include "../ascendc_common/cpu_debug.h"

#include <cstdio>
#include <random>

namespace {

bool check_matmul(int m, int k, int n) {
    GmBuffer<float> a(m * k), b(k * n), c(m * n);
    GmBuffer<int> tiling(3);
    tiling[0] = m;
    tiling[1] = k;
    tiling[2] = n;
    constexpr int blocks = 1;

    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (int i = 0; i < m * k; ++i) {
        a[i] = distribution(generator);
    }
    for (int i = 0; i < k * n; ++i) {
        b[i] = distribution(generator);
    }
    for (int i = 0; i < m * n; ++i) {
        c[i] = std::numeric_limits<float>::quiet_NaN();
    }

    ICPU_RUN_KF(matmul_naive, blocks, a.address(), b.address(), c.address(), tiling.address());

    ReferenceError error;
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            double expected = 0.0;
            for (int depth = 0; depth < k; ++depth) {
                expected += static_cast<double>(a[row * k + depth]) * b[depth * n + col];
            }
            error.add(c[row * n + col], expected, 2e-6 * k);
        }
    }
    std::printf("Matmul,naive,%d,%d,%d,%d,%.3e,%.3e,%s\n", m, k, n, blocks,
                error.max_abs, error.max_rel, error.passed ? "PASS" : "FAIL");
    return error.passed;
}

} // namespace

int main() {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    std::puts("lab,implementation,M,K,N,blocks,max_abs_error,max_rel_error,result");

    bool passed = true;
    for (int size : {64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
        passed = check_matmul(size, size, size) && passed;
    }
    return passed ? 0 : 1;
}
