#include "gelu.h"
#include "../ascendc_common/cpu_debug.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

double gelu_cpu(double x) {
    return 0.5 * x * std::erfc(-x / std::sqrt(2.0));
}

bool benchmark(int length) {
    GmBuffer<float> input(length), output(length);
    GmBuffer<int> tiling(1);
    tiling[0] = length;
    constexpr int blocks = 1;

    std::mt19937 generator(42);
    std::uniform_real_distribution<float> distribution(-9.0f, 9.0f);
    std::vector<double> expected(length);
    for (int i = 0; i < length; ++i) {
        input[i] = distribution(generator);
        expected[i] = gelu_cpu(input[i]);
        output[i] = std::numeric_limits<float>::quiet_NaN();
    }

    const auto verify = [&](const char *name, double time) {
        ReferenceError error;
        for (int i = 0; i < length; ++i) {
            error.add(output[i], expected[i], 3e-6);
            output[i] = std::numeric_limits<float>::quiet_NaN();
        }
        std::printf("GELU,%s,%d,%d,%.3f,%.3e,%.3e,%s\n", name, length, blocks,
                    time, error.max_abs, error.max_rel, error.passed ? "PASS" : "FAIL");
        return error.passed;
    };

    const double naive_ms = median_debug_ms([&] {
        ICPU_RUN_KF(gelu_naive, blocks, input.address(), output.address(), tiling.address());
    });
    const bool naive_passed = verify("naive", naive_ms);

    const double ub_ms = median_debug_ms([&] {
        ICPU_RUN_KF(gelu_ub, blocks, input.address(), output.address(), tiling.address());
    });
    const bool ub_passed = verify("ub_tiling", ub_ms);
    return naive_passed && ub_passed;
}

} // namespace

int main() {
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    std::puts("lab,implementation,length,blocks,cpu_debug_ms,max_abs_error,max_rel_error,result");

    bool passed = true;
    for (int length : {128, 256, 512, 1024, 2048, 4096, 8192}) {
        passed = benchmark(length) && passed;
    }
    return passed ? 0 : 1;
}
